"""HumanEval-only truncation check at MAX_TOK=4096 (standard 1.5B cap per paper §2.3).

Separates true code-capability regression from 2048-token truncation artifacts on the
40 HumanEval items in /data/ood_suite.jsonl. Reuses stage6b_ood_and_causal.py verbatim
(imported, not reimplemented) and writes disjoint outputs under /work/stage6b/humaneval_4096/
so banked 2048-token Stage 6B JSONL records are never overwritten.
"""
import gc
import json
import os
import sys

WORK = "/work"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage6b_ood_and_causal as S6B  # noqa: E402  (reuse verbatim)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MAX_TOK = int(os.environ.get("MAX_TOK", "4096"))
BATCH = int(os.environ.get("BATCH_15", "8"))
OOD_PATH = S6B.OOD_PATH
OUT_DIR = os.path.join(S6B.OUT_DIR, f"humaneval_{MAX_TOK}")
S6B.MAX_TOK = MAX_TOK
S6B.BATCH_15 = BATCH
S6B.OUT_DIR = OUT_DIR

BASE_ARMS = [
    ("base_deepseek_1.5b", []),
    ("graft_r2_a2.0", [("nemotron_prorl_r2.safetensors", 2.0)]),
    ("compose_nem_r1_1.2_plus_dler_r1_1.0",
     [("nemotron_prorl_r1.safetensors", 1.2), ("dler_r1_r1.safetensors", 1.0)]),
    ("compose_nem_r2_1.5_plus_dler_r2_1.0",
     [("nemotron_prorl_r2.safetensors", 1.5), ("dler_r1_r2.safetensors", 1.0)]),
]


def _eos(tok, model):
    eos = {tok.eos_token_id, tok.pad_token_id}
    gc_eos = model.generation_config.eos_token_id
    if isinstance(gc_eos, list):
        eos.update(gc_eos)
    elif gc_eos is not None:
        eos.add(gc_eos)
    eos.discard(None)
    return eos


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    all_items = [json.loads(l) for l in open(OOD_PATH) if l.strip()]
    he_items = [it for it in all_items if it.get("source") == "HumanEval"]
    print(f"HE_CHECK start max_tok={MAX_TOK} batch={BATCH} n_items={len(he_items)} out={OUT_DIR}", flush=True)

    results = []
    recs_by_arm = {}

    tok = AutoTokenizer.from_pretrained(S6B.BASE_15)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        S6B.BASE_15, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    eos_ids = _eos(tok, model)
    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}

    for name, pspecs in BASE_ARMS:
        touched = S6B.apply_portable_patches(model, base_cache, pspecs) if pspecs else []
        met, recs = S6B.eval_ood(model, tok, eos_ids, he_items, name)
        recs_by_arm[name] = recs
        results.append(met)
        print("HE_CHECK_ARM " + json.dumps(met), flush=True)
        if touched:
            S6B.restore(model, base_cache, touched)

    del model, base_cache
    gc.collect()
    torch.cuda.empty_cache()

    # Full-ProRL reference checkpoint (same tokenizer/model as stage6b)
    rtok = AutoTokenizer.from_pretrained(S6B.NEM_15)
    rtok.padding_side = "left"
    if rtok.pad_token_id is None:
        rtok.pad_token_id = rtok.eos_token_id
    ref_model = AutoModelForCausalLM.from_pretrained(
        S6B.NEM_15, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    ref_model.eval()
    reos = _eos(rtok, ref_model)
    met, recs = S6B.eval_ood(ref_model, rtok, reos, he_items, "ref_nemotron_1.5b")
    recs_by_arm["ref_nemotron_1.5b"] = recs
    results.append(met)
    print("HE_CHECK_ARM " + json.dumps(met), flush=True)

    # Exact McNemar within the same 4096 cap
    for met in results:
        arm = met["arm"]
        if arm != "base_deepseek_1.5b":
            met["paired_vs_base"] = S6B.mcnemar_exact(recs_by_arm["base_deepseek_1.5b"], recs_by_arm[arm])
        if arm not in ("ref_nemotron_1.5b", "base_deepseek_1.5b"):
            met["paired_vs_ref_nemotron"] = S6B.mcnemar_exact(recs_by_arm["ref_nemotron_1.5b"], recs_by_arm[arm])
        if arm == "compose_nem_r2_1.5_plus_dler_r2_1.0":
            met["paired_vs_compose_r1"] = S6B.mcnemar_exact(
                recs_by_arm["compose_nem_r1_1.2_plus_dler_r1_1.0"], recs_by_arm[arm]
            )
            met["paired_vs_graft_r2_a2.0"] = S6B.mcnemar_exact(
                recs_by_arm["graft_r2_a2.0"], recs_by_arm[arm]
            )

    summary = {"max_tok": MAX_TOK, "n_items": len(he_items), "source": "HumanEval", "arms": results}
    with open(os.path.join(OUT_DIR, f"humaneval_{MAX_TOK}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"HE_CHECK_ALL_DONE max_tok={MAX_TOK} arms={len(results)}", flush=True)


if __name__ == "__main__":
    main()
