"""GPQA-Diamond accuracy-vs-budget Pareto check (independent-review Point 1 / Brandon Point 2).

Runs base / ref_nemotron / nem_r2_a2.0 / compose_nem_r2_1.5_plus_dler_r2_1.0 TOGETHER at a
raised token cap (MAX_TOK env: 8192 or 16384) to disentangle "true reasoning gain" from
"token-budget efficiency / truncation elimination". The 4K point already exists (Table 4b);
this adds the 8K and 16K points so the headline becomes an accuracy-vs-budget Pareto curve
showing where the 9.6 MB composed patch dominates.

Reuses the stage6a eval / portable-patch / McNemar code VERBATIM (imported, not reimplemented)
so the ruler is guaranteed identical to the published Stage 6A numbers. ref_nemotron is the
separate Nemotron-Research-Reasoning-Qwen-1.5B checkpoint (the full-ProRL reference, same model
stage3a used), evaluated with its own tokenizer; the other three arms are patch/no-patch variants
on the DeepSeek-R1-Distill-Qwen-1.5B base.
"""
import json
import os
import sys

WORK = "/work"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage6a_compose198 as S6A  # noqa: E402  (tested harness; reuse, don't reimplement)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MAX_TOK = int(os.environ.get("MAX_TOK", "8192"))
BATCH = int(os.environ.get("BATCH_SIZE", "8"))
S6A.MAX_TOK = MAX_TOK
S6A.BATCH_SIZE = BATCH
PARETO_DIR = os.path.join(WORK, f"gaqa_pareto_{MAX_TOK}")
S6A.OUT_DIR = PARETO_DIR

BASE_DIR = S6A.BASE_DIR  # DeepSeek-R1-Distill-Qwen-1.5B
REF_NEM_DIR = os.path.join(WORK, "models", "Nemotron-Research-Reasoning-Qwen-1.5B")
DATA_PATH = S6A.DATA_PATH  # /data/gpqa_full198.jsonl


def _eos(tok, model):
    eos = {tok.eos_token_id, tok.pad_token_id}
    gc = model.generation_config.eos_token_id
    if isinstance(gc, list):
        eos.update(gc)
    elif gc is not None:
        eos.add(gc)
    eos.discard(None)
    return eos


def _cond_acc(recs):
    nm = [r for r in recs if r["verdict"] != "missing"]
    ca = round(sum(r["verdict"] == "correct" for r in nm) / max(len(nm), 1), 4)
    return ca, len(nm)


def main():
    os.makedirs(PARETO_DIR, exist_ok=True)
    items = [json.loads(l) for l in open(DATA_PATH) if l.strip()]
    print(f"GAQA_PARETO start max_tok={MAX_TOK} batch={BATCH} n_items={len(items)}", flush=True)
    results = []
    recs_by_arm = {}

    # ---- base-model arms: base (no patch), nem_r2_a2.0, compose_R2 ----
    tok = AutoTokenizer.from_pretrained(BASE_DIR)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        BASE_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    eos = _eos(tok, model)
    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}

    base_arms = [
        ("base", []),
        ("nem_r2_a2.0", [("nemotron_prorl_r2.safetensors", 2.0)]),
        ("compose_nem_r2_1.5_plus_dler_r2_1.0",
         [("nemotron_prorl_r2.safetensors", 1.5), ("dler_r1_r2.safetensors", 1.0)]),
    ]
    for name, pspecs in base_arms:
        touched = S6A.apply_portable_patches(model, base_cache, pspecs) if pspecs else []
        met, recs = S6A.eval_gpqa198(model, tok, eos, items, name)
        recs_by_arm[name] = recs
        results.append(met)
        ca, nnm = _cond_acc(recs)
        met["cond_acc"] = ca
        met["n_nonmissing"] = nnm
        print("GAQA_PARETO_ARM " + json.dumps(met), flush=True)
        if touched:
            S6A.restore(model, base_cache, touched)

    del model
    torch.cuda.empty_cache()

    # ---- ref_nemotron: separate full-ProRL checkpoint, its own tokenizer ----
    rtok = AutoTokenizer.from_pretrained(REF_NEM_DIR)
    rtok.padding_side = "left"
    if rtok.pad_token_id is None:
        rtok.pad_token_id = rtok.eos_token_id
    ref_model = AutoModelForCausalLM.from_pretrained(
        REF_NEM_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    ref_model.eval()
    reos = _eos(rtok, ref_model)
    met, recs = S6A.eval_gpqa198(ref_model, rtok, reos, items, "ref_nemotron_1.5b")
    recs_by_arm["ref_nemotron_1.5b"] = recs
    ca, nnm = _cond_acc(recs)
    met["cond_acc"] = ca
    met["n_nonmissing"] = nnm
    results.append(met)
    print("GAQA_PARETO_ARM " + json.dumps(met), flush=True)

    # ---- paired McNemar within the same cap (vs base) ----
    for met in results:
        if met["name"] == "base":
            continue
        met["paired_vs_base_same_cap"] = S6A.mcnemar_exact(recs_by_arm["base"], recs_by_arm[met["name"]])

    summary = {"max_tok": MAX_TOK, "n_items": len(items), "arms": results}
    with open(os.path.join(PARETO_DIR, f"gaqa_pareto_{MAX_TOK}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"GAQA_PARETO_ALL_DONE max_tok={MAX_TOK} arms={len(results)}", flush=True)


if __name__ == "__main__":
    main()