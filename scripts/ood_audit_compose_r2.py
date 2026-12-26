"""Focused Stage-6B OOD collateral-damage audit for the compose_R2 STAR patch.

Independent-review Point 2 / Brandon guardrail: Table 4c audited compose_R1
(compose_nem_r1_1.2_plus_dler_r1_1.0) and graft_r2_a2.0, but NEVER the R2+R2 star patch
that is the Stage 6A headline (compose_nem_r2_1.5_plus_dler_r2_1.0 = Nemotron-ProRL rank-2
@ alpha 1.5 + DLER rank-2 @ alpha 1.0). Before any "composition is OOD-safe" claim is locked,
this runs the exact Stage 6B OOD suite (n=103: 40 HumanEval + 39 IFEval + 24 JSON-ToolCall) at
max_new_tokens=2048 on compose_R2 ONLY.

Reuses the Stage 6B harness VERBATIM (imported, not reimplemented) so the ruler, scorer, prompt
template, patch application, and McNemar are guaranteed identical to the published Stage 6B
numbers. McNemar-pairs compose_R2 against the already-banked base / compose_R1 / graft_r2_a2.0 /
ref_nemotron records (same suite, same 2048 cap, Dec 24 stage6b run) so the R2+R2 patch is
compared on identical footing. No QUASAR, no merge-export — those are not part of this audit.
"""
import json
import os
import sys

WORK = "/work"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage6b_ood_and_causal as S6B  # noqa: E402  (tested harness; reuse, don't reimplement)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

OOD_PATH = S6B.OOD_PATH   # /data/ood_suite.jsonl (ConfigMap mount)
OUT_DIR = S6B.OUT_DIR     # /work/stage6b  (records sit beside the existing ood_*.jsonl)
BATCH = int(os.environ.get("BATCH_15", "16"))
MAX_TOK = int(os.environ.get("MAX_TOK", "2048"))
S6B.MAX_TOK = MAX_TOK
S6B.BATCH_15 = BATCH

ARM = "compose_nem_r2_1.5_plus_dler_r2_1.0"
PSPECS = [("nemotron_prorl_r2.safetensors", 1.5), ("dler_r1_r2.safetensors", 1.0)]
# already-banked arms to pair against (same suite + same 2048 cap)
PAIR_ARMS = [
    "base_deepseek_1.5b",
    "compose_nem_r1_1.2_plus_dler_r1_1.0",
    "graft_r2_a2.0",
    "ref_nemotron_1.5b",
]


def _load_recs(arm):
    p = os.path.join(OUT_DIR, f"ood_{arm}.jsonl")
    if not os.path.exists(p):
        return None
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ood_items = [json.loads(l) for l in open(OOD_PATH) if l.strip()]
    print(f"OOD_R2 start max_tok={MAX_TOK} batch={BATCH} n_items={len(ood_items)} arm={ARM}", flush=True)

    tok = AutoTokenizer.from_pretrained(S6B.BASE_15)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        S6B.BASE_15, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    gc = model.generation_config.eos_token_id
    if isinstance(gc, list):
        eos_ids.update(gc)
    elif gc is not None:
        eos_ids.add(gc)
    eos_ids.discard(None)
    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}

    touched = S6B.apply_portable_patches(model, base_cache, PSPECS)
    met, recs = S6B.eval_ood(model, tok, eos_ids, ood_items, ARM)
    print("OOD_R2_ARM " + json.dumps(met), flush=True)
    S6B.restore(model, base_cache, touched)

    # McNemar compose_R2 vs each already-banked arm (same suite + cap)
    met["paired_vs"] = {}
    for arm in PAIR_ARMS:
        other = _load_recs(arm)
        if other:
            met["paired_vs"][arm] = S6B.mcnemar_exact(other, recs)

    summary = {"arm": ARM, "patch_specs": PSPECS, "max_tok": MAX_TOK, "result": met}
    with open(os.path.join(OUT_DIR, "ood_compose_r2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("OOD_R2_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()