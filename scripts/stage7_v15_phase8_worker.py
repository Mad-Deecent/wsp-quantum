"""Phase 8 Track A.1 worker — Stage 7 V1.5 sampled pass@4 rank curve + necessity test.

6 arms (miniF2F-test N=244, T=0.6, k=4, top_p=0.95, max_new_tok=1024):
  graft_all30_r4, graft_all30_r8,
  randctrl_all30_r16_s3407, randctrl_all30_r16_s42, randctrl_all30_r16_s1337,
  residual_drop_r16 (W_sft + (dW - dW_16): tests NECESSITY of top-16!)

Imports banked helpers verbatim from stage7_v15_worker and stage7_v15_sampled_worker.
Writes ONLY to /work/stage7_v15_sampled/ (disjoint arm JSONLs +
gen_summary_sampled_test_phase8.json; never touches banked summaries).
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
for _p in ("/code", _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage7_v15_worker import (  # noqa: E402
    PROJ_TAGS,
    load_safetensors_cpu,
    parse_arm,
    apply_svd_arm,
    restore_from_cpu,
)
from stage7_v15_sampled_worker import (  # noqa: E402
    WORK,
    SFT_DIR,
    RL_DIR,
    MINIF2F_DIR,
    OUT_DIR,
    SPLIT,
    MAX_NEW_TOK,
    K_SAMPLES,
    TEMPERATURE,
    TOP_P,
    BATCH_SIZE,
    SEED,
    sha256_file,
    generate_sampled_arm,
    _load_model,
)

DEFAULT_ARMS = (
    "graft_all30_r4,graft_all30_r8,"
    "randctrl_all30_r16_s3407,randctrl_all30_r16_s42,randctrl_all30_r16_s1337,"
    "residual_drop_r16"
)
ARMS = [a.strip() for a in os.environ.get("ARMS", DEFAULT_ARMS).split(",") if a.strip()]


def _apply_custom_r16(model, sft_cpu: dict, rl_cpu: dict, arm: str, svd_cache: dict) -> tuple[list[str], int]:
    """Apply randctrl_all30_r16_s<SEED> or residual_drop_r16 across all 30 layers."""
    import torch

    m_rc = re.fullmatch(r"randctrl_all30_r16_s(\d+)", arm)
    is_rc = m_rc is not None
    is_res = arm == "residual_drop_r16"
    if not (is_rc or is_res):
        raise ValueError(f"Unsupported custom arm: {arm}")
    rc_seed = int(m_rc.group(1)) if m_rc else 0
    gen = torch.Generator(device="cuda").manual_seed(rc_seed) if is_rc else None

    sd = dict(model.named_parameters())
    touched: list[str] = []
    edited_weights = 0
    for k in sorted(sd.keys()):
        param = sd[k]
        if not (k.endswith(".weight") and any(f".{t}." in k for t in PROJ_TAGS)) or param.ndim != 2:
            continue
        if k not in sft_cpu or k not in rl_cpu:
            continue
        d = (rl_cpu[k].float() - sft_cpu[k].float()).to("cuda")
        if k not in svd_cache:
            U, S, Vh = torch.linalg.svd(d, full_matrices=False)
            if S.numel() < 16:
                raise ValueError(f"Tensor {k} has only {S.numel()} singular values (< 16)")
            svd_cache[k] = (U[:, :16].contiguous().cpu(), S[:16].contiguous().cpu(), Vh[:16, :].contiguous().cpu())
        Uc, Sc, Vhc = svd_cache[k]
        U16, S16, Vh16 = Uc.to("cuda"), Sc.to("cuda"), Vhc.to("cuda")
        if is_rc:
            qU, _ = torch.linalg.qr(torch.randn(U16.shape, device="cuda", generator=gen, dtype=torch.float32), mode="reduced")
            qV, _ = torch.linalg.qr(torch.randn((Vh16.shape[1], Vh16.shape[0]), device="cuda", generator=gen, dtype=torch.float32), mode="reduced")
            delta = (qU * S16) @ qV.T
            edited_weights += U16.numel() + Vh16.numel()
        else:
            delta = d - (U16 * S16) @ Vh16
            edited_weights += d.numel()
        with torch.no_grad():
            param.copy_((sft_cpu[k].to("cuda", dtype=torch.float32) + delta).to(param.dtype))
        touched.append(k)
        del d, U16, S16, Vh16, delta
    torch.cuda.empty_cache()
    return touched, edited_weights


def main() -> None:
    import torch

    os.makedirs(OUT_DIR, exist_ok=True)
    data_path = os.path.join(MINIF2F_DIR, f"{SPLIT}.jsonl")
    input_sha_before = sha256_file(data_path)
    items = [json.loads(l) for l in open(data_path) if l.strip()]
    print(
        f"STAGE7_V15_PHASE8 start arms={ARMS} split={SPLIT} n={len(items)} k={K_SAMPLES} "
        f"max_new_tok={MAX_NEW_TOK} batch={BATCH_SIZE} T={TEMPERATURE} top_p={TOP_P} seed={SEED}",
        flush=True,
    )
    model, tok, eos_ids = _load_model(SFT_DIR)
    total_p = sum(p.numel() for p in model.parameters())
    sft_cpu = load_safetensors_cpu(SFT_DIR)
    rl_cpu = load_safetensors_cpu(RL_DIR)
    svd_cache: dict = {}
    summaries = []
    for arm in ARMS:
        if arm.startswith("randctrl_all30_r16_s") or arm == "residual_drop_r16":
            touched, ew = _apply_custom_r16(model, sft_cpu, rl_cpu, arm, svd_cache)
        else:
            touched, ew = apply_svd_arm(model, sft_cpu, rl_cpu, parse_arm(arm), svd_cache)
        s = generate_sampled_arm(
            model, tok, eos_ids, items, arm,
            {"edited_weights": ew, "edited_frac": round(ew / total_p, 6)},
        )
        restore_from_cpu(model, sft_cpu, touched)
        summaries.append(s)
        print("STAGE7_V15_PHASE8_ARM " + json.dumps(s), flush=True)
    del model, sft_cpu, rl_cpu, svd_cache
    gc.collect()
    torch.cuda.empty_cache()

    input_sha_after = sha256_file(data_path)
    inputs_untouched = input_sha_before == input_sha_after
    sum_p = os.path.join(OUT_DIR, f"gen_summary_sampled_{SPLIT}_phase8.json")
    existing = []
    if os.path.exists(sum_p):
        try:
            existing = json.load(open(sum_p)).get("arms", [])
        except Exception:
            existing = []
    by_name = {a["arm"]: a for a in existing}
    for s in summaries:
        by_name[s["arm"]] = s
    with open(sum_p, "w") as f:
        json.dump(
            {
                "split": SPLIT,
                "k_samples": K_SAMPLES,
                "max_new_tok": MAX_NEW_TOK,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "seed": SEED,
                "input_sha256_before": input_sha_before,
                "input_sha256_after": input_sha_after,
                "inputs_untouched": inputs_untouched,
                "arms": list(by_name.values()),
            },
            f,
            indent=2,
        )
    print(f"STAGE7_V15_PHASE8_ALL_DONE split={SPLIT} arms={len(summaries)} inputs_untouched={inputs_untouched}", flush=True)


if __name__ == "__main__":
    main()
