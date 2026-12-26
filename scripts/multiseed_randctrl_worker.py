"""Multiseed spectrum-matched random controls on heldout (Critique F follow-up).

Question: Stage 2B banked a SINGLE spectrum-matched random control
(randctrl_all28_r8, seed=3407: 7/64 = 10.94%, paired +4/-4 net 0 vs base,
edited_frac 0.005228). One control seed cannot separate "random directions
are noise" from "this seed got lucky". Run the SAME arm at seeds 42 and
1337 and combine with the banked 3407 into a 3-seed null distribution
(N=64 heldout, Critique F).

HARNESS DISCIPLINE:
- stage2b_worker.py imported VERBATIM (same prompts, scorer, left-padding
  slicing at prompt_len, loop metrics, spectrum-matched random graft via
  apply_svd_graft(random_seed=...), paired_diff) -> S2B.OUT_DIR redirected
  to /work/multiseed_randctrl so stage2b/ outputs are untouched.
- Read-only inputs (sha256 recorded before/after, verified unchanged):
    /data/heldout.jsonl                              (N=64)
    /work/stage1/deepseek_r1_1.5b_heldout.jsonl      (base, N=64)
    /work/stage2b/heldout_randctrl_all28_r8.jsonl    (banked seed=3407, N=64)
- Loud N guards before any GPU work (no silent subset evaluation).
- Per-arm JSONL (fsync at arm end inside evaluate_heldout) + summary
  rewritten atomically (tmp + fsync + os.replace + dir fsync) after EVERY
  arm -> a deadline kill loses <=1 in-flight arm; partial sweep is valid.
- Exact two-sided McNemar p mirrors stage5a_worker.mcnemar_exact
  (2 * sum_{j<=k} C(n,j) * 0.5^n, capped at 1.0) applied to paired_diff
  rescues/regressions, since stage2b's paired_diff reports counts only.
"""
import hashlib
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import stage2b_worker as S2B  # verbatim harness: prompts/scorer/padding/graft/paired_diff

S2B.OUT_DIR = "/work/multiseed_randctrl"  # redirect; stage2b/ untouched
OUT_DIR = S2B.OUT_DIR

DATA_HELDOUT = "/data/heldout.jsonl"
BASE_HELDOUT = "/work/stage1/deepseek_r1_1.5b_heldout.jsonl"
BANKED_RANDCTRL = "/work/stage2b/heldout_randctrl_all28_r8.jsonl"
READ_ONLY_INPUTS = [DATA_HELDOUT, BASE_HELDOUT, BANKED_RANDCTRL]
EXPECTED_N = 64
RANK = 8
NEW_SEEDS = [42, 1337]
BANKED_SEED = 3407

ALL_SUFS = [
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
]
ALL28 = list(range(28))


def sha16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_jsonl(path: str) -> list:
    return [json.loads(l) for l in open(path) if l.strip()]


def mcnemar_p(rescues: int, regressions: int) -> float:
    """Exact two-sided McNemar p — same formula as stage5a_worker.mcnemar_exact."""
    n = rescues + regressions
    k = min(rescues, regressions)
    return min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) * (0.5 ** n)) if n else 1.0


def paired_with_p(base_recs: list, cand_recs: list) -> dict:
    d = S2B.paired_diff(base_recs, cand_recs)
    d["mcnemar_p"] = round(mcnemar_p(d["rescues"], d["regressions"]), 6)
    return d


def write_summary(summary: dict):
    """Atomic + durable: tmp -> fsync -> os.replace -> dir fsync."""
    tmp = os.path.join(OUT_DIR, "multiseed_randctrl_summary.json.tmp")
    final = os.path.join(OUT_DIR, "multiseed_randctrl_summary.json")
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    dfd = os.open(OUT_DIR, os.O_DIRECTORY)
    os.fsync(dfd)
    os.close(dfd)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    # Loud guards: every input must be exactly N=64 before any GPU work.
    heldout = load_jsonl(DATA_HELDOUT)
    base_recs = load_jsonl(BASE_HELDOUT)
    banked_recs = load_jsonl(BANKED_RANDCTRL)
    for tag, recs in [("heldout", heldout), ("base", base_recs), ("banked_randctrl_3407", banked_recs)]:
        if len(recs) != EXPECTED_N:
            raise RuntimeError(f"{tag}: N={len(recs)} != {EXPECTED_N}")

    input_sha_before = {p: sha16(p) for p in READ_ONLY_INPUTS}

    base_acc = sum(r["verdict"] == "correct" for r in base_recs) / len(base_recs)
    banked_acc = sum(r["verdict"] == "correct" for r in banked_recs) / len(banked_recs)
    banked_paired = paired_with_p(base_recs, banked_recs)

    print("MULTISEED_RANDCTRL_START " + json.dumps({
        "arm": "randctrl_all28_r8",
        "seeds_new": NEW_SEEDS,
        "seeds_banked": [BANKED_SEED],
        "heldout_n": len(heldout),
        "rank": RANK,
        "max_tok": S2B.HOLD_MAX_TOK,
        "batch_size": S2B.BATCH_SIZE,
        "out_dir": OUT_DIR,
        "base_acc": round(base_acc, 4),
        "banked_randctrl_3407": {"acc": round(banked_acc, 4), "paired_vs_base": banked_paired},
    }), flush=True)

    tok = AutoTokenizer.from_pretrained(S2B.BASE_DIR)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        S2B.BASE_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)
    eos_ids.discard(None)

    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
    ref_tensors = S2B.load_ref_tensors(S2B.REF_DIR)

    summary = {
        "probe": "wsp-quantum-multiseed-randctrl",
        "critique": "F (single-seed-3407 random-control limitation)",
        "question": "does the rank-8 spectrum-matched random control on heldout (N=64) stay a null across seeds? banked seed=3407: 7/64 (10.94%), +4/-4 net 0; new seeds 42 + 1337",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "config": {
            "arm": "randctrl_all28_r8",
            "rank": RANK,
            "seeds_new": NEW_SEEDS,
            "seeds_banked": [BANKED_SEED],
            "heldout_n": len(heldout),
            "max_tok": S2B.HOLD_MAX_TOK,
            "batch_size": S2B.BATCH_SIZE,
            "read_only_inputs": {
                "heldout": DATA_HELDOUT,
                "base": BASE_HELDOUT,
                "banked_randctrl": BANKED_RANDCTRL,
            },
            "harness": "stage2b_worker.py imported verbatim (apply_svd_graft/evaluate_heldout/paired_diff)",
        },
        "baselines": {
            "base": {
                "n": len(base_recs),
                "correct": sum(r["verdict"] == "correct" for r in base_recs),
                "acc": round(base_acc, 4),
            },
            "randctrl_seed3407_banked": {
                "n": len(banked_recs),
                "correct": sum(r["verdict"] == "correct" for r in banked_recs),
                "acc": round(banked_acc, 4),
                "paired_vs_base": banked_paired,
                "source": BANKED_RANDCTRL,
            },
        },
        "arms": [],
        "input_sha256_before": input_sha_before,
    }
    write_summary(summary)

    for seed in NEW_SEEDS:
        t0 = time.time()
        name = f"randctrl_all28_r8_seed{seed}"
        touched, eff_p, eff_f = S2B.apply_svd_graft(
            model, base_cache, ref_tensors, ALL28, ALL_SUFS, RANK, random_seed=seed
        )
        save_p = os.path.join(OUT_DIR, f"heldout_{name}.jsonl")
        met, recs = S2B.evaluate_heldout(model, tok, eos_ids, heldout, save_p)
        S2B.restore(model, base_cache, touched)
        met["eval_wall_s"] = met.pop("wall_s")
        row = {
            "name": name,
            "arm": "randctrl_all28_r8",
            "split": "heldout",
            "seed": seed,
            "rank": RANK,
            "random_control": True,
            "edited_weights": eff_p,
            "edited_frac": eff_f,
            "paired_vs_base": paired_with_p(base_recs, recs),
            "arm_wall_s": round(time.time() - t0, 1),
            **met,
        }
        summary["arms"].append(row)
        summary["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_summary(summary)  # after EVERY arm: bounded loss on deadline kill
        print("MULTISEED_RANDCTRL_ARM " + json.dumps({k: v for k, v in row.items() if k != "by_source"}), flush=True)

    # Combine banked + new into the 3-seed null distribution.
    null_accs = [
        round(sum(r["verdict"] == "correct" for r in banked_recs) / len(banked_recs), 4),
        *[a["acc"] for a in summary["arms"]],
    ]
    null_nets = [banked_paired["net"], *[a["paired_vs_base"]["net"] for a in summary["arms"]]]
    summary["null_distribution"] = {
        "seeds": [BANKED_SEED] + NEW_SEEDS,
        "accs": null_accs,
        "paired_nets_vs_base": null_nets,
        "mean_acc": round(statistics.mean(null_accs), 4),
        "stdev_acc": round(statistics.stdev(null_accs), 4),
        "mean_net": round(statistics.mean(null_nets), 4),
    }

    # Read-only input integrity: verify unchanged.
    input_sha_after = {p: sha16(p) for p in READ_ONLY_INPUTS}
    summary["input_sha256_after"] = input_sha_after
    summary["inputs_untouched"] = input_sha_before == input_sha_after
    summary["status"] = "complete"
    summary["total_wall_s"] = round(time.time() - t_start, 1)
    write_summary(summary)
    print("MULTISEED_RANDCTRL_DONE " + json.dumps({
        "arms": len(summary["arms"]),
        "inputs_untouched": summary["inputs_untouched"],
        "null_distribution": summary["null_distribution"],
        "total_wall_s": summary["total_wall_s"],
    }), flush=True)


if __name__ == "__main__":
    main()