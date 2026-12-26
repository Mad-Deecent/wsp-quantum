"""Host-side resumable CPU Lean v4.9.0 verifier driver for Stage 7 (V1.5-SFT -> V1.5-RL).

Reads GPU-generated completion JSONLs from ./work/stage7_v15/,
extracts proof bodies, verifies against frozen miniF2F statements via minif2f_verifier.py
(finite maxHeartbeats, killpg timeout, forbidden-token check, #print axioms rejecting sorryAx),
persists per-item verified records with fsync + resume, and writes summary JSON with exact
two-sided paired McNemar stats vs sft_ref and rl_ref.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from math import comb
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import minif2f_verifier as V  # noqa: E402
import stage7_v15_worker as W  # noqa: E402

WORK_DIR = Path("./work/stage7_v15")
MINIF2F_DIR = Path("./work/minif2f")
LEAN_DIR = Path("./work/lean_minif2f")


def _assert_prompt_parity(items: list[dict]) -> None:
    """Guarantee worker generation prompt and verifier prompt cannot silently drift."""
    for it in items[:20]:
        p_ver = V.make_prover_v15_prompt(it)
        p_wrk = W.make_prompt(it)
        assert p_ver == p_wrk, f"Prompt drift detected on {it['id']}"


def mcnemar_exact(ref_map: dict[str, bool], cand_map: dict[str, bool]) -> dict:
    ids = sorted(set(ref_map) & set(cand_map))
    rescues = sum(1 for i in ids if cand_map[i] and not ref_map[i])
    regressions = sum(1 for i in ids if not cand_map[i] and ref_map[i])
    n = rescues + regressions
    if n == 0:
        p = 1.0
    else:
        k = min(rescues, regressions)
        p = min(1.0, 2.0 * sum(comb(n, j) for j in range(k + 1)) / (2 ** n))
    return {"n_paired": len(ids), "rescues": rescues, "regressions": regressions, "net": rescues - regressions, "mcnemar_p": round(p, 6)}


def verify_arm(split: str, arm: str, items_by_id: dict[str, dict], timeout_s: int, max_heartbeats: int) -> dict:
    gen_p = WORK_DIR / f"{split}_{arm}.jsonl"
    if not gen_p.exists():
        raise FileNotFoundError(f"Missing generation file: {gen_p}")
    out_p = WORK_DIR / f"verified_{split}_{arm}.jsonl"
    gen_rows = [json.loads(l) for l in gen_p.read_text().splitlines() if l.strip()]

    done: dict[str, dict] = {}
    if out_p.exists():
        for l in out_p.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["id"]] = r

    t0 = time.time()
    todo = [r for r in gen_rows if r["id"] not in done]
    print(f"[verify:{arm}] split={split} total={len(gen_rows)} resume_done={len(done)} todo={len(todo)}", flush=True)
    with open(out_p, "a") as fout:
        for idx, g in enumerate(todo, 1):
            it = items_by_id[g["id"]]
            body = V.extract_proof_body(g.get("completion", ""), g["id"])
            res = V.verify_proof(
                it,
                body,
                lean_dir=LEAN_DIR,
                timeout_s=timeout_s,
                max_heartbeats=max_heartbeats,
            )
            rec = {
                "id": g["id"],
                "split": split,
                "arm": arm,
                "valid": res["valid"],
                "reason": res["reason"],
                "axioms": res.get("axioms", []),
                "detail": res.get("detail", ""),
                "gen_tokens": g.get("gen_tokens"),
                "hit_eos": g.get("hit_eos"),
                "hit_max_tokens": g.get("hit_max_tokens"),
                "has_close_fence": g.get("has_close_fence"),
                "body_len": len(body),
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            os.fsync(fout.fileno())
            done[g["id"]] = rec
            if idx % 8 == 0 or idx == len(todo):
                ok_so_far = sum(1 for r in done.values() if r["valid"])
                print(f"[verify:{arm}] {idx}/{len(todo)} done | valid={ok_so_far}/{len(done)} | elapsed={time.time()-t0:.1f}s", flush=True)

    all_recs = [done[g["id"]] for g in gen_rows]
    reasons = Counter(r["reason"].split(":", 1)[0] for r in all_recs)
    n_valid = sum(1 for r in all_recs if r["valid"])
    return {
        "arm": arm,
        "split": split,
        "n": len(all_recs),
        "valid": n_valid,
        "acc": round(n_valid / max(len(all_recs), 1), 4),
        "hit_eos": sum(1 for r in all_recs if r["hit_eos"]),
        "hit_max": sum(1 for r in all_recs if r["hit_max_tokens"]),
        "reasons": dict(reasons),
        "wall_s": round(time.time() - t0, 1),
        "_valid_map": {r["id"]: bool(r["valid"]) for r in all_recs},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--arms", required=True, help="Comma-separated arm names")
    ap.add_argument("--timeout-s", type=int, default=60)
    ap.add_argument("--max-heartbeats", type=int, default=200000)
    args = ap.parse_args()

    items = [json.loads(l) for l in (MINIF2F_DIR / f"{args.split}.jsonl").read_text().splitlines() if l.strip()]
    _assert_prompt_parity(items)
    items_by_id = {it["id"]: it for it in items}

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    summaries = [verify_arm(args.split, a, items_by_id, args.timeout_s, args.max_heartbeats) for a in arms]
    by_arm = {s["arm"]: s for s in summaries}

    for s in summaries:
        for ref in ("sft_ref", "rl_ref"):
            if ref in by_arm and s["arm"] != ref:
                s[f"paired_vs_{ref}"] = mcnemar_exact(by_arm[ref]["_valid_map"], s["_valid_map"])
    for s in summaries:
        s.pop("_valid_map", None)

    out_sum = WORK_DIR / f"verified_summary_{args.split}.json"
    with open(out_sum, "w") as f:
        json.dump(
            {
                "split": args.split,
                "lean_toolchain": "leanprover/lean4:v4.9.0",
                "mathlib_tag": "v4.9.0",
                "max_heartbeats": args.max_heartbeats,
                "timeout_s": args.timeout_s,
                "search_budget": "single_pass_greedy_pass@1",
                "arms": summaries,
            },
            f,
            indent=2,
        )
    print(f"VERIFIED_SUMMARY written to {out_sum}")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
