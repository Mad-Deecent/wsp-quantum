#!/usr/bin/env python3
"""Verify sampled stage7 v15 proofs with resumable checkpointing (blind)."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

script_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(script_dir))

from stage7_v15_worker import make_prompt
from verify_stage7_v15 import mcnemar_exact
from minif2f_verifier import verify_proof, make_prover_v15_prompt, extract_proof_body

WORK = Path(__file__).resolve().parent.parent / "work"
FANOUT_BIN = os.environ.get("WSP_FANOUT_BIN", str(Path.home() / ".local" / "bin" / "substrate-fanout"))
BASELINES = ("sft_ref", "rl_ref", "randctrl_all30_r8")
VerifiedKey = Tuple[str, str, int]  # (arm, raw_id, sample_idx)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def load_verified(path: Path, arm: str) -> Dict[VerifiedKey, Dict[str, Any]]:
    """Resume state keyed by (arm, raw_id, sample_idx); never collides across arms."""
    out: Dict[VerifiedKey, Dict[str, Any]] = {}
    if path.exists():
        for row in load_jsonl(path):
            out[(arm, row["id"], int(row["sample_idx"]))] = row
    return out


def check_prompt_parity(items: List[Dict[str, Any]], sampled_path: Path) -> None:
    if not sampled_path.exists():
        print(f"WARNING: {sampled_path} missing; skipping parity check", file=sys.stderr)
        return
    item_map = {it["id"]: it for it in items}
    mism = 0
    for row in load_jsonl(sampled_path):
        item = item_map.get(row["id"])
        if item is not None:
            want = hashlib.sha256(make_prompt(item).encode("utf-8")).hexdigest()
            if row.get("prompt_sha256") != want:
                mism += 1
    if items:
        assert make_prompt(items[0]) == make_prover_v15_prompt(items[0])
    if mism:
        raise RuntimeError(f"{mism} prompt hash mismatches")


def verify_fanout(todo: List[Dict[str, Any]], timeout_s: int, max_heartbeats: int,
                  concurrency: int) -> List[Dict[str, Any]]:
    """Match responses by index order; persist only rows carrying 'valid'.

    ok=False with 'valid' present is an ordinary compile_error verdict, not a
    fanout error. Rows without 'valid' are transport/actor errors: dropped so
    retries recover cleanly. Large todo lists are chunked to avoid dropped
    connections.
    """
    CHUNK = 100
    persisted: List[Dict[str, Any]] = []
    for start in range(0, len(todo), CHUNK):
        chunk = todo[start:start + CHUNK]
        persisted.extend(_verify_fanout_chunk(chunk, timeout_s, max_heartbeats, concurrency))
    return persisted


def _verify_fanout_chunk(todo: List[Dict[str, Any]], timeout_s: int, max_heartbeats: int,
                        concurrency: int) -> List[Dict[str, Any]]:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for t in todo:
            f.write(json.dumps({"id": t["id"],
                                "formal_statement": t["formal_statement"],
                                "completion": t["completion"],
                                "timeout_s": timeout_s,
                                "max_heartbeats": max_heartbeats}) + "\n")
        temp_input = f.name
    temp_output = temp_input + ".out"
    try:
        cmd = [FANOUT_BIN, "--template", "lean4-minif2f-v1", "--path", "/verify",
               "--atespace", "ate-research", "--concurrency", str(concurrency),
               "--input", temp_input, "--output", temp_output]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if r.returncode != 0:
            print(f"ERROR: substrate-fanout exited {r.returncode}", file=sys.stderr)
            return []
        persisted = []
        for i, resp in enumerate(load_jsonl(Path(temp_output))):
            if i >= len(todo):
                break
            payload = resp
            for k in ("body", "response", "result"):
                if isinstance(payload.get(k), dict):
                    payload = payload[k]
            if payload.get("id") is not None and payload["id"] != todo[i]["id"]:
                print(f"WARNING: id mismatch at index {i}; row dropped", file=sys.stderr)
                continue
            if "valid" not in payload:
                continue  # transport/actor error: not persisted; retry recovers
            persisted.append({**payload, "id": todo[i]["id"],
                              "sample_idx": todo[i]["sample_idx"], "arm": todo[i]["arm"]})
        missing = len(todo) - len(persisted)
        if missing:
            print(f"WARNING: {missing} rows unpersisted (fanout/actor errors)", file=sys.stderr)
        return persisted
    finally:
        for p in (temp_input, temp_output):
            try:
                os.unlink(p)
            except OSError:
                pass


def verify_local(todo: List[Dict[str, Any]], timeout_s: int, max_heartbeats: int,
                 verified_path: Path, all_verified: Dict[VerifiedKey, Dict[str, Any]]) -> List[Dict[str, Any]]:
    lean_dir = WORK / "lean_minif2f"
    persisted = []
    errors = 0
    with open(verified_path, "a") as f:
        for i, t in enumerate(todo, 1):
            try:
                body = extract_proof_body(t["completion"], t["id"])
                res = verify_proof(t["item"], body, lean_dir=lean_dir,
                                   timeout_s=timeout_s, max_heartbeats=max_heartbeats)
            except Exception as exc:
                errors += 1
                if errors <= 3:
                    print(f"ERROR: local verify failed on {t['fanout_id']}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            if isinstance(res, dict) and "valid" in res:
                row = {**res, "id": t["id"], "sample_idx": t["sample_idx"], "arm": t["arm"]}
                f.write(json.dumps(row) + "\n")
                persisted.append(row)
                all_verified[(t["arm"], row["id"], int(row["sample_idx"]))] = row
                if i % 20 == 0 or i == len(todo):
                    f.flush()
                    print(f"[local:{t['arm']}] {i}/{len(todo)} persisted={len(persisted)} errors={errors}", flush=True)
    if errors:
        print(f"WARNING: local verify had {errors}/{len(todo)} errors", file=sys.stderr)
    return persisted


def compute_summary(arms: List[str], all_verified: Dict[VerifiedKey, Dict[str, Any]]) -> Dict[str, Any]:
    arm_by_item: Dict[str, Dict[str, List[bool]]] = {}
    for (arm, item_id, _idx), row in all_verified.items():
        arm_by_item.setdefault(arm, {}).setdefault(item_id, []).append(bool(row.get("valid", False)))
    summary: Dict[str, Any] = {}
    item_pass: Dict[str, Dict[str, bool]] = {}
    for arm in arms:
        by_item = arm_by_item.get(arm, {})
        n_items = len(by_item)
        n_samples = sum(len(v) for v in by_item.values())
        valid_samples = sum(sum(1 for x in vs if x) for vs in by_item.values())
        pass_count = sum(1 for vs in by_item.values() if any(vs))
        rows = [r for (a, _, _), r in all_verified.items() if a == arm]
        bad_axioms = sum(1 for r in rows if str(r.get("reason", "")).startswith(("sorryAx", "disallowed_axioms")))
        forbidden_token = sum(1 for r in rows if str(r.get("reason", "")).startswith("forbidden_token"))
        item_pass[arm] = {iid: any(vs) for iid, vs in by_item.items()}
        summary[arm] = {"n_items": n_items, "n_samples": n_samples,
                        "valid_samples": valid_samples,
                        "avg_at_k": round(valid_samples / n_samples, 6) if n_samples else 0.0,
                        "pass_at_k_count": pass_count,
                        "pass_at_k": round(pass_count / n_items, 6) if n_items else 0.0,
                        "bad_axioms": bad_axioms,
                        "forbidden_token": forbidden_token}
    for arm in arms:
        for base in BASELINES:
            if base not in item_pass or arm == base:
                continue
            summary[arm][f"mcnemar_vs_{base}"] = mcnemar_exact(item_pass[base], item_pass[arm])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify sampled stage7 v15 proofs")
    parser.add_argument("--arms", default="sft_ref,rl_ref,graft_all30_r1,graft_all30_r16,randctrl_all30_r8")
    parser.add_argument("--split", default="test")
    parser.add_argument("--backend", choices=["fanout", "local"], default="fanout")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--timeout-s", type=int, default=60)
    parser.add_argument("--max-heartbeats", type=int, default=200000)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    split = args.split
    minif2f_path = WORK / "minif2f" / f"{split}.jsonl"
    sampled_dir = WORK / "stage7_v15_sampled"
    summary_path = sampled_dir / f"verified_summary_sampled_{split}.json"
    if not minif2f_path.exists():
        print(f"ERROR: {minif2f_path} does not exist", file=sys.stderr)
        sys.exit(1)

    items = load_jsonl(minif2f_path)
    if args.limit > 0:
        items = items[: args.limit]
    item_map = {it["id"]: it for it in items}
    print(f"Loaded {len(items)} items from {minif2f_path}")

    all_verified: Dict[VerifiedKey, Dict[str, Any]] = {}
    if args.summary_only:
        for arm in arms:
            vpath = sampled_dir / f"verified_sampled_{split}_{arm}.jsonl"
            if vpath.exists():
                all_verified.update(load_verified(vpath, arm))
            else:
                print(f"WARNING: no verified rows for arm {arm}", file=sys.stderr)
    else:
        if arms:
            check_prompt_parity(items, sampled_dir / f"sampled_{split}_{arms[0]}.jsonl")
        for arm in arms:
            sampled_path = sampled_dir / f"sampled_{split}_{arm}.jsonl"
            verified_path = sampled_dir / f"verified_sampled_{split}_{arm}.jsonl"
            if not sampled_path.exists():
                print(f"WARNING: {sampled_path} missing; skipping arm {arm}", file=sys.stderr)
                continue
            all_verified.update(load_verified(verified_path, arm))
            todo = []
            for row in load_jsonl(sampled_path):
                item_id, sample_idx = row["id"], int(row["sample_idx"])
                item = item_map.get(item_id)
                if item is None or (arm, item_id, sample_idx) in all_verified:
                    continue
                todo.append({"id": item_id, "sample_idx": sample_idx, "arm": arm,
                             "fanout_id": f"{item_id}__s{sample_idx}",
                             "item": item,
                             "formal_statement": item["formal_statement"],
                             "completion": row.get("completion", "")})
            if todo:
                if args.backend == "fanout":
                    persisted = verify_fanout(todo, args.timeout_s, args.max_heartbeats, args.concurrency)
                    with open(verified_path, "a") as f:
                        for row in persisted:
                            f.write(json.dumps(row) + "\n")
                            all_verified[(arm, row["id"], int(row["sample_idx"]))] = row
                else:
                    persisted = verify_local(todo, args.timeout_s, args.max_heartbeats, verified_path, all_verified)
                print(f"Arm {arm}: persisted {len(persisted)} rows")

    summary = compute_summary(arms, all_verified)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()