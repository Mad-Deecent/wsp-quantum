#!/usr/bin/env python3
"""Two-stage dev rerank (T=0.6, k=4) locking oe_champion BEFORE holdout.

Runs after OpenEvolve's 20 greedy iterations on `dev_suite.jsonl` ONLY (refuses
`private_holdout.jsonl`). Re-evaluates:
  - Top-3 distinct recipes by greedy `combined_score`
  - Best `oe_pareto_concise` candidate (lowest solved-STEM median tokens with
    `macro_stem_acc >= seed` and `guardrail_penalty == 0`)
  - Iter-0 seed (`wsp_quantum_seed_compose_r2`)
  - Unpatched `base_r1_distill_1.5b` anchor at `T=0.6, k=4`

Writes `./phase9/work/oe_cache/locked_selection.json`
pinning `oe_champion` (`cid` + recipe path) and `oe_pareto_concise` prior to
invoking `holdout_tournament.py`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluator as ev  # noqa: E402
import initial_program as seed_prog  # noqa: E402

LOCKED_PATH = ev.CACHE_DIR / "locked_selection.json"


def _load_valid_done(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r.get("detail", "")).startswith("error:"):
                continue
            done[(str(r["id"]), int(r.get("sample_idx", 0)))] = r
    return done


def _eval_sampled_dev(
    tag: str,
    model_name: str,
    items: list[dict[str, Any]],
    temperature: float,
    k: int,
) -> tuple[dict[str, Any], float]:
    ev.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ev.CACHE_DIR / f"dev_rerank_{tag}_T{temperature}_k{k}.jsonl"
    done = _load_valid_done(out_path)
    todo = [
        (it, si, 5000 * si + idx)
        for idx, it in enumerate(items)
        for si in range(k)
        if (str(it["id"]), si) not in done
    ]
    t0 = time.monotonic()
    if todo:
        with open(out_path, "a", encoding="utf-8") as f, concurrent.futures.ThreadPoolExecutor(max_workers=ev.MAX_WORKERS) as ex:
            futs = [ex.submit(ev._infer_one, model_name, it, si, temperature, sd) for it, si, sd in todo]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if str(rec.get("detail", "")).startswith("error:"):
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    continue
                done[(str(rec["id"]), int(rec["sample_idx"]))] = rec
                f.write(json.dumps(rec) + "\n")
                f.flush()
    elapsed = time.monotonic() - t0
    expected = len(items) * k
    if len(done) < expected:
        raise RuntimeError(f"dev_rerank failed for {tag}: only {len(done)}/{expected} error-free completions")
    records = list(done.values())
    agg = ev._aggregate(records)
    agg["eval_seconds"] = round(elapsed, 2)
    return agg, elapsed


def _select_shortlist(seed_cid: str) -> tuple[list[tuple[str, str]], str | None]:
    if not ev.HISTORY_JSONL.exists():
        raise RuntimeError(f"Missing OpenEvolve history: {ev.HISTORY_JSONL}")
    by_cid: dict[str, dict[str, Any]] = {}
    with open(ev.HISTORY_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            cid = str(r["cid"])
            if cid not in by_cid or float(r["combined_score"]) > float(by_cid[cid]["combined_score"]):
                by_cid[cid] = r
    if not by_cid:
        raise RuntimeError(f"Empty OpenEvolve history: {ev.HISTORY_JSONL}")

    ranked = sorted(by_cid.values(), key=lambda r: float(r["combined_score"]), reverse=True)
    picked: list[tuple[str, str]] = []
    seen: set[str] = set()
    for r in ranked[:3]:
        cid = str(r["cid"])
        picked.append((cid, f"top_greedy_{len(picked) + 1}"))
        seen.add(cid)

    seed_macro = float((by_cid.get(seed_cid) or {}).get("macro_stem_acc", 0.0))
    pareto_pool = [
        r for r in by_cid.values()
        if float(r.get("macro_stem_acc", 0.0)) >= seed_macro
        and float(r.get("guardrail_penalty", 1.0)) == 0.0
        and r.get("solved_stem_med_tokens") is not None
    ]
    pareto_hint_cid = None
    if pareto_pool:
        best_p = min(pareto_pool, key=lambda r: float(r["solved_stem_med_tokens"]))
        pareto_hint_cid = str(best_p["cid"])
        if pareto_hint_cid not in seen:
            picked.append((pareto_hint_cid, "pareto_concise_greedy"))
            seen.add(pareto_hint_cid)

    if seed_cid not in seen:
        picked.append((seed_cid, "seed_baseline"))
        seen.add(seed_cid)
    return picked, pareto_hint_cid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--output", default=str(LOCKED_PATH))
    args = ap.parse_args()

    items = ev._load_dev_items()
    seed_can, seed_cid = ev.validate_and_canonicalize_recipe(seed_prog.build_recipe())
    ev.compile_recipe_to_lora(seed_can, seed_cid)

    shortlist, pareto_hint = _select_shortlist(seed_cid)
    base_agg, _ = _eval_sampled_dev("base_r1_distill_1.5b", ev.BASE_MODEL_NAME, items, args.temperature, args.k)
    base_anchor_p = ev.CACHE_DIR / f"base_dev_anchor_sampled_T{args.temperature}_k{args.k}.json"
    base_anchor_p.write_text(json.dumps(base_agg, indent=2) + "\n")

    results: dict[str, dict[str, Any]] = {}
    for cid, role in shortlist:
        lora_dir = ev.LORAS_ROOT / f"oe_{cid}"
        if not (lora_dir / "adapter_model.safetensors").exists():
            recipe_p = ev.CACHE_DIR / f"recipe_{cid}.json"
            if not recipe_p.exists():
                raise FileNotFoundError(f"Missing LoRA and recipe for cid={cid}")
            ev.compile_recipe_to_lora(json.loads(recipe_p.read_text()), cid)
        lname = f"rr_{cid}"
        lpod = f"{ev.LORA_POD_PREFIX}/oe_{cid}"
        code, resp = ev._http_json(
            f"{ev.VLLM_BASE_URL}/load_lora_adapter",
            {"lora_name": lname, "lora_path": lpod, "load_inplace": True},
            timeout=60.0,
        )
        if code != 200:
            raise RuntimeError(f"load_lora_adapter failed for {cid}: HTTP {code} {resp}")
        try:
            agg, _ = _eval_sampled_dev(f"oe_{cid}", lname, items, args.temperature, args.k)
        finally:
            ev._http_json(f"{ev.VLLM_BASE_URL}/unload_lora_adapter", {"lora_name": lname}, timeout=30.0)
        fit = ev._score_fitness(agg, base_agg)
        results[cid] = {
            "cid": cid,
            "role": role,
            "recipe_path": str(ev.CACHE_DIR / f"recipe_{cid}.json"),
            "lora_dir": str(lora_dir),
            "agg": agg,
            "fitness": fit,
        }

    # Lock champion strictly on T=0.6, k=4 dev score.
    champ_cid = max(results, key=lambda c: float(results[c]["fitness"]["combined_score"]))
    seed_macro_s = float(results[seed_cid]["agg"]["macro_stem_acc"]) if seed_cid in results else float(base_agg["macro_stem_acc"])
    pareto_elig = [
        c for c, d in results.items()
        if c != champ_cid
        and float(d["agg"]["macro_stem_acc"]) >= seed_macro_s
        and float(d["fitness"]["guardrail_penalty"]) == 0.0
        and d["agg"].get("solved_stem_med_tokens") is not None
    ]
    pareto_cid = (
        min(pareto_elig, key=lambda c: float(results[c]["agg"]["solved_stem_med_tokens"]))
        if pareto_elig
        else None
    )

    locked = {
        "dev_suite_path": str(ev.DEV_SUITE_PATH),
        "n_dev_items": len(items),
        "temperature": args.temperature,
        "k": args.k,
        "seed_cid": seed_cid,
        "pareto_greedy_hint_cid": pareto_hint,
        "oe_champion": {
            "cid": champ_cid,
            "recipe_path": results[champ_cid]["recipe_path"],
            "lora_dir": results[champ_cid]["lora_dir"],
            "combined_score": results[champ_cid]["fitness"]["combined_score"],
            "macro_stem_acc": results[champ_cid]["agg"]["macro_stem_acc"],
            "macro_ood_acc": results[champ_cid]["agg"]["macro_ood_acc"],
            "solved_stem_med_tokens": results[champ_cid]["agg"]["solved_stem_med_tokens"],
            "guardrail_penalty": results[champ_cid]["fitness"]["guardrail_penalty"],
        },
        "oe_pareto_concise": (
            {
                "cid": pareto_cid,
                "recipe_path": results[pareto_cid]["recipe_path"],
                "lora_dir": results[pareto_cid]["lora_dir"],
                "combined_score": results[pareto_cid]["fitness"]["combined_score"],
                "macro_stem_acc": results[pareto_cid]["agg"]["macro_stem_acc"],
                "macro_ood_acc": results[pareto_cid]["agg"]["macro_ood_acc"],
                "solved_stem_med_tokens": results[pareto_cid]["agg"]["solved_stem_med_tokens"],
                "guardrail_penalty": results[pareto_cid]["fitness"]["guardrail_penalty"],
            }
            if pareto_cid
            else None
        ),
        "base_dev_sampled": base_agg,
        "candidates": results,
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(locked, indent=2) + "\n")
    print(f"LOCKED oe_champion={champ_cid} oe_pareto_concise={pareto_cid} -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
