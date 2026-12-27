#!/usr/bin/env python3
"""Confirmatory private-holdout tournament for OpenEvolve Multi-LoRA Distillery.

Evaluates locked `./phase9/data/private_holdout.jsonl`
(N=179) ONCE after `dev_rerank_top3.py` pins `locked_selection.json`, under BOTH:
  - greedy (`temperature=0.0`, `k=1`)
  - sampled (`temperature=0.6`, `k=4`)

Arms:
  1. base_r1_distill_1.5b
  2. wsp_quantum_seed_compose_r2  (iter-0 seed from initial_program.py)
  3. uniform_nemotron_r16         (uniform band 0:16 Nemotron control)
  4. oe_champion                  (locked by dev_rerank_top3.py)
  5. oe_pareto_concise            (lowest solved-STEM median tokens >= seed)
  6. randctrl_s{3407,42,1337}     (3-seed QR+SVD spectrum-matched random LoRAs,
                                   keyed by champion cid)

Outputs macro-STEM, macro-OOD, solved-STEM median tokens (with paired token
saving permutation test), pooled 3-seed `randctrl_mean` contrasts, per-source
breakdowns, throughput, and automated 4-Gate Pre-Registered Acceptance Verdict
to `./phase9/results/phase2_holdout_tournament.json`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluator as ev  # noqa: E402
import initial_program as seed_prog  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_PATH = PROJECT_ROOT / "data" / "private_holdout.jsonl"
OUT_JSON = PROJECT_ROOT / "results" / "phase2_holdout_tournament.json"
LOCKED_PATH = ev.CACHE_DIR / "locked_selection.json"
RAW_DIR = PROJECT_ROOT / "work" / "holdout_tournament"
RAND_SEEDS = (3407, 42, 1337)
N_PERM = 20000
N_BOOT = 10000

_RANDCTRL_SPECTRUM_SCRIPT = r"""
import json, math, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

src_dir = Path(sys.argv[1])
dst_dir = Path(sys.argv[2])
seed = int(sys.argv[3])
dst_dir.mkdir(parents=True, exist_ok=True)

cfg = json.loads((src_dir / "adapter_config.json").read_text())
meta = json.loads((src_dir / "wsp_metadata.json").read_text())
norms = meta.get("per_tensor_norms") or {}
r_pad = int(cfg["r"])
g = torch.Generator(device="cpu").manual_seed(seed)

out_sd = {}
with safe_open(str(src_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
    keys = sorted(f.keys())
    for k in keys:
        if not k.endswith(".lora_A.weight"):
            continue
        prefix = k[: -len(".lora_A.weight")]
        wkey = prefix[len("base_model.model."):] + ".weight"
        A_ref = f.get_tensor(k)
        B_ref = f.get_tensor(prefix + ".lora_B.weight")
        out_f, _ = B_ref.shape
        _, in_f = A_ref.shape
        dtype = B_ref.dtype
        target_r = max(1, min(r_pad, int((norms.get(wkey) or {}).get("rank", r_pad))))

        # Exact QR+SVD spectrum matching to B_ref @ A_ref.
        Qb, Rb = torch.linalg.qr(B_ref.float(), mode="reduced")
        Qa, Ra = torch.linalg.qr(A_ref.float().T, mode="reduced")
        s_ref = torch.linalg.svdvals(Rb @ Ra.T)[:target_r]
        del Qb, Qa, Rb, Ra
        sqrt_s = torch.sqrt(torch.clamp(s_ref, min=0.0))
        r_eff = int(sqrt_s.numel())

        qU, _ = torch.linalg.qr(torch.randn((out_f, r_eff), generator=g), mode="reduced")
        qV, _ = torch.linalg.qr(torch.randn((in_f, r_eff), generator=g), mode="reduced")
        B_new = torch.zeros((out_f, r_pad), dtype=dtype)
        A_new = torch.zeros((r_pad, in_f), dtype=dtype)
        B_new[:, :r_eff] = (qU * sqrt_s.unsqueeze(0)).to(dtype)
        A_new[:r_eff, :] = (sqrt_s.unsqueeze(1) * qV.T).to(dtype)
        out_sd[prefix + ".lora_B.weight"] = B_new.contiguous()
        out_sd[prefix + ".lora_A.weight"] = A_new.contiguous()

(dst_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
save_file(
    out_sd,
    str(dst_dir / "adapter_model.safetensors"),
    metadata={"seed": str(seed), "is_randctrl": "true", "match": "qr_svd_spectrum"},
)
(dst_dir / "wsp_metadata.json").write_text(
    json.dumps({**meta, "is_randctrl": True, "seed": seed, "match": "qr_svd_spectrum"}, indent=2) + "\n"
)
print(f"WROTE spectrum-matched randctrl {dst_dir} (seed={seed}, r={r_pad})")
"""


def _build_randctrl_lora(champ_lora_dir: Path, champ_cid: str, seed: int) -> Path:
    dst = ev.LORAS_ROOT / f"holdout_randctrl_{champ_cid}_s{seed}"
    if (dst / "adapter_model.safetensors").exists():
        return dst
    proc = subprocess.run(
        [ev.WSP_PYTHON, "-c", _RANDCTRL_SPECTRUM_SCRIPT, str(champ_lora_dir), str(dst), str(seed)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"randctrl generation failed (seed={seed}): {proc.stderr or proc.stdout}")
    return dst


def _pick_candidates(champ_cid: str | None, pareto_cid: str | None, locked_path: Path) -> tuple[str, str | None, str]:
    if champ_cid is None and locked_path.exists():
        locked = json.loads(locked_path.read_text())
        champ_cid = str(locked["oe_champion"]["cid"])
        if pareto_cid is None and locked.get("oe_pareto_concise"):
            pareto_cid = str(locked["oe_pareto_concise"]["cid"])
        return champ_cid, pareto_cid, str(locked_path)

    rows = []
    if ev.HISTORY_JSONL.exists():
        with open(ev.HISTORY_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    by_cid = {r["cid"]: r for r in rows}
    if not by_cid and not champ_cid:
        raise RuntimeError(
            f"Neither {locked_path} nor {ev.HISTORY_JSONL} found; run dev_rerank_top3.py or pass --champion-cid"
        )
    if champ_cid is None:
        champ_cid = max(by_cid.values(), key=lambda r: float(r["combined_score"]))["cid"]
    if pareto_cid is None and by_cid:
        _, seed_cid = ev.validate_and_canonicalize_recipe(seed_prog.build_recipe())
        seed_macro = float((by_cid.get(seed_cid) or {}).get("macro_stem_acc", 0.0))
        eligible = [
            r for r in by_cid.values()
            if r["cid"] != champ_cid
            and float(r.get("macro_stem_acc", 0.0)) >= seed_macro
            and float(r.get("guardrail_penalty", 1.0)) == 0.0
            and r.get("solved_stem_med_tokens") is not None
        ]
        if eligible:
            pareto_cid = min(eligible, key=lambda r: float(r["solved_stem_med_tokens"]))["cid"]
    return champ_cid, pareto_cid, "cli_or_history_fallback"


def _compile_seed_and_uniform() -> tuple[tuple[str, Path], tuple[str, Path]]:
    seed_can, seed_cid = ev.validate_and_canonicalize_recipe(seed_prog.build_recipe())
    seed_dir, _ = ev.compile_recipe_to_lora(seed_can, seed_cid)

    uni_raw = {
        "name": "uniform_nemotron_r16",
        "global_alpha": 1.0,
        "max_rank": 16,
        "donors": [
            {
                "basis_dir": seed_prog.NEMOTRON_BASIS,
                "weight": 1.0,
                "band_weights": {"0:16": 1.0},
            }
        ],
    }
    uni_can, uni_cid = ev.validate_and_canonicalize_recipe(uni_raw)
    uni_dir, _ = ev.compile_recipe_to_lora(uni_can, uni_cid)
    return (seed_cid, seed_dir), (uni_cid, uni_dir)


def _load_valid_jsonl_done(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    done: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r.get("detail", "")).startswith("error:"):
                continue  # Never treat error rows as completed on resume.
            done[(str(r["id"]), int(r.get("sample_idx", 0)))] = r
    return done


def _run_arm_mode(
    arm_name: str,
    arm_cid: str,
    model_name: str,
    items: list[dict[str, Any]],
    mode: str,
    temperature: float,
    k: int,
) -> tuple[list[dict[str, Any]], float]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / f"{arm_name}_{arm_cid}_{mode}.jsonl"
    done = _load_valid_jsonl_done(out_path)
    todo = [
        (it, si, 1000 * si + idx)
        for idx, it in enumerate(items)
        for si in range(k)
        if (str(it["id"]), si) not in done
    ]
    t0 = time.monotonic()
    error_count = 0
    sample_errs: list[str] = []
    if todo:
        with open(out_path, "a", encoding="utf-8") as f, concurrent.futures.ThreadPoolExecutor(max_workers=ev.MAX_WORKERS) as ex:
            futs = [ex.submit(ev._infer_one, model_name, it, si, temperature, sd) for it, si, sd in todo]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                f.write(json.dumps(rec) + "\n")
                f.flush()
                if str(rec.get("detail", "")).startswith("error:"):
                    error_count += 1
                    if len(sample_errs) < 3:
                        sample_errs.append(str(rec.get("detail", "")))
                else:
                    done[(str(rec["id"]), int(rec["sample_idx"]))] = rec
    elapsed = time.monotonic() - t0
    expected = len(items) * k
    if error_count > 0 or len(done) != expected:
        raise RuntimeError(
            f"Holdout arm {arm_name} ({arm_cid}, {mode}) incomplete: "
            f"errors={error_count}, valid={len(done)}/{expected}, sample={sample_errs}"
        )
    return list(done.values()), elapsed


def _problem_means(records: list[dict[str, Any]], sources: tuple[str, ...] | None = None) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for r in records:
        if sources is not None and r["source"] not in sources:
            continue
        buckets.setdefault(str(r["id"]), []).append(1.0 if r["passed"] else 0.0)
    return {pid: sum(vs) / len(vs) for pid, vs in buckets.items()}


def _paired_means_test(
    ref_map: dict[str, float],
    arm_map: dict[str, float],
    seed: int = 2026,
) -> dict[str, Any]:
    if ev._EXTERNAL_SCORERS is not None and hasattr(ev._EXTERNAL_SCORERS, "paired_per_problem_means_test"):
        res = ev._EXTERNAL_SCORERS.paired_per_problem_means_test(
            ref_map, arm_map, n_perm=N_PERM, n_boot=N_BOOT, seed=seed
        )
        return {
            "n_problems": res["n_problems"],
            "arm_mean": round(float(res["avg_b"]), 4),
            "ref_mean": round(float(res["avg_a"]), 4),
            "delta": round(float(res["delta_avg"]), 4),
            "ci95": [round(float(x), 4) for x in res["ci95"]],
            "perm_p": round(float(res["perm_p"]), 6),
        }
    ids = sorted(set(arm_map) & set(ref_map))
    if not ids:
        return {"n_problems": 0, "arm_mean": 0.0, "ref_mean": 0.0, "delta": 0.0, "ci95": [0.0, 0.0], "perm_p": 1.0}
    diffs = [arm_map[i] - ref_map[i] for i in ids]
    n = len(diffs)
    obs = sum(diffs) / n
    rng = random.Random(seed)
    abs_obs = abs(obs) - 1e-12
    ge = sum(1 for _ in range(N_PERM) if abs(sum(d if rng.getrandbits(1) else -d for d in diffs) / n) >= abs_obs)
    perm_p = (ge + 1) / (N_PERM + 1)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return {
        "n_problems": n,
        "arm_mean": round(sum(arm_map[i] for i in ids) / n, 4),
        "ref_mean": round(sum(ref_map[i] for i in ids) / n, 4),
        "delta": round(obs, 4),
        "ci95": [round(boots[int(0.025 * N_BOOT)], 4), round(boots[int(0.975 * N_BOOT)], 4)],
        "perm_p": round(perm_p, 6),
    }


def _paired_stats(
    arm_recs: list[dict[str, Any]],
    ref_recs: list[dict[str, Any]],
    sources: tuple[str, ...] | None,
    seed: int = 2026,
) -> dict[str, Any]:
    return _paired_means_test(_problem_means(ref_recs, sources), _problem_means(arm_recs, sources), seed=seed)


def _paired_solved_token_test(
    arm_recs: list[dict[str, Any]],
    ref_recs: list[dict[str, Any]],
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired problem-level token delta (arm - ref) on STEM items solved by BOTH."""
    ab: dict[str, list[float]] = {}
    rb: dict[str, list[float]] = {}
    for r in arm_recs:
        if r["source"] in ev.STEM_SOURCES and r["passed"]:
            ab.setdefault(str(r["id"]), []).append(float(r["gen_tokens"]))
    for r in ref_recs:
        if r["source"] in ev.STEM_SOURCES and r["passed"]:
            rb.setdefault(str(r["id"]), []).append(float(r["gen_tokens"]))
    am = {pid: statistics.median(vs) for pid, vs in ab.items()}
    rm = {pid: statistics.median(vs) for pid, vs in rb.items()}
    res = _paired_means_test(rm, am, seed=seed)
    res["rel_saving"] = (
        round((res["ref_mean"] - res["arm_mean"]) / res["ref_mean"], 4)
        if res["ref_mean"] > 0
        else 0.0
    )
    return res


def _pool_randctrl_means(
    mode_recs: dict[str, list[dict[str, Any]]],
    sources: tuple[str, ...] | None,
) -> dict[str, float]:
    per_seed = [_problem_means(mode_recs[f"randctrl_s{s}"], sources) for s in RAND_SEEDS]
    ids = sorted(set.intersection(*(set(m.keys()) for m in per_seed)))
    return {pid: sum(m[pid] for m in per_seed) / len(per_seed) for pid in ids}


def _summarize(records: list[dict[str, Any]], elapsed_s: float) -> dict[str, Any]:
    agg = ev._aggregate(records)
    gen_tok = sum(int(r["gen_tokens"]) for r in records)
    agg["wall_seconds"] = round(elapsed_s, 2)
    agg["total_gen_tokens"] = gen_tok
    agg["tokens_per_sec"] = round(gen_tok / elapsed_s, 2) if elapsed_s > 0 else 0.0
    all_toks = [float(r["gen_tokens"]) for r in records]
    agg["median_all_tokens"] = round(statistics.median(all_toks), 1) if all_toks else 0.0
    return agg


def _evaluate_4_gates(
    arm_name: str,
    mode_sum: dict[str, Any],
    comps: dict[str, Any],
) -> dict[str, Any]:
    base = mode_sum["base_r1_distill_1.5b"]
    arm = mode_sum[arm_name]
    c_base = comps[f"{arm_name}_vs_base_r1_distill_1.5b"]
    c_seed = comps[f"{arm_name}_vs_wsp_quantum_seed_compose_r2"]
    c_uni = comps[f"{arm_name}_vs_uniform_nemotron_r16"]
    c_rm = comps[f"{arm_name}_vs_randctrl_mean"]

    g1_pass = bool(c_base["stem"]["delta"] > 0 and c_base["stem"]["perm_p"] < 0.05 and arm["macro_stem_acc"] >= mode_sum["wsp_quantum_seed_compose_r2"]["macro_stem_acc"])
    g2_acc_win = c_uni["stem"]["delta"] > 0 and c_uni["stem"]["perm_p"] < 0.05
    g2_eff_win = (
        arm["macro_stem_acc"] >= mode_sum["uniform_nemotron_r16"]["macro_stem_acc"] - 0.01
        and c_uni["solved_stem_tokens"]["delta"] < 0
        and c_uni["solved_stem_tokens"]["perm_p"] < 0.05
    )
    g2_pass = bool(g2_acc_win or g2_eff_win)
    g3_pass = bool(c_rm["stem"]["delta"] > 0 and c_rm["stem"]["perm_p"] < 0.05)

    g4_checks = {
        "macro_ood_ok": arm["macro_ood_acc"] >= base["macro_ood_acc"] - 0.03,
        "humaneval_ok": arm["humaneval_acc"] >= base["humaneval_acc"] - 0.05,
        "json_tool_ok": arm["json_tool_acc"] >= base["json_tool_acc"] - 0.05,
        "ifeval_ok": arm["ifeval_acc"] >= base["ifeval_acc"] - 0.05,
        "looping_ok": arm["looping_rate"] <= base["looping_rate"] + 0.03,
        "hit_max_ok": arm["hit_max_tokens"] <= base["hit_max_tokens"] + 0.05,
    }
    g4_pass = all(g4_checks.values())
    return {
        "gate1_beats_base_and_ge_seed": g1_pass,
        "gate2_beats_uniform_nemotron_r16": g2_pass,
        "gate3_beats_randctrl_mean_spectrum_matched": g3_pass,
        "gate4_guardrails_intact": g4_pass,
        "gate4_details": g4_checks,
        "all_4_gates_passed": bool(g1_pass and g2_pass and g3_pass and g4_pass),
        "seed_stem_delta": c_seed["stem"]["delta"],
    }


def _contrast_pack(
    arm_recs: list[dict[str, Any]],
    ref_recs: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "stem": _paired_stats(arm_recs, ref_recs, ev.STEM_SOURCES),
        "ood": _paired_stats(arm_recs, ref_recs, ev.OOD_SOURCES),
        "json_tool": _paired_stats(arm_recs, ref_recs, ("JSON-ToolCall",)),
        "humaneval": _paired_stats(arm_recs, ref_recs, ("HumanEval",)),
        "ifeval": _paired_stats(arm_recs, ref_recs, ("IFEval",)),
        "solved_stem_tokens": _paired_solved_token_test(arm_recs, ref_recs),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion-cid", default=None)
    ap.add_argument("--pareto-cid", default=None)
    ap.add_argument("--locked-selection", default=str(LOCKED_PATH))
    ap.add_argument("--k-sample", type=int, default=4)
    ap.add_argument("--output", default=str(OUT_JSON))
    args = ap.parse_args()

    with open(HOLDOUT_PATH, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    champ_cid, pareto_cid, sel_source = _pick_candidates(args.champion_cid, args.pareto_cid, Path(args.locked_selection))
    champ_dir = ev.LORAS_ROOT / f"oe_{champ_cid}"
    if not (champ_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Champion adapter missing: {champ_dir}")

    (seed_cid, seed_dir), (uni_cid, uni_dir) = _compile_seed_and_uniform()
    arms: list[tuple[str, str, str | None]] = [
        ("base_r1_distill_1.5b", "base", None),
        ("wsp_quantum_seed_compose_r2", seed_cid, str(seed_dir)),
        ("uniform_nemotron_r16", uni_cid, str(uni_dir)),
        ("oe_champion", champ_cid, str(champ_dir)),
    ]
    if pareto_cid:
        pdir = ev.LORAS_ROOT / f"oe_{pareto_cid}"
        if (pdir / "adapter_model.safetensors").exists():
            arms.append(("oe_pareto_concise", pareto_cid, str(pdir)))
    for sd in RAND_SEEDS:
        rdir = _build_randctrl_lora(champ_dir, champ_cid, sd)
        arms.append((f"randctrl_s{sd}", f"{champ_cid}_s{sd}", str(rdir)))

    modes = [("greedy_T0", 0.0, 1), (f"sampled_T0.6_k{args.k_sample}", 0.6, args.k_sample)]
    report: dict[str, Any] = {
        "holdout_path": str(HOLDOUT_PATH),
        "n_items": len(items),
        "selection_source": sel_source,
        "champion_cid": champ_cid,
        "pareto_cid": pareto_cid,
        "seed_cid": seed_cid,
        "uniform_cid": uni_cid,
        "randctrl_match": "qr_svd_spectrum",
        "n_perm": N_PERM,
        "n_boot": N_BOOT,
        "modes": {},
    }

    target_arms = ["oe_champion"] + (["oe_pareto_concise"] if any(a[0] == "oe_pareto_concise" for a in arms) else [])
    ref_arms = ["base_r1_distill_1.5b", "wsp_quantum_seed_compose_r2", "uniform_nemotron_r16"] + [
        f"randctrl_s{s}" for s in RAND_SEEDS
    ]

    for mode_name, temp, k in modes:
        mode_recs: dict[str, list[dict[str, Any]]] = {}
        mode_sum: dict[str, Any] = {}
        for arm_name, arm_cid, local_lora in arms:
            if local_lora is None:
                recs, dt = _run_arm_mode(arm_name, arm_cid, ev.BASE_MODEL_NAME, items, mode_name, temp, k)
            else:
                lname = f"ho_{arm_name}_{arm_cid}"
                lpod = f"{ev.LORA_POD_PREFIX}/{Path(local_lora).name}"
                code, resp = ev._http_json(
                    f"{ev.VLLM_BASE_URL}/load_lora_adapter",
                    {"lora_name": lname, "lora_path": lpod, "load_inplace": True},
                    timeout=60.0,
                )
                if code != 200:
                    raise RuntimeError(f"load_lora_adapter failed for {arm_name}: HTTP {code} {resp}")
                try:
                    recs, dt = _run_arm_mode(arm_name, arm_cid, lname, items, mode_name, temp, k)
                finally:
                    ev._http_json(f"{ev.VLLM_BASE_URL}/unload_lora_adapter", {"lora_name": lname}, timeout=30.0)
            mode_recs[arm_name] = recs
            mode_sum[arm_name] = _summarize(recs, dt)

        # Pooled 3-seed random control summary & per-problem means.
        rm_stem = _pool_randctrl_means(mode_recs, ev.STEM_SOURCES)
        rm_ood = _pool_randctrl_means(mode_recs, ev.OOD_SOURCES)
        rm_jt = _pool_randctrl_means(mode_recs, ("JSON-ToolCall",))
        rm_he = _pool_randctrl_means(mode_recs, ("HumanEval",))
        rm_if = _pool_randctrl_means(mode_recs, ("IFEval",))
        mode_sum["randctrl_mean"] = {
            "macro_stem_acc": round(statistics.mean(mode_sum[f"randctrl_s{s}"]["macro_stem_acc"] for s in RAND_SEEDS), 4),
            "macro_ood_acc": round(statistics.mean(mode_sum[f"randctrl_s{s}"]["macro_ood_acc"] for s in RAND_SEEDS), 4),
            "solved_stem_med_tokens": round(
                statistics.mean(
                    float(mode_sum[f"randctrl_s{s}"]["solved_stem_med_tokens"] or 0.0) for s in RAND_SEEDS
                ),
                1,
            ),
        }

        comparisons: dict[str, Any] = {}
        gates: dict[str, Any] = {}
        for t_arm in target_arms:
            tr = mode_recs[t_arm]
            for ref_name in ref_arms:
                comparisons[f"{t_arm}_vs_{ref_name}"] = _contrast_pack(tr, mode_recs[ref_name])
            comparisons[f"{t_arm}_vs_randctrl_mean"] = {
                "stem": _paired_means_test(rm_stem, _problem_means(tr, ev.STEM_SOURCES)),
                "ood": _paired_means_test(rm_ood, _problem_means(tr, ev.OOD_SOURCES)),
                "json_tool": _paired_means_test(rm_jt, _problem_means(tr, ("JSON-ToolCall",))),
                "humaneval": _paired_means_test(rm_he, _problem_means(tr, ("HumanEval",))),
                "ifeval": _paired_means_test(rm_if, _problem_means(tr, ("IFEval",))),
            }
            gates[t_arm] = _evaluate_4_gates(t_arm, mode_sum, comparisons)

        report["modes"][mode_name] = {
            "arms": mode_sum,
            "comparisons": comparisons,
            "acceptance_gates": gates,
        }

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"WROTE {out_p}")
    for mn, mv in report["modes"].items():
        print(f"  [{mn}] oe_champion gates: {mv['acceptance_gates']['oe_champion']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
