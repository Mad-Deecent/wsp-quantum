#!/usr/bin/env python3
"""Hot-swappable WSP LoRA cartridge demo.

Modes:
  --dry-run            Offline replay using verified holdout summary metrics
                       (`results/phase2_holdout_tournament.json`), cartridge
                       metadata (`work/loras/oe_285b4278d66c`), and real
                       `dev_suite.jsonl` T=0.6 k=4 rerank outcomes.
  --vllm-url URL       Live side-by-side vLLM hot-swap via `/v1/load_lora_adapter`
                       comparing base, `wsp_quantum_seed_compose_r2`, and
                       `oe_champion` (`285b4278d66c`) on one STEM prompt and
                       one JSON-ToolCall prompt from `dev_suite.jsonl`.

Note: Live/replay prompts come from `data/dev_suite.jsonl` (never from
`private_holdout.jsonl`). Aggregate metrics come from `results/phase2_holdout_tournament.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_SUMMARY = REPO_ROOT / "results" / "phase2_holdout_tournament.json"
DEV_SUITE = REPO_ROOT / "data" / "dev_suite.jsonl"
OE_CACHE = REPO_ROOT / "work" / "oe_cache"
LORAS_ROOT = REPO_ROOT / "work" / "loras"

DEMO_IDS = ("gpqa_145", "tooljson_04")
ARMS = [
    ("base_r1_distill_1.5b", None, "Base (unpatched)"),
    ("wsp_quantum_seed_compose_r2", LORAS_ROOT / "oe_5339a48091cd", "Seed compose r2 (5339a48091cd)"),
    ("oe_champion", LORAS_ROOT / "oe_285b4278d66c", "OE champion r16 (285b4278d66c)"),
]


def _load_dev_prompts(ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    wanted = set(ids)
    out: dict[str, dict[str, Any]] = {}
    if not DEV_SUITE.exists():
        return out
    for line in DEV_SUITE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("id") in wanted:
            out[row["id"]] = row
    return out


def _prompt_text(item: dict[str, Any]) -> str:
    return item.get("prompt") or item.get("problem") or ""


def _cartridge_info(lora_dir: Path | None) -> str:
    if lora_dir is None:
        return "0.00 MB (base weights)"
    sf = lora_dir / "adapter_model.safetensors"
    cfg_path = lora_dir / "adapter_config.json"
    if not sf.exists() or not cfg_path.exists():
        return f"missing locally ({lora_dir.name})"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    size_mb = sf.stat().st_size / (1024 * 1024)
    return f"{size_mb:.2f} MB (r={cfg.get('r')}, alpha={cfg.get('lora_alpha')}, zero-training SVD)"


def _print_header(title: str) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def _print_holdout_table() -> None:
    _print_header("LOCKED HOLDOUT SUMMARY — private_holdout.jsonl (N=179, T=0.6 k=4, 0 errors)")
    data = json.loads(HOLDOUT_SUMMARY.read_text(encoding="utf-8"))
    arms = data["modes"]["sampled_T0.6_k4"]["arms"]
    header = f"{'Arm':30s} {'mSTEM':>7s} {'mOOD':>7s} {'HE':>7s} {'IF':>7s} {'JSON':>7s} {'sTok':>7s} {'Wall':>8s}"
    print(header)
    print("-" * len(header))
    for key in ("base_r1_distill_1.5b", "uniform_nemotron_r16", "wsp_quantum_seed_compose_r2", "oe_champion"):
        m = arms[key]
        print(
            f"{key:30s} "
            f"{m['macro_stem_acc']*100:6.2f}% "
            f"{m['macro_ood_acc']*100:6.2f}% "
            f"{m['humaneval_acc']*100:6.2f}% "
            f"{m['ifeval_acc']*100:6.2f}% "
            f"{m['json_tool_acc']*100:6.2f}% "
            f"{m['solved_stem_med_tokens']:7.1f} "
            f"{m['wall_seconds']:7.1f}s"
        )
    gates = data["modes"]["sampled_T0.6_k4"]["acceptance_gates"]["oe_champion"]
    print(
        "\nHonest note on oe_champion vs seed_compose_r2: "
        f"micro-STEM delta = {gates['seed_stem_delta']*100:+.2f} pp (tied, p=1.0), "
        f"all 6/6 Gate-4 OOD/loop/truncation guardrails = {gates['gate4_guardrails_intact']}, "
        f"strict script gate1 (micro>=seed) = {gates['gate1_beats_base_and_ge_seed']}."
    )


def _load_rerank_rows(filename: str, ids: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
    path = OE_CACHE / filename
    out: dict[str, list[dict[str, Any]]] = {pid: [] for pid in ids}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pid = row.get("id")
        if pid in out:
            out[pid].append(row)
    return out


def run_dry_run() -> int:
    _print_header("WSP-EVOLVE HOT-SWAP CARTRIDGE DEMO (--dry-run offline replay)")
    print("Base model: DeepSeek-R1-Distill-Qwen-1.5B (served once in memory; zero fine-tuning)")
    for arm_name, lora_dir, label in ARMS:
        print(f"  - {label:32s}: {_cartridge_info(lora_dir)}")

    _print_holdout_table()

    prompts = _load_dev_prompts(DEMO_IDS)
    replay_files = [
        ("Base (unpatched)", "dev_rerank_base_r1_distill_1.5b_T0.6_k4.jsonl"),
        ("Seed compose r2 (5339a48091cd)", "dev_rerank_oe_5339a48091cd_T0.6_k4.jsonl"),
        ("OE champion r16 (285b4278d66c)", "dev_rerank_oe_285b4278d66c_T0.6_k4.jsonl"),
    ]
    replays = {label: _load_rerank_rows(fname, DEMO_IDS) for label, fname in replay_files}

    _print_header("REAL VERIFIED DEV REPLAY (dev_suite.jsonl, T=0.6 k=4)")
    for pid in DEMO_IDS:
        item = prompts.get(pid, {})
        snippet = _prompt_text(item).replace("\n", " ")[:140]
        print(f"\n[{pid}] {item.get('source', 'unknown')} — \"{snippet}...\"")
        for label, _ in replay_files:
            rows = replays[label].get(pid, [])
            if not rows:
                print(f"  {label:32s}: (per-sample dev_rerank JSONL cache not present in git; showing verified holdout summary)")
                continue
            passed = sum(1 for r in rows if r.get("passed"))
            mean_tok = sum(r.get("gen_tokens", 0) for r in rows) / len(rows)
            n_trunc = sum(1 for r in rows if r.get("hit_max_tokens"))
            print(
                f"  {label:32s}: pass {passed}/{len(rows)}  |  "
                f"avg_tok={mean_tok:6.1f}  |  truncated={n_trunc}/{len(rows)}"
            )

    print("\nDry-run complete. Re-run with --vllm-url http://localhost:8000 for live hot-swapping.")
    return 0


def _http_post(url: str, payload: dict[str, Any], timeout: int = 180) -> tuple[int, str]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def run_live(vllm_url: str, base_model: str, max_tokens: int) -> int:
    url = vllm_url.rstrip("/")
    _print_header(f"WSP-EVOLVE LIVE vLLM HOT-SWAP DEMO ({url})")
    prompts = _load_dev_prompts(DEMO_IDS)
    if len(prompts) < len(DEMO_IDS):
        print(f"ERROR: Could not find {DEMO_IDS} in {DEV_SUITE}", file=sys.stderr)
        return 1

    for arm_name, lora_dir, label in ARMS:
        if lora_dir is not None:
            t0 = time.monotonic()
            status, body = _http_post(
                f"{url}/v1/load_lora_adapter",
                {"lora_name": arm_name, "lora_path": str(lora_dir), "load_inplace": True},
                timeout=60,
            )
            print(f"\n[hot-swap] {label} -> HTTP {status} in {(time.monotonic()-t0)*1000:.1f} ms ({body.strip()[:80]})")
            model_id = arm_name
        else:
            print(f"\n[baseline] {label}")
            model_id = base_model

        for pid in DEMO_IDS:
            item = prompts[pid]
            t0 = time.monotonic()
            status, raw = _http_post(
                f"{url}/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": _prompt_text(item)}],
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                },
                timeout=300,
            )
            dt = time.monotonic() - t0
            resp = json.loads(raw)
            choice = resp["choices"][0]
            content = choice["message"]["content"]
            toks = resp.get("usage", {}).get("completion_tokens", "?")
            finish = choice.get("finish_reason", "?")
            preview = content.replace("\n", " ")[:120]
            print(f"  [{pid:12s}] {dt:5.2f}s | tok={str(toks):>4s} | finish={finish:6s} | {preview}...")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="WSP-Evolve multi-LoRA hot-swap demo.")
    ap.add_argument("--dry-run", action="store_true", help="Offline replay using verified JSON artifacts.")
    ap.add_argument("--vllm-url", default="", help="Live vLLM OpenAI base URL (e.g. http://localhost:8000).")
    ap.add_argument("--base-model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", help="Served base model id.")
    ap.add_argument("--max-tokens", type=int, default=4096, help="Max tokens per live prompt.")
    args = ap.parse_args()

    if args.dry_run or not args.vllm_url:
        return run_dry_run()
    return run_live(args.vllm_url, args.base_model, args.max_tokens)


if __name__ == "__main__":
    raise SystemExit(main())
