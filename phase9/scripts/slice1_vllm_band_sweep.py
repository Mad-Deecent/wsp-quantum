"""Slice 1 vLLM Band & Boundary Sweep Worker (sampling k=4, T=0.6, top_p=0.95).

Tracks:
  - qwen15_simplerl:
      Base: Qwen2.5-1.5B (bf16) -> Ref: Qwen-2.5-1.5B-SimpleRL-Zoo (fp32)
      Cached basis: /work/bases/qwen25_15b_to_simplerlzoo_r64
      Precision:
        - LoRA phase (`enable_lora=True`): vLLM `dtype="bfloat16"`, `lora_dtype="bf16"`
          (required by vLLM Triton `_lora_shrink`; unmerged LoRA factors keep small
          singular values via bf16 exponents in activation space).
        - Standalone phases (`enable_lora=False`: `base_fp32`, `drop_top_16`,
          `full_simplerl_ref`): vLLM `dtype="float32"`, `patch_dtype="fp32"`,
          `merge_dtype="fp32"` to eliminate bf16 ULP snapping (mean_rel_fro ~ 0.0005).
      Arms (12):
        base, band_0_4, band_4_16, band_16_32, band_32_64, top_16,
        randctrl_r16_s3407, randctrl_r16_s42, randctrl_r16_s1337,
        base_fp32, drop_top_16, full_simplerl_ref
      Framing control: Uses Ref tokenizer's chat template across ALL arms,
      pre-tokenizes with add_special_tokens=False (no double-BOS), and passes
      union of base & ref EOS token IDs ([151643, 151645]) to vLLM.

  - nanbeige3b_kd:
      Base: Nanbeige4-3B-Thinking-2510 (bf16) -> Ref: Nanbeige4-3B-Thinking-2511 (bf16)
      Cached basis: /work/bases/nanbeige_dense_2510_to_2511_r64
      Precision: bfloat16 across ALL arms (mean_rel_fro = 0.0904 >> bf16 ULP).
      Arms (9):
        base_2510, top_16, top_64,
        randctrl_r64_s3407, randctrl_r64_s42, randctrl_r64_s1337,
        drop_top_64, full_proj2d, full_2511
      Default generation budget: max_tokens=6144 (max_model_len=8192).

Subprocess isolation:
  Each vLLM engine phase (`loras`, `base_fp32`, `complement`, `full_proj2d`,
  `full_ref`) runs in its own Python subprocess so V1 EngineCore workers and
  CUDA allocations are 100% reclaimed before the next model loads.

Disk hygiene:
  Temporary `.safetensors` patches are removed immediately after `wsp_patch.py
  apply`, and temporary merged checkpoints in `/work/tmp/` are removed
  immediately after their arm completes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import scorers  # noqa: E402


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_items(data_path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    _atomic_write_text(path, payload)


def _load_complete_arm(arm_path: Path, expected_count: int) -> list[dict[str, Any]] | None:
    if not arm_path.exists():
        return None
    rows: list[dict[str, Any]] = []
    try:
        with open(arm_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "id" not in rec or "passed" not in rec or "gen_tokens" not in rec:
                    return None
                rows.append(rec)
    except Exception:
        return None
    if len(rows) != expected_count:
        return None
    return rows


def _lora_dir_ready(lora_dir: Path, expected_dtype: str | None = None) -> bool:
    if not ((lora_dir / "adapter_config.json").exists() and (lora_dir / "adapter_model.safetensors").exists()):
        return False
    if expected_dtype is not None:
        meta = _read_json(lora_dir / "wsp_metadata.json")
        if meta.get("lora_dtype") != expected_dtype:
            return False
    return True


def _track_config(track: str, work: Path) -> dict[str, Any]:
    if track == "qwen15_simplerl":
        loras_root = work / "loras" / "slice1_qwen15_simplerl"
        return {
            "track": track,
            "base_dir": work / "models" / "Qwen2.5-1.5B",
            "ref_dir": work / "models" / "Qwen-2.5-1.5B-SimpleRL-Zoo",
            "basis_dir": work / "bases" / "qwen25_15b_to_simplerlzoo_r64",
            "loras_root": loras_root,
            "out_dir": work / "results" / "slice1_qwen15_simplerl",
            "summary_path": work / "results" / "slice1_qwen15_simplerl_summary.json",
            "tmp_patch": work / "tmp" / "qwen15_drop_top16_comp.safetensors",
            "tmp_merged": work / "tmp" / "qwen15_drop_top16_merged",
            "tmp_proj2d_patch": None,
            "tmp_proj2d_merged": None,
            "lora_vllm_dtype": "bfloat16",
            "standalone_vllm_dtype": "float32",
            "lora_dtype": "bf16",
            "patch_dtype": "fp32",
            "merge_dtype": "fp32",
            "default_max_tokens": 4096,
            "default_max_model_len": 6144,
            "extra_eos_ids": [151643, 151645],
            "base_arm": "base",
            "base_fp32_arm": "base_fp32",
            "full_ref_arm": "full_simplerl_ref",
            "complement_arm": "drop_top_16",
            "complement_rank": 16,
            "primary_top_arm": "top_16",
            "full_proj2d_arm": None,
            "recipes": {
                "band_0_4": {"global_alpha": 1.0, "max_rank": 64, "band_weights": {"0:4": 1.0}},
                "band_4_16": {"global_alpha": 1.0, "max_rank": 64, "band_weights": {"4:16": 1.0}},
                "band_16_32": {"global_alpha": 1.0, "max_rank": 64, "band_weights": {"16:32": 1.0}},
                "band_32_64": {"global_alpha": 1.0, "max_rank": 64, "band_weights": {"32:64": 1.0}},
                "top_16": {"global_alpha": 1.0, "max_rank": 64, "band_weights": {"0:16": 1.0}},
            },
            "randctrl_rank": 16,
            "randctrl_seeds": [3407, 42, 1337],
            "randctrl_prefix": "top16_rcbase",
            "lora_arms": [
                ("base", None),
                ("band_0_4", loras_root / "band_0_4"),
                ("band_4_16", loras_root / "band_4_16"),
                ("band_16_32", loras_root / "band_16_32"),
                ("band_32_64", loras_root / "band_32_64"),
                ("top_16", loras_root / "top_16"),
                ("randctrl_r16_s3407", loras_root / "top16_rcbase_randctrl_s3407"),
                ("randctrl_r16_s42", loras_root / "top16_rcbase_randctrl_s42"),
                ("randctrl_r16_s1337", loras_root / "top16_rcbase_randctrl_s1337"),
            ],
            "all_arms": [
                "base",
                "band_0_4",
                "band_4_16",
                "band_16_32",
                "band_32_64",
                "top_16",
                "randctrl_r16_s3407",
                "randctrl_r16_s42",
                "randctrl_r16_s1337",
                "base_fp32",
                "drop_top_16",
                "full_simplerl_ref",
            ],
            "randctrl_arm_names": [
                "randctrl_r16_s3407",
                "randctrl_r16_s42",
                "randctrl_r16_s1337",
            ],
            "framing_note": (
                "All arms formatted with Ref (Qwen-2.5-1.5B-SimpleRL-Zoo) tokenizer chat template, "
                "pre-tokenized with add_special_tokens=False (no double-BOS), combined EOS stop_token_ids "
                "(base <|endoftext|>=151643 + ref <|im_end|>=151645). Unmerged LoRA arms run in vLLM "
                "bfloat16 (required by Triton _lora_shrink; lossless exponent scaling in activation space); "
                "standalone arms (base_fp32, drop_top_16, full_simplerl_ref) run in native vLLM float32 "
                "to eliminate bf16 ULP snapping."
            ),
        }
    if track == "nanbeige3b_kd":
        loras_root = work / "loras" / "slice1_nanbeige3b_kd"
        return {
            "track": track,
            "base_dir": work / "models" / "Nanbeige4-3B-Thinking-2510",
            "ref_dir": work / "models" / "Nanbeige4-3B-Thinking-2511",
            "basis_dir": work / "bases" / "nanbeige_dense_2510_to_2511_r64",
            "loras_root": loras_root,
            "out_dir": work / "results" / "slice1_nanbeige3b_kd",
            "summary_path": work / "results" / "slice1_nanbeige3b_kd_summary.json",
            "tmp_patch": work / "tmp" / "nanbeige_drop_top64_comp.safetensors",
            "tmp_merged": work / "tmp" / "nanbeige_drop_top64_merged",
            "tmp_proj2d_patch": work / "tmp" / "nanbeige_full_proj2d.safetensors",
            "tmp_proj2d_merged": work / "tmp" / "nanbeige_full_proj2d_merged",
            "lora_vllm_dtype": "bfloat16",
            "standalone_vllm_dtype": "bfloat16",
            "lora_dtype": "bf16",
            "patch_dtype": "bf16",
            "merge_dtype": None,
            "default_max_tokens": 6144,
            "default_max_model_len": 8192,
            "extra_eos_ids": [],
            "base_arm": "base_2510",
            "base_fp32_arm": None,
            "full_ref_arm": "full_2511",
            "complement_arm": "drop_top_64",
            "complement_rank": 64,
            "primary_top_arm": "top_64",
            "full_proj2d_arm": "full_proj2d",
            "recipes": {
                "top_16": {"global_alpha": 1.0, "max_rank": 64, "band_weights": {"0:16": 1.0}},
                "top_64": {"global_alpha": 1.0, "max_rank": 64, "band_weights": {"0:64": 1.0}},
            },
            "randctrl_rank": 64,
            "randctrl_seeds": [3407, 42, 1337],
            "randctrl_prefix": "top64_rcbase",
            "lora_arms": [
                ("base_2510", None),
                ("top_16", loras_root / "top_16"),
                ("top_64", loras_root / "top_64"),
                ("randctrl_r64_s3407", loras_root / "top64_rcbase_randctrl_s3407"),
                ("randctrl_r64_s42", loras_root / "top64_rcbase_randctrl_s42"),
                ("randctrl_r64_s1337", loras_root / "top64_rcbase_randctrl_s1337"),
            ],
            "all_arms": [
                "base_2510",
                "top_16",
                "top_64",
                "randctrl_r64_s3407",
                "randctrl_r64_s42",
                "randctrl_r64_s1337",
                "drop_top_64",
                "full_proj2d",
                "full_2511",
            ],
            "randctrl_arm_names": [
                "randctrl_r64_s3407",
                "randctrl_r64_s42",
                "randctrl_r64_s1337",
            ],
            "framing_note": (
                "Byte-identical tokenizer & chat_template between 2510 and 2511; "
                "all arms formatted with Ref (2511) tokenizer, pre-tokenized with add_special_tokens=False "
                "(preventing duplicate BOS), union of base & ref EOS token IDs, and full_proj2d arm "
                "separating rank-64 truncation from the ~10% embed_tokens/lm_head shift."
            ),
        }
    raise ValueError(f"Unknown track: {track!r}")


def _collect_eos_ids(base_dir: Path, ref_dir: Path, tokenizer: Any, extra_eos_ids: list[int]) -> list[int]:
    ids: set[int] = set(int(x) for x in extra_eos_ids)
    for d in (base_dir, ref_dir):
        for fname in ("config.json", "generation_config.json"):
            data = _read_json(d / fname)
            val = data.get("eos_token_id")
            if isinstance(val, int):
                ids.add(val)
            elif isinstance(val, list):
                for v in val:
                    if isinstance(v, int):
                        ids.add(v)
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(tok_eos, int):
        ids.add(tok_eos)
    elif isinstance(tok_eos, list):
        for v in tok_eos:
            if isinstance(v, int):
                ids.add(v)
    return sorted(ids)


def _find_wsp_patch(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend([SCRIPT_DIR / "wsp_patch.py", Path("/code/wsp_patch.py")])
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Cannot locate wsp_patch.py in {candidates}")


def _run_cmd(cmd: list[str], label: str) -> None:
    print(f"[{label}] exec: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[{label}] done in {time.time() - t0:.1f}s", flush=True)


def _prepare_loras(cfg: dict[str, Any], wsp_patch: Path) -> None:
    loras_root: Path = cfg["loras_root"]
    loras_root.mkdir(parents=True, exist_ok=True)
    basis_dir: Path = cfg["basis_dir"]
    if not (basis_dir / "svd_basis.safetensors").exists():
        raise FileNotFoundError(f"Missing cached SVD basis: {basis_dir}/svd_basis.safetensors")

    recipes_dir = loras_root / "_recipes"
    recipes_dir.mkdir(parents=True, exist_ok=True)

    for name, recipe in cfg["recipes"].items():
        out_dir = loras_root / name
        if _lora_dir_ready(out_dir, expected_dtype=cfg["lora_dtype"]):
            print(f"[prep] LoRA {name} already ready (dtype={cfg['lora_dtype']}) at {out_dir}", flush=True)
            continue
        if out_dir.exists():
            print(f"[prep] removing stale LoRA {name} (dtype mismatch != {cfg['lora_dtype']})", flush=True)
            shutil.rmtree(out_dir, ignore_errors=True)
        rpath = recipes_dir / f"{name}.json"
        rpath.write_text(json.dumps(recipe, indent=2) + "\n")
        _run_cmd(
            [
                sys.executable,
                "-u",
                str(wsp_patch),
                "compile-recipe",
                str(basis_dir),
                str(rpath),
                "--lora-dtype",
                cfg["lora_dtype"],
                "--device",
                "cuda",
                "-o",
                str(out_dir),
            ],
            label=f"compile:{name}",
        )

    seeds: list[int] = cfg["randctrl_seeds"]
    prefix: str = cfg["randctrl_prefix"]
    missing_seeds = [
        s for s in seeds if not _lora_dir_ready(loras_root / f"{prefix}_randctrl_s{s}", expected_dtype=cfg["lora_dtype"])
    ]
    if not missing_seeds:
        print(f"[prep] All randctrl LoRAs already ready (dtype={cfg['lora_dtype']}) for seeds={seeds}", flush=True)
        return
    for s in missing_seeds:
        stale_dir = loras_root / f"{prefix}_randctrl_s{s}"
        if stale_dir.exists():
            print(f"[prep] removing stale randctrl LoRA {stale_dir} (dtype mismatch != {cfg['lora_dtype']})", flush=True)
            shutil.rmtree(stale_dir, ignore_errors=True)

    tmp_patch = cfg["loras_root"].parent.parent / "tmp" / f"{cfg['track']}_rcbase_extract.safetensors"
    tmp_patch.parent.mkdir(parents=True, exist_ok=True)
    base_lora_export = loras_root / prefix
    seed_csv = ",".join(str(s) for s in seeds)
    try:
        _run_cmd(
            [
                sys.executable,
                "-u",
                str(wsp_patch),
                "extract",
                str(cfg["base_dir"]),
                str(cfg["ref_dir"]),
                "--rank",
                str(cfg["randctrl_rank"]),
                "--with-randctrl",
                seed_csv,
                "--export-lora",
                str(base_lora_export),
                "--lora-dtype",
                cfg["lora_dtype"],
                "--patch-dtype",
                cfg["patch_dtype"],
                "--allow-config-mismatch",
                "--device",
                "cuda",
                "-o",
                str(tmp_patch),
            ],
            label=f"randctrl:r{cfg['randctrl_rank']}",
        )
    finally:
        # Remove temporary patch safetensors & unused non-randctrl export dir to save NFS space
        for p in [tmp_patch] + [
            tmp_patch.with_name(f"{tmp_patch.stem}_randctrl_s{s}{tmp_patch.suffix}") for s in seeds
        ]:
            if p.exists():
                p.unlink()
        if base_lora_export.exists():
            shutil.rmtree(base_lora_export, ignore_errors=True)


def _apply_patch_to_merged(cfg: dict[str, Any], wsp_patch: Path, patch_path: Path, merged_dir: Path, label: str) -> None:
    cmd = [
        sys.executable,
        "-u",
        str(wsp_patch),
        "apply",
        str(cfg["base_dir"]),
        str(patch_path),
        "--device",
        "cuda",
    ]
    if cfg.get("merge_dtype"):
        cmd.extend(["--out-dtype", str(cfg["merge_dtype"])])
    cmd.extend(["-o", str(merged_dir)])
    _run_cmd(cmd, label=label)


def _prepare_complement(cfg: dict[str, Any], wsp_patch: Path) -> Path:
    tmp_patch: Path = cfg["tmp_patch"]
    tmp_merged: Path = cfg["tmp_merged"]
    tmp_patch.parent.mkdir(parents=True, exist_ok=True)
    if tmp_merged.exists():
        shutil.rmtree(tmp_merged, ignore_errors=True)
    if tmp_patch.exists():
        tmp_patch.unlink()

    try:
        _run_cmd(
            [
                sys.executable,
                "-u",
                str(wsp_patch),
                "extract",
                str(cfg["base_dir"]),
                str(cfg["ref_dir"]),
                "--rank",
                str(cfg["complement_rank"]),
                "--complement",
                "--patch-dtype",
                cfg["patch_dtype"],
                "--allow-config-mismatch",
                "--device",
                "cuda",
                "-o",
                str(tmp_patch),
            ],
            label=f"extract_comp:r{cfg['complement_rank']}",
        )
        _apply_patch_to_merged(
            cfg, wsp_patch, tmp_patch, tmp_merged,
            label=f"apply_comp:r{cfg['complement_rank']}",
        )
    finally:
        if tmp_patch.exists():
            print(f"[cleanup] removing temp complement patch {tmp_patch}", flush=True)
            tmp_patch.unlink()
    return tmp_merged


def _prepare_full_proj2d(cfg: dict[str, Any], wsp_patch: Path) -> Path:
    tmp_patch: Path = cfg["tmp_proj2d_patch"]
    tmp_merged: Path = cfg["tmp_proj2d_merged"]
    tmp_patch.parent.mkdir(parents=True, exist_ok=True)
    if tmp_merged.exists():
        shutil.rmtree(tmp_merged, ignore_errors=True)
    if tmp_patch.exists():
        tmp_patch.unlink()

    try:
        _run_cmd(
            [
                sys.executable,
                "-u",
                str(wsp_patch),
                "extract",
                str(cfg["base_dir"]),
                str(cfg["ref_dir"]),
                "--energy-tau",
                "1.0",
                "--patch-dtype",
                cfg["patch_dtype"],
                "--allow-config-mismatch",
                "--device",
                "cuda",
                "-o",
                str(tmp_patch),
            ],
            label="extract_full_proj2d",
        )
        _apply_patch_to_merged(
            cfg, wsp_patch, tmp_patch, tmp_merged,
            label="apply_full_proj2d",
        )
    finally:
        if tmp_patch.exists():
            print(f"[cleanup] removing temp proj2d patch {tmp_patch}", flush=True)
            tmp_patch.unlink()
    return tmp_merged


def _build_prompts(tokenizer: Any, items: list[dict[str, Any]]) -> tuple[list[list[int]], list[int]]:
    """Pre-tokenize prompts with add_special_tokens=False to avoid vLLM double-BOS."""
    prompt_ids: list[list[int]] = []
    prompt_lens: list[int] = []
    for it in items:
        content = scorers.format_user_content(it)
        p = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = tokenizer.encode(p, add_special_tokens=False)
        prompt_ids.append(ids)
        prompt_lens.append(len(ids))
    return prompt_ids, prompt_lens


def _resolve_max_model_len(
    model_dir: Path,
    max_tokens: int,
    max_prompt_len: int,
    default_max_model_len: int,
) -> int:
    cfg = _read_json(model_dir / "config.json")
    model_max = int(cfg.get("max_position_embeddings", 32768))
    needed = max(default_max_model_len, max_prompt_len + max_tokens + 256)
    return min(model_max, needed)


def _eval_and_save_arm(
    llm: Any,
    sampling_params: Any,
    prompt_ids: list[list[int]],
    prompt_lens: list[int],
    items: list[dict[str, Any]],
    cfg: dict[str, Any],
    arm_name: str,
    eos_ids: list[int],
    max_tokens: int,
    vllm_dtype: str,
    args: argparse.Namespace,
    model_desc: str,
    lora_request: Any = None,
) -> None:
    track = cfg["track"]
    out_dir = cfg["out_dir"]
    expected = len(items) * args.n
    arm_path = out_dir / f"{arm_name}.jsonl"
    if _load_complete_arm(arm_path, expected) is not None:
        print(f"[{track}/{arm_name}] already complete ({expected} rows); skipping", flush=True)
        return

    prompt_inputs = [{"prompt_token_ids": ids} for ids in prompt_ids]
    print(f"[{track}/{arm_name}] generating {len(items)}x{args.n}={expected} samples (dtype={vllm_dtype}, max_tokens={max_tokens})...", flush=True)
    t0 = time.time()
    if lora_request is not None:
        outputs = llm.generate(prompt_inputs, sampling_params, lora_request=lora_request, use_tqdm=False)
    else:
        outputs = llm.generate(prompt_inputs, sampling_params, use_tqdm=False)
    wall = time.time() - t0

    rows: list[dict[str, Any]] = []
    total_gen_tokens = 0
    for item, plen, req_out in zip(items, prompt_lens, outputs):
        for s_idx, comp in enumerate(req_out.outputs):
            text = comp.text
            tids = list(comp.token_ids)
            n_tok = len(tids)
            total_gen_tokens += n_tok
            finish_reason = comp.finish_reason
            stop_reason = comp.stop_reason
            hit_eos = bool(finish_reason == "stop")
            hit_max = bool(finish_reason == "length" or n_tok >= max_tokens)
            sc = scorers.score_any_item(item, text)
            rows.append({
                "id": item["id"],
                "source": item.get("source", item["kind"]),
                "kind": item["kind"],
                "sample_idx": s_idx,
                "track": track,
                "arm": arm_name,
                "passed": sc["passed"],
                "verdict": sc["verdict"],
                "detail": sc["detail"],
                "closed_think": sc["closed_think"],
                "is_looping": sc["is_looping"],
                "prompt_len": plen,
                "gen_tokens": n_tok,
                "hit_eos": hit_eos,
                "hit_max_tokens": hit_max,
                "finish_reason": finish_reason,
                "stop_reason": stop_reason,
                "text": text,
            })

    _atomic_write_jsonl(arm_path, rows)
    tps = total_gen_tokens / wall if wall > 0 else 0.0
    meta = {
        "track": track,
        "arm": arm_name,
        "model": model_desc,
        "vllm_dtype": vllm_dtype,
        "lora_dtype": cfg["lora_dtype"],
        "patch_dtype": cfg["patch_dtype"],
        "merge_dtype": cfg["merge_dtype"],
        "n_problems": len(items),
        "n": args.n,
        "n_samples": len(rows),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "max_tokens": max_tokens,
        "eos_ids": eos_ids,
        "wall_seconds": round(wall, 3),
        "total_gen_tokens": total_gen_tokens,
        "tokens_per_sec": round(tps, 2),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(out_dir / f"{arm_name}.meta.json", json.dumps(meta, indent=2) + "\n")
    n_pass = sum(1 for r in rows if r["passed"])
    n_eos = sum(1 for r in rows if r["hit_eos"])
    n_max = sum(1 for r in rows if r["hit_max_tokens"])
    print(
        f"[{track}/{arm_name}] saved {len(rows)} rows | avg@{args.n}={n_pass/len(rows):.4f} "
        f"| eos={n_eos/len(rows):.3f} | max_tok={n_max/len(rows):.3f} "
        f"| {wall:.1f}s ({tps:.1f} tok/s)",
        flush=True,
    )


def _run_phase_loras(cfg: dict[str, Any], items: list[dict[str, Any]], args: argparse.Namespace) -> None:
    expected = len(items) * args.n
    pending = [
        (name, ldir)
        for name, ldir in cfg["lora_arms"]
        if _load_complete_arm(cfg["out_dir"] / f"{name}.jsonl", expected) is None
    ]
    if not pending:
        print(f"[{cfg['track']}/phase=loras] all LoRA arms complete; skipping vLLM load", flush=True)
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    max_tokens = _effective_max_tokens(cfg, args)
    tok = AutoTokenizer.from_pretrained(str(cfg["ref_dir"]), trust_remote_code=True)
    eos_ids = _collect_eos_ids(cfg["base_dir"], cfg["ref_dir"], tok, cfg["extra_eos_ids"])
    prompt_ids, prompt_lens = _build_prompts(tok, items)
    max_model_len = _resolve_max_model_len(
        cfg["base_dir"], max_tokens, max(prompt_lens), cfg["default_max_model_len"]
    )

    lora_vllm_dtype = cfg["lora_vllm_dtype"]
    print(
        f"[{cfg['track']}/phase=loras] pending={len(pending)}/{len(cfg['lora_arms'])} "
        f"dtype={lora_vllm_dtype} lora_dtype={cfg['lora_dtype']} eos_ids={eos_ids} "
        f"max_prompt={max(prompt_lens)} max_tokens={max_tokens} max_model_len={max_model_len}",
        flush=True,
    )
    sp = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=max_tokens,
        seed=args.seed,
        stop_token_ids=eos_ids,
    )
    llm = LLM(
        model=str(cfg["base_dir"]),
        tokenizer=str(cfg["ref_dir"]),
        dtype=lora_vllm_dtype,
        enable_lora=True,
        max_lora_rank=64,
        max_model_len=max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        trust_remote_code=True,
    )
    for idx, (arm_name, lora_dir) in enumerate(pending, start=1):
        if lora_dir is None:
            _eval_and_save_arm(
                llm, sp, prompt_ids, prompt_lens, items, cfg, arm_name,
                eos_ids, max_tokens, lora_vllm_dtype, args, str(cfg["base_dir"]), lora_request=None,
            )
        else:
            lreq = LoRARequest(arm_name, idx, str(lora_dir))
            _eval_and_save_arm(
                llm, sp, prompt_ids, prompt_lens, items, cfg, arm_name,
                eos_ids, max_tokens, lora_vllm_dtype, args, f"{cfg['base_dir']}+{lora_dir}", lora_request=lreq,
            )


def _run_phase_standalone(
    cfg: dict[str, Any],
    items: list[dict[str, Any]],
    args: argparse.Namespace,
    arm_name: str,
    model_dir: Path,
    cleanup_dir: bool = False,
) -> None:
    expected = len(items) * args.n
    if _load_complete_arm(cfg["out_dir"] / f"{arm_name}.jsonl", expected) is not None:
        print(f"[{cfg['track']}/{arm_name}] already complete; skipping", flush=True)
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    max_tokens = _effective_max_tokens(cfg, args)
    tok = AutoTokenizer.from_pretrained(str(cfg["ref_dir"]), trust_remote_code=True)
    eos_ids = _collect_eos_ids(cfg["base_dir"], cfg["ref_dir"], tok, cfg["extra_eos_ids"])
    prompt_ids, prompt_lens = _build_prompts(tok, items)
    max_model_len = _resolve_max_model_len(
        model_dir, max_tokens, max(prompt_lens), cfg["default_max_model_len"]
    )

    standalone_vllm_dtype = cfg["standalone_vllm_dtype"]
    print(
        f"[{cfg['track']}/{arm_name}] loading standalone model={model_dir} "
        f"dtype={standalone_vllm_dtype} eos_ids={eos_ids} max_tokens={max_tokens} "
        f"max_model_len={max_model_len}",
        flush=True,
    )
    sp = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=max_tokens,
        seed=args.seed,
        stop_token_ids=eos_ids,
    )
    try:
        llm = LLM(
            model=str(model_dir),
            tokenizer=str(cfg["ref_dir"]),
            dtype=standalone_vllm_dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=args.gpu_mem_util,
            trust_remote_code=True,
        )
        _eval_and_save_arm(
            llm, sp, prompt_ids, prompt_lens, items, cfg, arm_name,
            eos_ids, max_tokens, standalone_vllm_dtype, args, str(model_dir), lora_request=None,
        )
    finally:
        if cleanup_dir and model_dir.exists():
            print(f"[cleanup] removing temp merged checkpoint {model_dir}", flush=True)
            shutil.rmtree(model_dir, ignore_errors=True)


def _compute_metrics(rows: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> dict[str, Any]:
    if not rows:
        return {}
    by_pid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_pid[str(r["id"])].append(r)
    n_probs = len(by_pid)
    n_samp = len(rows)
    correct_samp = sum(1 for r in rows if r["passed"])
    correct_probs = sum(1 for rs in by_pid.values() if any(r["passed"] for r in rs))
    hit_eos = sum(1 for r in rows if r.get("hit_eos"))
    hit_max = sum(1 for r in rows if r.get("hit_max_tokens"))
    closed = sum(1 for r in rows if r.get("closed_think"))
    looping = sum(1 for r in rows if r.get("is_looping"))
    toks = sorted(float(r.get("gen_tokens", 0)) for r in rows)
    out = {
        "n_problems": n_probs,
        "n_samples": n_samp,
        "k": round(n_samp / n_probs, 2) if n_probs else 0.0,
        "correct_samples": correct_samp,
        "correct_problems": correct_probs,
        "avg_at_k": round(correct_samp / n_samp, 6) if n_samp else 0.0,
        "pass_at_k": round(correct_probs / n_probs, 6) if n_probs else 0.0,
        "hit_eos_rate": round(hit_eos / n_samp, 4) if n_samp else 0.0,
        "hit_max_tokens_rate": round(hit_max / n_samp, 4) if n_samp else 0.0,
        "closed_think_rate": round(closed / n_samp, 4) if n_samp else 0.0,
        "looping_rate": round(looping / n_samp, 4) if n_samp else 0.0,
        "median_tokens": round(scorers._percentile(toks, 0.5), 1),
        "p90_tokens": round(scorers._percentile(toks, 0.9), 1),
    }
    if meta:
        out["wall_seconds"] = meta.get("wall_seconds")
        out["tokens_per_sec"] = meta.get("tokens_per_sec")
        out["total_gen_tokens"] = meta.get("total_gen_tokens")
    return out


def _per_problem_means_multi(recs_list: list[list[dict[str, Any]]]) -> tuple[dict[str, float], dict[str, float]]:
    """Average per-problem pass rates (avg@k and pass@k) across multiple control seeds."""
    avg_acc: dict[str, list[float]] = defaultdict(list)
    pass_acc: dict[str, list[float]] = defaultdict(list)
    for recs in recs_list:
        by_pid: dict[str, list[int]] = defaultdict(list)
        for r in recs:
            by_pid[str(r["id"])].append(1 if r["passed"] else 0)
        for pid, vals in by_pid.items():
            avg_acc[pid].append(sum(vals) / len(vals))
            pass_acc[pid].append(1.0 if any(vals) else 0.0)
    return (
        {pid: sum(v) / len(v) for pid, v in avg_acc.items()},
        {pid: sum(v) / len(v) for pid, v in pass_acc.items()},
    )


def _summarize_track(cfg: dict[str, Any], items: list[dict[str, Any]], data_path: Path, args: argparse.Namespace) -> None:
    expected = len(items) * args.n
    arm_rows: dict[str, list[dict[str, Any]]] = {}
    arm_meta: dict[str, dict[str, Any]] = {}
    sources = sorted({it.get("source", it["kind"]) for it in items})

    for arm in cfg["all_arms"]:
        rows = _load_complete_arm(cfg["out_dir"] / f"{arm}.jsonl", expected)
        if rows is None:
            raise RuntimeError(f"Incomplete or missing results for {cfg['track']}/{arm} (expected {expected} rows)")
        arm_rows[arm] = rows
        arm_meta[arm] = _read_json(cfg["out_dir"] / f"{arm}.meta.json")

    arms_summary: dict[str, Any] = {}
    for arm in cfg["all_arms"]:
        rows = arm_rows[arm]
        by_source: dict[str, Any] = {}
        for src in sources:
            srows = [r for r in rows if r.get("source") == src]
            by_source[src] = _compute_metrics(srows)
        arms_summary[arm] = {
            "overall": _compute_metrics(rows, arm_meta[arm]),
            "by_source": by_source,
        }

    def _pair_all_and_sources(ref_arm: str, tgt_arm: str, seed_offset: int = 0) -> dict[str, Any]:
        out = {
            "overall": scorers.paired_problem_permutation_test(
                arm_rows[ref_arm], arm_rows[tgt_arm], n_perm=20000, n_boot=5000, seed=args.seed + seed_offset
            ),
            "by_source": {},
        }
        for s_i, src in enumerate(sources):
            ra = [r for r in arm_rows[ref_arm] if r.get("source") == src]
            rb = [r for r in arm_rows[tgt_arm] if r.get("source") == src]
            out["by_source"][src] = scorers.paired_problem_permutation_test(
                ra, rb, n_perm=20000, n_boot=5000, seed=args.seed + seed_offset + 100 * (s_i + 1)
            )
        return out

    base_arm = cfg["base_arm"]
    base_fp32_arm = cfg.get("base_fp32_arm")
    full_ref_arm = cfg["full_ref_arm"]
    comp_arm = cfg["complement_arm"]
    primary_top_arm = cfg["primary_top_arm"]
    full_proj2d_arm = cfg.get("full_proj2d_arm")
    rc_names = cfg["randctrl_arm_names"]
    max_tokens = _effective_max_tokens(cfg, args)

    vs_base: dict[str, Any] = {}
    vs_full_ref: dict[str, Any] = {}
    vs_primary_top: dict[str, Any] = {}
    for i, arm in enumerate(cfg["all_arms"]):
        if arm != base_arm:
            vs_base[arm] = _pair_all_and_sources(base_arm, arm, seed_offset=10 + i)
        if arm != full_ref_arm:
            vs_full_ref[arm] = _pair_all_and_sources(full_ref_arm, arm, seed_offset=200 + i)
        if arm != primary_top_arm:
            vs_primary_top[arm] = _pair_all_and_sources(primary_top_arm, arm, seed_offset=400 + i)

    # Compare every arm against the randctrl mean (3-seed mean for Track A, 1-seed for Track B)
    vs_randctrl_mean: dict[str, Any] = {}
    rc_recs_all = [arm_rows[n] for n in rc_names]
    rc_avg_all, rc_pass_all = _per_problem_means_multi(rc_recs_all)
    for i, arm in enumerate(cfg["all_arms"]):
        tgt_avg, tgt_pass = _per_problem_means_multi([arm_rows[arm]])
        by_src: dict[str, Any] = {}
        for s_i, src in enumerate(sources):
            rc_src_recs = [[r for r in recs if r.get("source") == src] for recs in rc_recs_all]
            rc_sa, rc_sp = _per_problem_means_multi(rc_src_recs)
            t_sa, t_sp = _per_problem_means_multi([[r for r in arm_rows[arm] if r.get("source") == src]])
            by_src[src] = scorers.paired_per_problem_means_test(
                rc_sa, t_sa, pass_a_by_id=rc_sp, pass_b_by_id=t_sp,
                n_perm=20000, n_boot=5000, seed=args.seed + 600 + i + 100 * (s_i + 1),
            )
        vs_randctrl_mean[arm] = {
            "overall": scorers.paired_per_problem_means_test(
                rc_avg_all, tgt_avg, pass_a_by_id=rc_pass_all, pass_b_by_id=tgt_pass,
                n_perm=20000, n_boot=5000, seed=args.seed + 600 + i,
            ),
            "by_source": by_src,
        }

    # Explicit randctrl summary block
    randctrl_summary: dict[str, Any] = {
        "arms": rc_names,
        "overall_avg_at_k": round(
            sum(arms_summary[n]["overall"]["avg_at_k"] for n in rc_names) / len(rc_names), 6
        ),
        "overall_pass_at_k": round(
            sum(arms_summary[n]["overall"]["pass_at_k"] for n in rc_names) / len(rc_names), 6
        ),
        "by_source": {
            src: {
                "avg_at_k": round(
                    sum(arms_summary[n]["by_source"][src]["avg_at_k"] for n in rc_names) / len(rc_names), 6
                ),
                "pass_at_k": round(
                    sum(arms_summary[n]["by_source"][src]["pass_at_k"] for n in rc_names) / len(rc_names), 6
                ),
            }
            for src in sources
        },
    }

    key_contrasts: dict[str, Any] = {
        f"{comp_arm}_vs_{base_arm}": vs_base.get(comp_arm),
        f"{comp_arm}_vs_{full_ref_arm}": vs_full_ref.get(comp_arm),
        f"{primary_top_arm}_vs_{comp_arm}": _pair_all_and_sources(comp_arm, primary_top_arm, seed_offset=900),
        f"{primary_top_arm}_vs_randctrl_mean": vs_randctrl_mean.get(primary_top_arm),
    }
    if base_fp32_arm:
        key_contrasts[f"{base_arm}_vs_{base_fp32_arm}"] = _pair_all_and_sources(
            base_fp32_arm, base_arm, seed_offset=1200
        )
        key_contrasts[f"{comp_arm}_vs_{base_fp32_arm}"] = _pair_all_and_sources(
            base_fp32_arm, comp_arm, seed_offset=1300
        )
        key_contrasts[f"{full_ref_arm}_vs_{base_fp32_arm}"] = _pair_all_and_sources(
            base_fp32_arm, full_ref_arm, seed_offset=1400
        )
    if full_proj2d_arm:
        key_contrasts[f"{full_proj2d_arm}_vs_{base_arm}"] = vs_base.get(full_proj2d_arm)
        key_contrasts[f"{full_proj2d_arm}_vs_{full_ref_arm}"] = vs_full_ref.get(full_proj2d_arm)
        key_contrasts[f"{primary_top_arm}_vs_{full_proj2d_arm}"] = _pair_all_and_sources(
            full_proj2d_arm, primary_top_arm, seed_offset=1000
        )
        key_contrasts[f"{comp_arm}_vs_{full_proj2d_arm}"] = _pair_all_and_sources(
            full_proj2d_arm, comp_arm, seed_offset=1100
        )

    summary = {
        "track": cfg["track"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_path": str(data_path),
        "data_md5": _md5_file(data_path),
        "n_problems": len(items),
        "sources": sources,
        "precision": {
            "lora_vllm_dtype": cfg["lora_vllm_dtype"],
            "standalone_vllm_dtype": cfg["standalone_vllm_dtype"],
            "lora_dtype": cfg["lora_dtype"],
            "patch_dtype": cfg["patch_dtype"],
            "merge_dtype": cfg["merge_dtype"],
        },
        "sampling": {
            "n": args.n,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "max_tokens": max_tokens,
            "default_max_model_len": cfg["default_max_model_len"],
        },
        "framing_note": cfg["framing_note"],
        "eos_ids": arm_meta[base_arm].get("eos_ids", []),
        "primary_top_arm": primary_top_arm,
        "randctrl_mean": randctrl_summary,
        "arms": arms_summary,
        "comparisons": {
            f"vs_{base_arm}": vs_base,
            f"vs_{full_ref_arm}": vs_full_ref,
            f"vs_{primary_top_arm}": vs_primary_top,
            "vs_randctrl_mean": vs_randctrl_mean,
            "key_contrasts": key_contrasts,
        },
    }
    _atomic_write_text(cfg["summary_path"], json.dumps(summary, indent=2) + "\n")
    print(f"[{cfg['track']}] WROTE summary -> {cfg['summary_path']}", flush=True)


def _effective_max_tokens(cfg: dict[str, Any], args: argparse.Namespace) -> int:
    if args.max_tokens is not None:
        return int(args.max_tokens)
    return int(cfg["default_max_tokens"])


def _run_track_all(track: str, args: argparse.Namespace) -> None:
    cfg = _track_config(track, Path(args.work))
    items = _load_items(Path(args.data))
    expected = len(items) * args.n
    base_cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--track", track,
        "--data", str(args.data),
        "--work", str(args.work),
        "--n", str(args.n),
        "--temperature", str(args.temperature),
        "--top-p", str(args.top_p),
        "--seed", str(args.seed),
        "--gpu-mem-util", str(args.gpu_mem_util),
    ]
    if args.max_tokens is not None:
        base_cmd.extend(["--max-tokens", str(args.max_tokens)])
    if args.wsp_patch:
        base_cmd.extend(["--wsp-patch", str(args.wsp_patch)])

    # 1. Prep + LoRA arms (one clean subprocess)
    need_loras = any(
        _load_complete_arm(cfg["out_dir"] / f"{name}.jsonl", expected) is None
        for name, _ in cfg["lora_arms"]
    )
    if need_loras:
        _run_cmd(base_cmd + ["--phase", "prep"], label=f"{track}:prep")
        _run_cmd(base_cmd + ["--phase", "loras"], label=f"{track}:loras")
    else:
        print(f"[{track}] all LoRA arms already complete; skipping prep+loras", flush=True)

    # 2. Optional standalone fp32 base parity control (precision-matched vs drop_top_16 / full_ref)
    if cfg.get("base_fp32_arm"):
        if _load_complete_arm(cfg["out_dir"] / f"{cfg['base_fp32_arm']}.jsonl", expected) is None:
            _run_cmd(base_cmd + ["--phase", "base_fp32"], label=f"{track}:base_fp32")
        else:
            print(f"[{track}] base_fp32 arm already complete; skipping", flush=True)

    # 3. Complement arm (one clean subprocess; cleans up temp patch & merged dir immediately)
    if _load_complete_arm(cfg["out_dir"] / f"{cfg['complement_arm']}.jsonl", expected) is None:
        _run_cmd(base_cmd + ["--phase", "complement"], label=f"{track}:complement")
    else:
        print(f"[{track}] complement arm {cfg['complement_arm']} already complete; skipping", flush=True)

    # 4. Optional full_proj2d arm (separates rank truncation from embed_tokens/lm_head shift)
    if cfg.get("full_proj2d_arm"):
        if _load_complete_arm(cfg["out_dir"] / f"{cfg['full_proj2d_arm']}.jsonl", expected) is None:
            _run_cmd(base_cmd + ["--phase", "full_proj2d"], label=f"{track}:full_proj2d")
        else:
            print(f"[{track}] full_proj2d arm already complete; skipping", flush=True)

    # 5. Full reference arm (one clean subprocess)
    if _load_complete_arm(cfg["out_dir"] / f"{cfg['full_ref_arm']}.jsonl", expected) is None:
        _run_cmd(base_cmd + ["--phase", "full_ref"], label=f"{track}:full_ref")
    else:
        print(f"[{track}] full ref arm {cfg['full_ref_arm']} already complete; skipping", flush=True)

    # 6. Summary JSON with cluster-aware permutation tests & bootstrap CIs
    _run_cmd(base_cmd + ["--phase", "summarize"], label=f"{track}:summarize")


def main() -> int:
    ap = argparse.ArgumentParser(description="Slice 1 vLLM Band & Boundary Sweep")
    ap.add_argument("--track", choices=("qwen15_simplerl", "nanbeige3b_kd", "both"), default="qwen15_simplerl")
    ap.add_argument(
        "--phase",
        choices=("all", "prep", "loras", "base_fp32", "complement", "full_proj2d", "full_ref", "summarize"),
        default="all",
    )
    ap.add_argument("--data", default="/data/band_sweep_130.jsonl")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--wsp-patch", default=None)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=(int(os.environ["MAX_TOKENS"]) if os.environ.get("MAX_TOKENS", "").strip() else None),
    )
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    args = ap.parse_args()

    tracks = ["qwen15_simplerl", "nanbeige3b_kd"] if args.track == "both" else [args.track]

    if args.phase == "all":
        for tr in tracks:
            _run_track_all(tr, args)
        return 0

    if len(tracks) != 1:
        raise SystemExit(f"--phase {args.phase} requires a single --track")
    tr = tracks[0]
    cfg = _track_config(tr, Path(args.work))
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)
    items = _load_items(Path(args.data))

    if args.phase == "prep":
        _prepare_loras(cfg, _find_wsp_patch(args.wsp_patch))
    elif args.phase == "loras":
        _run_phase_loras(cfg, items, args)
    elif args.phase == "base_fp32":
        if not cfg.get("base_fp32_arm"):
            print(f"[{tr}] no base_fp32 arm configured; skipping", flush=True)
            return 0
        _run_phase_standalone(cfg, items, args, cfg["base_fp32_arm"], cfg["base_dir"], cleanup_dir=False)
    elif args.phase == "complement":
        expected = len(items) * args.n
        if _load_complete_arm(cfg["out_dir"] / f"{cfg['complement_arm']}.jsonl", expected) is not None:
            print(f"[{tr}/{cfg['complement_arm']}] already complete; skipping", flush=True)
            return 0
        merged_dir = _prepare_complement(cfg, _find_wsp_patch(args.wsp_patch))
        _run_phase_standalone(cfg, items, args, cfg["complement_arm"], merged_dir, cleanup_dir=True)
    elif args.phase == "full_proj2d":
        if not cfg.get("full_proj2d_arm"):
            print(f"[{tr}] no full_proj2d arm configured; skipping", flush=True)
            return 0
        expected = len(items) * args.n
        if _load_complete_arm(cfg["out_dir"] / f"{cfg['full_proj2d_arm']}.jsonl", expected) is not None:
            print(f"[{tr}/{cfg['full_proj2d_arm']}] already complete; skipping", flush=True)
            return 0
        merged_dir = _prepare_full_proj2d(cfg, _find_wsp_patch(args.wsp_patch))
        _run_phase_standalone(cfg, items, args, cfg["full_proj2d_arm"], merged_dir, cleanup_dir=True)
    elif args.phase == "full_ref":
        _run_phase_standalone(cfg, items, args, cfg["full_ref_arm"], cfg["ref_dir"], cleanup_dir=False)
    elif args.phase == "summarize":
        _summarize_track(cfg, items, Path(args.data), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
