#!/usr/bin/env python3
"""wsp_patch.py (Schema v2.0) — streaming weight-space laboratory CLI for
parity auditing, GPU/CPU streaming SVD censuses, disjoint spectral-band
extraction, complementary ablations, random orthogonal controls, SVD basis
caching, OpenEvolve recipe compilation, PEFT/vLLM LoRA export, and checkpoint
application/composition.

Dependencies: torch, safetensors, stdlib only.

Subcommands:
  census         <base_dir> <ref_dir> [--svd] [--device auto|cpu|cuda] [-o census.json]
  extract        <base_dir> <ref_dir> (--rank R | --energy-tau T | --rank-slice S:E)
                 [--scope all|attn|mlp] [--layers 0,1,5-10] [--alpha A] [--complement]
                 [--with-randctrl 3407,42,1337] [--export-lora <lora_dir>]
                 [--lora-dtype bf16|fp16|fp32] [--patch-dtype fp32|bf16|fp16]
                 [--allow-config-mismatch] [--allow-partial]
                 [--device auto|cpu|cuda] -o patch.safetensors
  cache-svd      <base_dir> <ref_dir> [--max-rank 64] [--scope all|attn|mlp]
                 [--layers 0,1,5-10] [--basis-dtype fp32|bf16|fp16]
                 [--allow-config-mismatch] [--allow-partial]
                 [--device auto|cpu|cuda] -o <basis_dir>
  compile-recipe <basis_dir> <recipe.json> -o <lora_dir>
                 [--lora-dtype bf16|fp16|fp32] [--device auto|cpu|cuda]
  apply          <base_dir> <patch.safetensors> [--alpha 1.0]
                 [--out-dtype bf16|fp16|fp32] [--allow-config-mismatch]
                 [--device auto|cpu|cuda] -o <out_dir_or_file>
  compose        <base_dir> <p1.safetensors> <p2.safetensors> ...
                 [--op add|ties|dare] [--weights w1,w2] [--density 0.5]
                 [--drop-p 0.2] [--seed 3407] [--out-dtype bf16|fp16|fp32]
                 [--allow-config-mismatch] [--device auto|cpu|cuda]
                 -o <out_dir_or_file>
  audit          <gen.jsonl> [--baseline base.jsonl] [--max-ctx 4096]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "2.0"

ATTN_TAGS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TAGS = ("gate_proj", "up_proj", "down_proj")
PROJ_TAGS = ATTN_TAGS + MLP_TAGS

_MODULE_RE = re.compile(r"\.(" + "|".join(PROJ_TAGS) + r")\.weight$")
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")

CONFIG_KEYS = (
    "architectures",
    "model_type",
    "max_position_embeddings",
    "rope_theta",
    "rope_scaling",
    "vocab_size",
    "bos_token_id",
    "eos_token_id",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_loops",
    "num_attention_heads",
    "num_key_value_heads",
)

CRITICAL_ARCH_KEYS = (
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "num_loops",
)

FRAMING_KEYS = (
    "rope_theta",
    "rope_scaling",
    "bos_token_id",
    "eos_token_id",
    "chat_template",
)

SIDECAR_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "added_tokens.json",
    "chat_template.jinja",
)

DTYPE_NAMES = ("bf16", "fp16", "fp32")
_RANKCTRL_MAX_LORA_RANK = 128


def _torch_dtype(name: str):
    import torch

    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name!r}")


def _resolve_device(spec: str):
    import torch

    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but CUDA is not available")
        return torch.device("cuda")
    raise ValueError(f"Unsupported device: {spec!r}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_module_name(k: str) -> str | None:
    m = _MODULE_RE.search(k)
    return m.group(1) if m else None


def _extract_layer_idx(k: str) -> int | None:
    m = _LAYER_RE.search(k)
    return int(m.group(1)) if m else None


def _classify_key(k: str) -> str:
    if "embed_tokens" in k:
        return "embed"
    if "lm_head" in k:
        return "lm_head"
    if k.endswith(".bias"):
        return "bias"
    if "norm" in k.lower():
        return "norm"
    mod = _extract_module_name(k)
    if mod in ATTN_TAGS:
        return "attn"
    if mod in MLP_TAGS:
        return "mlp"
    return "other"


def _scope_match(k: str, scope: str) -> bool:
    cls = _classify_key(k)
    if scope == "all":
        return cls in ("attn", "mlp")
    return cls == scope


def _parse_layers(spec: str | None) -> set[int] | None:
    if not spec or not spec.strip():
        return None
    layers: set[int] = set()
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            pieces = tok.split("-", 1)
            lo, hi = int(pieces[0].strip()), int(pieces[1].strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid layer range: {tok!r}")
            layers.update(range(lo, hi + 1))
        else:
            idx = int(tok)
            if idx < 0:
                raise ValueError(f"Invalid layer index: {tok!r}")
            layers.add(idx)
    if not layers:
        raise ValueError(f"Empty --layers specification: {spec!r}")
    return layers


def _layer_match(k: str, layers: set[int] | None) -> bool:
    if layers is None:
        return True
    idx = _extract_layer_idx(k)
    return idx is not None and idx in layers


def _parse_rank_slice(spec: str) -> tuple[int, int | None]:
    if ":" not in spec:
        raise ValueError(f"Invalid rank slice {spec!r}; expected S:E (e.g. 0:4, 4:16, 16:)")
    s_str, e_str = spec.split(":", 1)
    s_str, e_str = s_str.strip(), e_str.strip()
    start = int(s_str) if s_str else 0
    if e_str == "" or e_str.lower() == "end":
        end: int | None = None
    else:
        end = int(e_str)
    if start < 0:
        raise ValueError(f"Slice start must be >= 0, got {spec!r}")
    if end is not None and end <= start:
        raise ValueError(f"Slice end must be > start, got {spec!r}")
    return start, end


def _select_band(
    S: Any,
    rank: int | None,
    energy_tau: float | None,
    rank_slice: tuple[int, int | None] | None,
) -> tuple[int, int]:
    import torch

    ns = int(S.numel())
    if rank is not None:
        if rank < 1:
            raise ValueError(f"Requested rank must be >= 1, got {rank}")
        return 0, min(rank, ns)
    if rank_slice is not None:
        s, e = rank_slice
        if s < 0 or (e is not None and e <= s):
            raise ValueError(f"Invalid rank_slice {s}:{e}")
        e_eff = ns if e is None else min(e, ns)
        s_eff = min(s, ns)
        if s_eff >= e_eff:
            return ns, ns
        return s_eff, e_eff
    assert energy_tau is not None
    if not (0.0 < energy_tau <= 1.0):
        raise ValueError(f"energy_tau must be in (0, 1], got {energy_tau}")
    S2 = S * S
    tot = S2.sum()
    if float(tot.item()) == 0.0:
        return 0, 0
    cum = torch.cumsum(S2, dim=0) / tot
    idx = int(torch.searchsorted(cum, energy_tau).item()) + 1
    return 0, min(idx, ns)


class SafeTensorReader:
    """Lazy per-tensor streaming reader over single or sharded safetensors.

    Uses safetensors.safe_open (memory-mapped) and fetches one tensor at a time
    so full checkpoints are never materialized in RAM.
    """

    def __init__(self, path: str | Path):
        self.root = Path(path)
        self.weight_map: dict[str, Path] = {}
        self.is_sharded = False
        self.index_metadata: dict[str, Any] = {}
        self._handles: dict[Path, Any] = {}
        self._discover()

    def _discover(self) -> None:
        from safetensors import safe_open

        if self.root.is_file() and self.root.suffix == ".safetensors":
            self._index_single_file(self.root, safe_open)
            return

        if not self.root.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {self.root}")

        idx_path = self.root / "model.safetensors.index.json"
        if idx_path.exists():
            idx_data = json.loads(idx_path.read_text())
            self.index_metadata = dict(idx_data.get("metadata") or {})
            wmap = idx_data["weight_map"]
            self.is_sharded = True
            for k, shard_rel in wmap.items():
                shard_p = self.root / shard_rel
                if not shard_p.exists():
                    raise FileNotFoundError(f"Missing shard referenced in index: {shard_p}")
                self.weight_map[k] = shard_p
            return

        single = self.root / "model.safetensors"
        if single.exists():
            self._index_single_file(single, safe_open)
            return

        raise FileNotFoundError(f"No safetensors or index found in {self.root}")

    def _index_single_file(self, fp: Path, safe_open_fn: Any) -> None:
        with safe_open_fn(str(fp), framework="pt", device="cpu") as f:
            for k in f.keys():
                self.weight_map[k] = fp

    def _open_shard(self, shard_path: Path):
        from safetensors import safe_open

        h = self._handles.get(shard_path)
        if h is None:
            h = safe_open(str(shard_path), framework="pt", device="cpu")
            self._handles[shard_path] = h
        return h

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> "SafeTensorReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __contains__(self, key: str) -> bool:
        return key in self.weight_map

    def keys(self) -> list[str]:
        return sorted(self.weight_map.keys())

    def shards(self) -> list[Path]:
        return sorted(set(self.weight_map.values()))

    def shard_key_map(self) -> dict[Path, list[str]]:
        out: dict[Path, list[str]] = {}
        for k in self.keys():
            out.setdefault(self.weight_map[k], []).append(k)
        return out

    def metadata(self) -> dict[str, str]:
        shards = self.shards()
        if not shards:
            return {}
        h = self._open_shard(shards[0])
        return dict(h.metadata() or {})

    def shape(self, key: str) -> tuple[int, ...]:
        h = self._open_shard(self.weight_map[key])
        return tuple(h.get_slice(key).get_shape())

    def total_numel(self) -> int:
        total = 0
        for k in self.weight_map:
            sh = self.shape(k)
            total += math.prod(sh) if sh else 1
        return total

    def get_tensor(self, key: str, device: Any = None, dtype: Any = None):
        h = self._open_shard(self.weight_map[key])
        t = h.get_tensor(key)
        if device is not None and device.type != "cpu":
            t = t.to(device=device, non_blocking=False)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        return t.contiguous()


def _config_check(base_dir: Path, ref_dir: Path) -> dict[str, Any]:
    """Audit config.json keys across critical architectural and framing dimensions."""
    bc, rc = base_dir / "config.json", ref_dir / "config.json"
    if not (bc.exists() and rc.exists()):
        return {
            "checked": False,
            "mismatches": {},
            "critical_mismatches": {},
            "framing_mismatches": {},
            "base_config_sha256": _sha256_file(bc) if bc.exists() else "",
            "ref_config_sha256": _sha256_file(rc) if rc.exists() else "",
        }
    bcfg, rcfg = json.loads(bc.read_text()), json.loads(rc.read_text())
    mism = {k: [bcfg.get(k), rcfg.get(k)] for k in CONFIG_KEYS if bcfg.get(k) != rcfg.get(k)}
    crit = {k: v for k, v in mism.items() if k in CRITICAL_ARCH_KEYS}
    framing = {k: v for k, v in mism.items() if k in FRAMING_KEYS}
    return {
        "checked": True,
        "mismatches": mism,
        "critical_mismatches": crit,
        "framing_mismatches": framing,
        "base_config_sha256": _sha256_file(bc),
        "ref_config_sha256": _sha256_file(rc),
    }


def _normalize_chat_template(ct: Any) -> str | None:
    if ct is None:
        return None
    if isinstance(ct, str):
        return ct
    return json.dumps(ct, sort_keys=True)


def _tokenizer_check(base_dir: Path, ref_dir: Path) -> dict[str, Any]:
    """Audit tokenizer_config.json (chat_template, bos_token, eos_token) and tokenizer.json."""
    btc, rtc = base_dir / "tokenizer_config.json", ref_dir / "tokenizer_config.json"
    btj, rtj = base_dir / "tokenizer.json", ref_dir / "tokenizer.json"

    res: dict[str, Any] = {
        "checked": False,
        "mismatches": {},
        "base": {},
        "ref": {},
    }

    any_checked = False
    if btc.exists() or rtc.exists():
        b_info: dict[str, Any] = {"present": btc.exists()}
        r_info: dict[str, Any] = {"present": rtc.exists()}
        if btc.exists():
            bdata = json.loads(btc.read_text())
            bct = _normalize_chat_template(bdata.get("chat_template"))
            b_info.update({
                "chat_template_sha256": _sha256_text(bct) if bct is not None else None,
                "chat_template_len": len(bct) if bct is not None else 0,
                "bos_token": bdata.get("bos_token"),
                "eos_token": bdata.get("eos_token"),
            })
        if rtc.exists():
            rdata = json.loads(rtc.read_text())
            rct = _normalize_chat_template(rdata.get("chat_template"))
            r_info.update({
                "chat_template_sha256": _sha256_text(rct) if rct is not None else None,
                "chat_template_len": len(rct) if rct is not None else 0,
                "bos_token": rdata.get("bos_token"),
                "eos_token": rdata.get("eos_token"),
            })
        res["base"]["tokenizer_config"] = b_info
        res["ref"]["tokenizer_config"] = r_info
        if btc.exists() and rtc.exists():
            any_checked = True
            if b_info["chat_template_sha256"] != r_info["chat_template_sha256"]:
                res["mismatches"]["chat_template"] = [
                    {
                        "sha256": b_info["chat_template_sha256"],
                        "len": b_info["chat_template_len"],
                    },
                    {
                        "sha256": r_info["chat_template_sha256"],
                        "len": r_info["chat_template_len"],
                    },
                ]
            if b_info["bos_token"] != r_info["bos_token"]:
                res["mismatches"]["bos_token"] = [b_info["bos_token"], r_info["bos_token"]]
            if b_info["eos_token"] != r_info["eos_token"]:
                res["mismatches"]["eos_token"] = [b_info["eos_token"], r_info["eos_token"]]
        else:
            res["mismatches"]["tokenizer_config_present"] = [btc.exists(), rtc.exists()]

    if btj.exists() or rtj.exists():
        b_sha = _sha256_file(btj) if btj.exists() else None
        r_sha = _sha256_file(rtj) if rtj.exists() else None
        res["base"]["tokenizer_json_sha256"] = b_sha
        res["ref"]["tokenizer_json_sha256"] = r_sha
        if btj.exists() and rtj.exists():
            any_checked = True
            if b_sha != r_sha:
                res["mismatches"]["tokenizer_json_sha256"] = [b_sha, r_sha]
        else:
            res["mismatches"]["tokenizer_json_present"] = [btj.exists(), rtj.exists()]

    res["checked"] = any_checked
    return res


def _enforce_config_and_tokenizer_gates(
    base_dir: Path,
    ref_dir: Path,
    allow_config_mismatch: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = _config_check(base_dir, ref_dir)
    tok = _tokenizer_check(base_dir, ref_dir)

    crit = cfg.get("critical_mismatches", {})
    if crit:
        raise SystemExit(
            f"REFUSED: critical architecture mismatch in config.json: {json.dumps(crit)}"
        )

    framing: dict[str, Any] = dict(cfg.get("framing_mismatches", {}))
    if "chat_template" in tok.get("mismatches", {}):
        framing["chat_template"] = tok["mismatches"]["chat_template"]

    if framing:
        msg = f"runtime framing mismatch: {json.dumps(framing)}"
        if not allow_config_mismatch:
            raise SystemExit(f"REFUSED: {msg} (pass --allow-config-mismatch to override)")
        print(f"WARNING: --allow-config-mismatch overriding {msg}", file=sys.stderr)

    return cfg, tok


def _check_tensor_parity(
    base_reader: SafeTensorReader,
    ref_reader: SafeTensorReader,
    scope: str | None = None,
    layers: set[int] | None = None,
) -> tuple[list[str], list[str], list[dict[str, Any]], list[str]]:
    bkeys = set(base_reader.keys())
    rkeys = set(ref_reader.keys())

    if scope is not None:
        bkeys = {k for k in bkeys if _scope_match(k, scope) and _layer_match(k, layers)}
        rkeys = {k for k in rkeys if _scope_match(k, scope) and _layer_match(k, layers)}

    only_in_base = sorted(bkeys - rkeys)
    only_in_ref = sorted(rkeys - bkeys)
    common = sorted(bkeys & rkeys)
    shape_mismatches: list[dict[str, Any]] = []
    valid_common: list[str] = []
    for k in common:
        bs = base_reader.shape(k)
        rs = ref_reader.shape(k)
        if bs != rs:
            shape_mismatches.append({"key": k, "base_shape": list(bs), "ref_shape": list(rs)})
        else:
            valid_common.append(k)
    return only_in_base, only_in_ref, shape_mismatches, valid_common


def _enforce_scoped_parity(
    base_reader: SafeTensorReader,
    ref_reader: SafeTensorReader,
    scope: str,
    layers: set[int] | None,
    allow_partial: bool,
) -> list[str]:
    only_b, only_r, shape_mism, valid_common = _check_tensor_parity(
        base_reader, ref_reader, scope=scope, layers=layers
    )
    problems: list[str] = []
    if only_b:
        problems.append(f"only_in_base ({len(only_b)}): {only_b[:5]}")
    if only_r:
        problems.append(f"only_in_ref ({len(only_r)}): {only_r[:5]}")
    if shape_mism:
        problems.append(f"shape_mismatches ({len(shape_mism)}): {shape_mism[:5]}")

    if problems:
        detail = "; ".join(problems)
        if not allow_partial:
            raise SystemExit(
                f"REFUSED: scoped tensor parity mismatch ({detail}) "
                f"(pass --allow-partial to skip mismatched keys)"
            )
        print(f"WARNING: --allow-partial skipping mismatched scoped keys: {detail}", file=sys.stderr)

    target_keys = [k for k in valid_common if len(base_reader.shape(k)) == 2]
    if not target_keys:
        raise SystemExit(
            f"REFUSED: no matched 2D tensors found for scope={scope!r}, layers={sorted(layers) if layers else 'all'}"
        )
    return target_keys


def _displacement_regime(mean_rel_fro: float) -> str:
    if mean_rel_fro < 0.005:
        return "small_<0.5%"
    if mean_rel_fro < 0.05:
        return "moderate_0.5_5%"
    return "large_>5%_check_basis_rotation"


def _fast_svd_s2(d: Any) -> Any:
    """Return descending squared singular values S^2 via float64 symmetric Gram eigvalsh."""
    import torch

    m, n = int(d.shape[0]), int(d.shape[1])
    if min(m, n) < 128:
        S = torch.linalg.svdvals(d)
        return S * S
    d64 = d.to(torch.float64)
    G = (d64.T @ d64) if m >= n else (d64 @ d64.T)
    evals = torch.linalg.eigvalsh(G)
    del d64, G
    return torch.clamp(evals.flip(0), min=0.0).to(torch.float32)


def _fast_topk_svd(d: Any, k: int) -> tuple[Any, Any, Any, Any]:
    """Return exact top-k (Uk, Sk, Vhk, S2_all) via float64 Gram eigenspace + QR-projected SVD."""
    import torch

    m, n = int(d.shape[0]), int(d.shape[1])
    min_dim = min(m, n)
    rk = min(k, min_dim)
    if rk >= min_dim or min_dim < 128:
        U, S, Vh = torch.linalg.svd(d, full_matrices=False)
        return U[:, :rk], S[:rk], Vh[:rk, :], (S * S)

    d64 = d.to(torch.float64)
    if m >= n:
        G = d64.T @ d64
        evals, evecs = torch.linalg.eigh(G)
        S2_all = torch.clamp(evals.flip(0), min=0.0).to(torch.float32)
        Vk = evecs[:, -rk:].flip(1)
        del G, evals, evecs
        Q, _ = torch.linalg.qr(d64 @ Vk, mode="reduced")
        u_s, S_k, Vh_k = torch.linalg.svd(Q.T @ d64, full_matrices=False)
        U_k = (Q @ u_s).to(torch.float32)
        del d64, Vk, Q, u_s
        return U_k, S_k.to(torch.float32), Vh_k.to(torch.float32), S2_all
    else:
        G = d64 @ d64.T
        evals, evecs = torch.linalg.eigh(G)
        S2_all = torch.clamp(evals.flip(0), min=0.0).to(torch.float32)
        Uk0 = evecs[:, -rk:].flip(1)
        del G, evals, evecs
        Qt, _ = torch.linalg.qr((Uk0.T @ d64).T, mode="reduced")
        U_k, S_k, vh_s = torch.linalg.svd(d64 @ Qt, full_matrices=False)
        Vh_k = (vh_s @ Qt.T).to(torch.float32)
        del d64, Uk0, Qt, vh_s
        return U_k.to(torch.float32), S_k.to(torch.float32), Vh_k, S2_all


def compute_census_streaming(
    base_reader: SafeTensorReader,
    ref_reader: SafeTensorReader,
    do_svd: bool = True,
    device: Any = None,
    base_dir: Path | None = None,
    ref_dir: Path | None = None,
) -> dict[str, Any]:
    import torch

    if device is None:
        device = torch.device("cpu")

    only_in_base, only_in_ref, shape_mismatches, valid_common = _check_tensor_parity(
        base_reader, ref_reader, scope=None, layers=None
    )

    groups: dict[str, list[float]] = {
        "proj2d": [],
        "attn": [],
        "mlp": [],
        "embed": [],
        "lm_head": [],
        "norm": [],
        "bias": [],
    }
    per_layer: dict[str, list[float]] = {}
    srank: list[float] = []
    cum_bands: dict[str, list[float]] = {
        "top1": [],
        "top4": [],
        "top8": [],
        "top16": [],
        "top32": [],
        "top64": [],
    }
    disjoint_bands: dict[str, list[float]] = {
        "band_0_4": [],
        "band_4_16": [],
        "band_16_32": [],
        "band_32_64": [],
        "band_64_plus": [],
    }

    for k in valid_common:
        cls = _classify_key(k)
        if cls == "other":
            continue
        bw = base_reader.get_tensor(k, device=device, dtype=torch.float32)
        rw = ref_reader.get_tensor(k, device=device, dtype=torch.float32)
        d = rw - bw
        bn = float(torch.linalg.norm(bw).item())
        dn = float(torch.linalg.norm(d).item())
        rel = dn / bn if bn > 0 else 0.0
        ndim = bw.ndim
        del bw, rw

        if cls in ("attn", "mlp"):
            if ndim != 2:
                del d
                continue
            groups["proj2d"].append(rel)
            groups[cls].append(rel)
            lidx = _extract_layer_idx(k)
            if lidx is not None:
                per_layer.setdefault(f"L{lidx}", []).append(rel)
            if do_svd and dn > 0:
                S2 = _fast_svd_s2(d)
                tot = float(S2.sum().item())
                if tot > 0:
                    srank.append(tot / float(S2[0].item()))
                    for name, k_end in (
                        ("top1", 1),
                        ("top4", 4),
                        ("top8", 8),
                        ("top16", 16),
                        ("top32", 32),
                        ("top64", 64),
                    ):
                        cum_bands[name].append(float(S2[:k_end].sum().item() / tot))
                    disjoint_bands["band_0_4"].append(float(S2[0:4].sum().item() / tot))
                    disjoint_bands["band_4_16"].append(float(S2[4:16].sum().item() / tot))
                    disjoint_bands["band_16_32"].append(float(S2[16:32].sum().item() / tot))
                    disjoint_bands["band_32_64"].append(float(S2[32:64].sum().item() / tot))
                    disjoint_bands["band_64_plus"].append(float(S2[64:].sum().item() / tot))
                del S2
        elif cls in groups:
            groups[cls].append(rel)
        del d

    mean = lambda xs: round(sum(xs) / len(xs), 6) if xs else 0.0
    mrf = mean(groups["proj2d"])
    cfg = (
        _config_check(base_dir, ref_dir)
        if (base_dir and ref_dir)
        else {"checked": False, "mismatches": {}, "critical_mismatches": {}, "framing_mismatches": {}}
    )
    tok = (
        _tokenizer_check(base_dir, ref_dir)
        if (base_dir and ref_dir)
        else {"checked": False, "mismatches": {}, "base": {}, "ref": {}}
    )

    rep: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "device": str(device),
        "config_check": cfg,
        "tokenizer_check": tok,
        "only_in_base": only_in_base,
        "only_in_ref": only_in_ref,
        "shape_mismatches": shape_mismatches,
        "n_proj2d": len(groups["proj2d"]),
        "mean_rel_fro": mrf,
        "max_rel_fro": round(max(groups["proj2d"]), 6) if groups["proj2d"] else 0.0,
        "attn_mean_rel_fro": mean(groups["attn"]),
        "mlp_mean_rel_fro": mean(groups["mlp"]),
        "embed_mean_rel_fro": mean(groups["embed"]),
        "lm_head_mean_rel_fro": mean(groups["lm_head"]),
        "norm_mean_rel_fro": mean(groups["norm"]),
        "norm_max_rel_fro": round(max(groups["norm"]), 6) if groups["norm"] else 0.0,
        "bias_mean_rel_fro": mean(groups["bias"]),
        "bias_max_rel_fro": round(max(groups["bias"]), 6) if groups["bias"] else 0.0,
        "displacement_regime": _displacement_regime(mrf),
        "per_layer_mean_rel_fro": {
            lk: mean(vs) for lk, vs in sorted(per_layer.items(), key=lambda x: int(x[0][1:]))
        },
    }
    if do_svd:
        rep["mean_stable_rank"] = mean(srank)
        for name, vals in cum_bands.items():
            rep[f"mean_{name}_energy"] = mean(vals)
        for name, vals in disjoint_bands.items():
            rep[f"mean_{name}_energy"] = mean(vals)
        rep["cumulative_energy_bands"] = {name: mean(vals) for name, vals in cum_bands.items()}
        rep["disjoint_energy_bands"] = {name: mean(vals) for name, vals in disjoint_bands.items()}
    return rep


def _lora_key_prefix(weight_key: str) -> str:
    stem = weight_key[:-7] if weight_key.endswith(".weight") else weight_key
    return f"base_model.model.{stem}"


def _write_lora_dir(
    lora_dir: Path,
    factors: dict[str, tuple[Any, Any]],
    lora_dtype_name: str,
    metadata: dict[str, Any],
    layers_to_transform: list[int] | None = None,
) -> int:
    """Write a PEFT/vLLM compatible LoRA directory from per-weight (B, A) factors.

    factors[weight_key] = (lora_B [out, k], lora_A [k, in]) in float32 on CPU,
    such that lora_B @ lora_A equals the exact scaled delta.
    """
    import torch
    from safetensors.torch import save_file

    if not factors:
        raise SystemExit("REFUSED: no non-zero LoRA factors to export")

    lora_dtype = _torch_dtype(lora_dtype_name)
    max_k = max(int(B.shape[1]) for B, _ in factors.values())
    if max_k < 1:
        raise SystemExit("REFUSED: effective LoRA rank is 0")

    target_modules = sorted(
        {m for k in factors if (m := _extract_module_name(k)) is not None}
    )

    lora_dir.mkdir(parents=True, exist_ok=True)
    adapter_tensors: dict[str, Any] = {}
    for k in sorted(factors.keys()):
        B, A = factors[k]
        out_f, r_k = int(B.shape[0]), int(B.shape[1])
        in_f = int(A.shape[1])
        if r_k < max_k:
            B_pad = torch.zeros((out_f, max_k), dtype=lora_dtype)
            A_pad = torch.zeros((max_k, in_f), dtype=lora_dtype)
            B_pad[:, :r_k] = B.to(dtype=lora_dtype)
            A_pad[:r_k, :] = A.to(dtype=lora_dtype)
            B_out, A_out = B_pad, A_pad
        else:
            B_out = B.to(dtype=lora_dtype)
            A_out = A.to(dtype=lora_dtype)
        prefix = _lora_key_prefix(k)
        adapter_tensors[f"{prefix}.lora_A.weight"] = A_out.contiguous().cpu()
        adapter_tensors[f"{prefix}.lora_B.weight"] = B_out.contiguous().cpu()

    adapter_cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": max_k,
        "lora_alpha": max_k,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "target_modules": target_modules,
        "modules_to_save": None,
        "use_rslora": False,
        "use_dora": False,
    }
    if layers_to_transform is not None:
        adapter_cfg["layers_to_transform"] = layers_to_transform

    (lora_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n")
    save_file(
        adapter_tensors,
        str(lora_dir / "adapter_model.safetensors"),
        metadata={"schema_version": SCHEMA_VERSION, "r": str(max_k), "lora_alpha": str(max_k)},
    )
    meta_out = {
        **metadata,
        "schema_version": SCHEMA_VERSION,
        "r": max_k,
        "lora_alpha": max_k,
        "lora_dtype": lora_dtype_name,
        "target_modules": target_modules,
        "n_tensors": len(factors),
    }
    (lora_dir / "wsp_metadata.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    return max_k


def _factorize_to_ba(Us: Any, Ss: Any, Vhs: Any, alpha: float = 1.0):
    """Build exact (lora_B, lora_A) on CPU float32 so lora_B @ lora_A == alpha * Us @ diag(Ss) @ Vhs."""
    import torch

    if Ss.numel() == 0:
        out_f, in_f = Us.shape[0], Vhs.shape[1]
        return torch.zeros((out_f, 0), dtype=torch.float32), torch.zeros((0, in_f), dtype=torch.float32)
    scale_abs = abs(alpha)
    sign = -1.0 if alpha < 0 else 1.0
    sqrt_s = torch.sqrt(Ss * scale_abs)
    B = (sign * (Us * sqrt_s.unsqueeze(0))).detach().cpu().to(torch.float32).contiguous()
    A = (sqrt_s.unsqueeze(1) * Vhs).detach().cpu().to(torch.float32).contiguous()
    return B, A


def _signed_factorize_to_ba(U: Any, s_eff: Any, Vh: Any):
    """Build exact (lora_B, lora_A) on CPU float32 where s_eff may have negative entries."""
    import torch

    nz = s_eff != 0
    if not bool(nz.any().item()):
        return None
    u_sel = U[:, nz]
    s_sel = s_eff[nz]
    vh_sel = Vh[nz, :]
    sign_vec = torch.sign(s_sel)
    sqrt_s = torch.sqrt(torch.abs(s_sel))
    B = (u_sel * (sign_vec * sqrt_s).unsqueeze(0)).detach().cpu().to(torch.float32).contiguous()
    A = (sqrt_s.unsqueeze(1) * vh_sel).detach().cpu().to(torch.float32).contiguous()
    return B, A


def _randctrl_factors(m: int, n: int, k: int, gen: Any, device: Any):
    """Generate orthonormal random (qU [m,k], qV.T [k,n]) reproducibly across CPU/CUDA."""
    import torch

    gU = torch.randn((m, k), generator=gen, dtype=torch.float32)
    gV = torch.randn((n, k), generator=gen, dtype=torch.float32)
    if device.type != "cpu":
        gU = gU.to(device)
        gV = gV.to(device)
    qU, _ = torch.linalg.qr(gU, mode="reduced")
    qV, _ = torch.linalg.qr(gV, mode="reduced")
    return qU, qV.T


def _extract_streaming(
    base_reader: SafeTensorReader,
    ref_reader: SafeTensorReader,
    target_keys: list[str],
    rank: int | None,
    energy_tau: float | None,
    rank_slice: tuple[int, int | None] | None,
    alpha: float,
    complement: bool,
    patch_dtype: Any,
    device: Any,
    randctrl_seeds: list[int],
    export_lora: bool,
) -> tuple[
    dict[str, Any],
    int,
    dict[str, tuple[Any, Any]] | None,
    dict[str, dict[str, Any]],
    dict[int, dict[str, Any]],
    dict[int, int],
    dict[int, dict[str, tuple[Any, Any]] | None],
    dict[int, dict[str, dict[str, Any]]],
]:
    import torch

    main_tensors: dict[str, Any] = {}
    main_edited = 0
    main_lora: dict[str, tuple[Any, Any]] | None = {} if export_lora else None
    main_norms: dict[str, dict[str, Any]] = {}

    rc_tensors: dict[int, dict[str, Any]] = {s: {} for s in randctrl_seeds}
    rc_edited: dict[int, int] = {s: 0 for s in randctrl_seeds}
    rc_lora: dict[int, dict[str, tuple[Any, Any]] | None] = {
        s: ({} if export_lora else None) for s in randctrl_seeds
    }
    rc_norms: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in randctrl_seeds}
    rc_gens: dict[int, Any] = {
        s: torch.Generator(device="cpu").manual_seed(s) for s in randctrl_seeds
    }

    for k in target_keys:
        bw = base_reader.get_tensor(k, device=device, dtype=torch.float32)
        rw = ref_reader.get_tensor(k, device=device, dtype=torch.float32)
        d = rw - bw
        base_fro = float(torch.linalg.norm(bw).item())
        full_delta_fro = float(torch.linalg.norm(d).item())
        del bw, rw

        U, S, Vh = torch.linalg.svd(d, full_matrices=False)
        s0, s1 = _select_band(S, rank, energy_tau, rank_slice)
        Us, Ss, Vhs = U[:, s0:s1], S[s0:s1], Vh[s0:s1, :]
        k_sel = int(Ss.numel())
        m, n = int(d.shape[0]), int(d.shape[1])

        if complement:
            slice_delta = (Us * Ss) @ Vhs if k_sel > 0 else torch.zeros_like(d)
            recon = (d - slice_delta) * alpha
            patch_fro = float(torch.linalg.norm(recon).item())
            main_tensors[f"{k}::full"] = recon.detach().cpu().to(patch_dtype).contiguous()
            main_edited += recon.numel()
            del slice_delta, recon

            # Complement singular triplets are [0:s0] U [s1:ns]
            ns = int(S.numel())
            comp_rank = ns - k_sel
            main_norms[k] = {
                "rank": comp_rank,
                "excluded_slice": [s0, s1],
                "base_fro": round(base_fro, 6),
                "full_delta_fro": round(full_delta_fro, 6),
                "patch_fro": round(patch_fro, 6),
                "rel_fro": round(patch_fro / base_fro, 6) if base_fro > 0 else 0.0,
            }
            if main_lora is not None:
                if comp_rank > _RANKCTRL_MAX_LORA_RANK:
                    raise SystemExit(
                        f"REFUSED: --export-lora with --complement requires residual rank <= {_RANKCTRL_MAX_LORA_RANK}, "
                        f"but {k} has residual rank {comp_rank}"
                    )
                if comp_rank > 0:
                    Uc = torch.cat([U[:, :s0], U[:, s1:]], dim=1)
                    Sc = torch.cat([S[:s0], S[s1:]], dim=0)
                    Vhc = torch.cat([Vh[:s0, :], Vh[s1:, :]], dim=0)
                    main_lora[k] = _factorize_to_ba(Uc, Sc, Vhc, alpha=alpha)
        else:
            if k_sel == 0:
                print(
                    f"WARNING: empty singular slice [{s0}:{s1}] for {k} (ns={int(S.numel())}); skipping",
                    file=sys.stderr,
                )
            else:
                US_scaled = (Us * (Ss * alpha))
                patch_fro = float(torch.linalg.norm(Ss * alpha).item())
                main_tensors[f"{k}::US"] = US_scaled.detach().cpu().to(patch_dtype).contiguous()
                main_tensors[f"{k}::Vh"] = Vhs.detach().cpu().to(patch_dtype).contiguous()
                main_edited += US_scaled.numel() + Vhs.numel()
                main_norms[k] = {
                    "rank": k_sel,
                    "slice": [s0, s1],
                    "base_fro": round(base_fro, 6),
                    "full_delta_fro": round(full_delta_fro, 6),
                    "patch_fro": round(patch_fro, 6),
                    "rel_fro": round(patch_fro / base_fro, 6) if base_fro > 0 else 0.0,
                }
                if main_lora is not None:
                    main_lora[k] = _factorize_to_ba(Us, Ss, Vhs, alpha=alpha)
                del US_scaled

                for sd_i in randctrl_seeds:
                    qU, qVt = _randctrl_factors(m, n, k_sel, rc_gens[sd_i], device)
                    rc_US = qU * (Ss * alpha)
                    rc_tensors[sd_i][f"{k}::US"] = rc_US.detach().cpu().to(patch_dtype).contiguous()
                    rc_tensors[sd_i][f"{k}::Vh"] = qVt.detach().cpu().to(patch_dtype).contiguous()
                    rc_edited[sd_i] += rc_US.numel() + qVt.numel()
                    rc_norms[sd_i][k] = {
                        "rank": k_sel,
                        "slice": [s0, s1],
                        "base_fro": round(base_fro, 6),
                        "patch_fro": round(patch_fro, 6),
                        "rel_fro": round(patch_fro / base_fro, 6) if base_fro > 0 else 0.0,
                    }
                    if rc_lora[sd_i] is not None:
                        rc_lora[sd_i][k] = _factorize_to_ba(qU, Ss, qVt, alpha=alpha)
                    del qU, qVt, rc_US

        del d, U, S, Vh, Us, Ss, Vhs

    return (
        main_tensors,
        main_edited,
        main_lora,
        main_norms,
        rc_tensors,
        rc_edited,
        rc_lora,
        rc_norms,
    )


def _cmd_census(args: argparse.Namespace) -> None:
    b, r = Path(args.base), Path(args.ref)
    device = _resolve_device(args.device)
    with SafeTensorReader(b) as br, SafeTensorReader(r) as rr:
        rep = compute_census_streaming(br, rr, do_svd=args.svd, device=device, base_dir=b, ref_dir=r)
    txt = json.dumps(rep, indent=2) + "\n"
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt)
    print(txt, end="")


def _cmd_extract(args: argparse.Namespace) -> None:
    from safetensors.torch import save_file

    b, r = Path(args.base), Path(args.ref)
    device = _resolve_device(args.device)
    patch_dtype = _torch_dtype(args.patch_dtype)
    layers = _parse_layers(args.layers)
    rslice = _parse_rank_slice(args.rank_slice) if args.rank_slice else None

    if args.with_randctrl and args.complement:
        raise SystemExit("REFUSED: --with-randctrl cannot be combined with --complement")

    randctrl_seeds = [int(s.strip()) for s in args.with_randctrl.split(",") if s.strip()]

    cfg, tok = _enforce_config_and_tokenizer_gates(b, r, allow_config_mismatch=args.allow_config_mismatch)

    with SafeTensorReader(b) as br, SafeTensorReader(r) as rr:
        target_keys = _enforce_scoped_parity(br, rr, args.scope, layers, allow_partial=args.allow_partial)
        total_p = br.total_numel()
        (
            main_tensors,
            main_edited,
            main_lora,
            main_norms,
            rc_tensors,
            rc_edited,
            rc_lora,
            rc_norms,
        ) = _extract_streaming(
            base_reader=br,
            ref_reader=rr,
            target_keys=target_keys,
            rank=args.rank,
            energy_tau=args.energy_tau,
            rank_slice=rslice,
            alpha=args.alpha,
            complement=args.complement,
            patch_dtype=patch_dtype,
            device=device,
            randctrl_seeds=randctrl_seeds,
            export_lora=bool(args.export_lora),
        )

    spec = (
        f"r{args.rank}"
        if args.rank is not None
        else (f"slice{args.rank_slice}" if rslice is not None else f"tau{args.energy_tau}")
    )
    if args.complement:
        spec += "_complement"

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "base_id": str(b),
        "ref_id": str(r),
        "base_config_sha256": cfg.get("base_config_sha256", ""),
        "ref_config_sha256": cfg.get("ref_config_sha256", ""),
        "rank_spec": spec,
        "scope": args.scope,
        "layers": args.layers or "all",
        "alpha": str(args.alpha),
        "patch_dtype": args.patch_dtype,
        "is_randctrl": "false",
        "seed": "0",
        "edited_weights": str(main_edited),
        "edited_frac": f"{main_edited / total_p:.6f}" if total_p else "0",
    }
    save_file(main_tensors, str(out_p), metadata=meta)
    print(f"WROTE {out_p} ({len(main_tensors)} tensors, edited_frac={meta['edited_frac']}, spec={spec})")

    layers_list = sorted(layers) if layers is not None else None
    if args.export_lora and main_lora is not None:
        lora_dir = Path(args.export_lora)
        max_k = _write_lora_dir(
            lora_dir,
            main_lora,
            args.lora_dtype,
            metadata={
                "base_id": str(b),
                "ref_id": str(r),
                "config_check": cfg,
                "tokenizer_check": tok,
                "rank_spec": spec,
                "scope": args.scope,
                "layers": layers_list if layers_list is not None else "all",
                "alpha": args.alpha,
                "is_randctrl": False,
                "per_tensor_norms": main_norms,
            },
            layers_to_transform=layers_list,
        )
        print(f"EXPORTED LoRA {lora_dir} (r={max_k}, dtype={args.lora_dtype})")

    for sd_i in randctrl_seeds:
        rm = {
            **meta,
            "is_randctrl": "true",
            "seed": str(sd_i),
            "edited_weights": str(rc_edited[sd_i]),
            "edited_frac": f"{rc_edited[sd_i] / total_p:.6f}" if total_p else "0",
        }
        rp = out_p.with_name(f"{out_p.stem}_randctrl_s{sd_i}{out_p.suffix}")
        save_file(rc_tensors[sd_i], str(rp), metadata=rm)
        print(f"WROTE {rp} (randctrl seed={sd_i})")

        if args.export_lora and rc_lora[sd_i]:
            max_rc_k = max(int(B.shape[1]) for B, _ in rc_lora[sd_i].values())
            if max_rc_k <= _RANKCTRL_MAX_LORA_RANK:
                base_lora = Path(args.export_lora).resolve()
                rc_lora_dir = base_lora.with_name(f"{base_lora.name}_randctrl_s{sd_i}")
                _write_lora_dir(
                    rc_lora_dir,
                    rc_lora[sd_i],
                    args.lora_dtype,
                    metadata={
                        "base_id": str(b),
                        "ref_id": str(r),
                        "config_check": cfg,
                        "tokenizer_check": tok,
                        "rank_spec": spec,
                        "scope": args.scope,
                        "layers": layers_list if layers_list is not None else "all",
                        "alpha": args.alpha,
                        "is_randctrl": True,
                        "seed": sd_i,
                        "per_tensor_norms": rc_norms[sd_i],
                    },
                    layers_to_transform=layers_list,
                )
                print(f"EXPORTED randctrl LoRA {rc_lora_dir} (r={max_rc_k}, seed={sd_i})")
            else:
                print(
                    f"WARNING: skipping randctrl LoRA export for seed={sd_i} (rank={max_rc_k} > {_RANKCTRL_MAX_LORA_RANK})",
                    file=sys.stderr,
                )


def _cmd_cache_svd(args: argparse.Namespace) -> None:
    import torch
    from safetensors.torch import save_file

    b, r = Path(args.base), Path(args.ref)
    device = _resolve_device(args.device)
    basis_dtype = _torch_dtype(args.basis_dtype)
    layers = _parse_layers(args.layers)
    if args.max_rank < 1:
        raise SystemExit("REFUSED: --max-rank must be >= 1")

    cfg, tok = _enforce_config_and_tokenizer_gates(b, r, allow_config_mismatch=args.allow_config_mismatch)

    basis_dir = Path(args.output)
    basis_dir.mkdir(parents=True, exist_ok=True)
    basis_tensors: dict[str, Any] = {}
    tensor_meta: dict[str, dict[str, Any]] = {}

    with SafeTensorReader(b) as br, SafeTensorReader(r) as rr:
        target_keys = _enforce_scoped_parity(br, rr, args.scope, layers, allow_partial=args.allow_partial)
        for k in target_keys:
            bw = br.get_tensor(k, device=device, dtype=torch.float32)
            rw = rr.get_tensor(k, device=device, dtype=torch.float32)
            d = rw - bw
            base_fro = float(torch.linalg.norm(bw).item())
            delta_fro = float(torch.linalg.norm(d).item())
            shape = [int(d.shape[0]), int(d.shape[1])]
            del bw, rw

            U, S, Vh, S2_all = _fast_topk_svd(d, args.max_rank)
            rk = int(S.numel())
            Uk = U.detach().cpu().to(basis_dtype).contiguous()
            Sk = S.detach().cpu().to(torch.float32).contiguous()
            Vhk = Vh.detach().cpu().to(basis_dtype).contiguous()

            tot_e = float(S2_all.sum().item())
            cap_e = float((S * S).sum().item())
            srank = tot_e / float(S2_all[0].item()) if tot_e > 0 else 0.0

            basis_tensors[f"{k}::U"] = Uk
            basis_tensors[f"{k}::S"] = Sk
            basis_tensors[f"{k}::Vh"] = Vhk
            tensor_meta[k] = {
                "layer": _extract_layer_idx(k),
                "module": _extract_module_name(k),
                "cls": _classify_key(k),
                "shape": shape,
                "rank": rk,
                "base_fro_norm": round(base_fro, 6),
                "delta_fro_norm": round(delta_fro, 6),
                "rel_fro": round(delta_fro / base_fro, 6) if base_fro > 0 else 0.0,
                "captured_fro_norm": round(float(torch.linalg.norm(Sk).item()), 6),
                "captured_energy_frac": round(cap_e / tot_e, 6) if tot_e > 0 else 0.0,
                "stable_rank": round(srank, 6),
                "singular_values_top8": [round(float(x), 6) for x in Sk[:8].tolist()],
            }
            del d, U, S, Vh, S2_all

    save_file(
        basis_tensors,
        str(basis_dir / "svd_basis.safetensors"),
        metadata={
            "schema_version": SCHEMA_VERSION,
            "base_id": str(b),
            "ref_id": str(r),
            "max_rank": str(args.max_rank),
            "scope": args.scope,
            "basis_dtype": args.basis_dtype,
        },
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "base_id": str(b),
        "ref_id": str(r),
        "max_rank": args.max_rank,
        "scope": args.scope,
        "layers": sorted(layers) if layers is not None else "all",
        "basis_dtype": args.basis_dtype,
        "device": str(device),
        "config_check": cfg,
        "tokenizer_check": tok,
        "n_tensors": len(tensor_meta),
        "tensors": tensor_meta,
    }
    (basis_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"CACHED SVD basis -> {basis_dir} ({len(tensor_meta)} tensors, max_rank={args.max_rank}, dtype={args.basis_dtype})")


def _build_band_weight_vector(r: int, band_weights: dict[str, float] | None, device: Any):
    import torch

    if not band_weights:
        return torch.ones((r,), dtype=torch.float32, device=device)
    parsed: list[tuple[int, float, int | None, float, str]] = []
    for slice_str, w in band_weights.items():
        s, e = _parse_rank_slice(slice_str)
        e_sort = math.inf if e is None else float(e)
        parsed.append((s, e_sort, e, float(w), slice_str))
    parsed.sort(key=lambda item: (item[0], item[1]))
    prev_e_sort = -1.0
    prev_str = ""
    for s, e_sort, _, _, slice_str in parsed:
        if prev_str and s < prev_e_sort:
            raise ValueError(
                f"Overlapping band_weights slices: {prev_str!r} overlaps {slice_str!r}"
            )
        prev_e_sort = e_sort
        prev_str = slice_str

    vec = torch.zeros((r,), dtype=torch.float32, device=device)
    for s, _, e, w, _ in parsed:
        s_eff = min(s, r)
        e_eff = r if e is None else min(e, r)
        if s_eff < e_eff:
            vec[s_eff:e_eff] = w
    return vec


def _lookup_layer_module_override(
    weight_key: str,
    layer_idx: int | None,
    mod_name: str | None,
    overrides: dict[str, float] | None,
) -> float:
    if not overrides:
        return 1.0
    if weight_key in overrides:
        return float(overrides[weight_key])
    if layer_idx is not None and mod_name is not None:
        short = f"L{layer_idx}.{mod_name}"
        if short in overrides:
            return float(overrides[short])
        # Match e.g. "L0.self_attn.q_proj" or "L0.mlp.down_proj"
        sub = f"L{layer_idx}.self_attn.{mod_name}" if mod_name in ATTN_TAGS else f"L{layer_idx}.mlp.{mod_name}"
        if sub in overrides:
            return float(overrides[sub])
    return 1.0


def _compress_ba_factors(B_list: list[Any], A_list: list[Any], max_rank: int, device: Any):
    """Exact rank-bounded compression of sum_i (B_i @ A_i) via QR + small SVD."""
    import torch

    B_cat = torch.cat(B_list, dim=1)
    A_cat = torch.cat(A_list, dim=0)
    r_tot = int(B_cat.shape[1])
    if r_tot <= max_rank:
        return B_cat.contiguous(), A_cat.contiguous()

    B_dev = B_cat.to(device=device, dtype=torch.float32)
    A_dev = A_cat.to(device=device, dtype=torch.float32)
    Qb, Rb = torch.linalg.qr(B_dev, mode="reduced")
    Qa, Ra = torch.linalg.qr(A_dev.T, mode="reduced")
    core = Rb @ Ra.T
    u, s, vh = torch.linalg.svd(core, full_matrices=False)
    rk = min(max_rank, int(s.numel()))
    sqrt_s = torch.sqrt(s[:rk])
    B_new = (Qb @ (u[:, :rk] * sqrt_s.unsqueeze(0))).detach().cpu().to(torch.float32).contiguous()
    A_new = ((sqrt_s.unsqueeze(1) * vh[:rk, :]) @ Qa.T).detach().cpu().to(torch.float32).contiguous()
    return B_new, A_new


def _cmd_compile_recipe(args: argparse.Namespace) -> None:
    import torch

    device = _resolve_device(args.device)
    recipe_path = Path(args.recipe)
    recipe = json.loads(recipe_path.read_text())
    default_basis_dir = Path(args.basis_dir)
    global_alpha = float(recipe.get("global_alpha", 1.0))
    target_max_rank = int(recipe.get("max_rank", _RANKCTRL_MAX_LORA_RANK))
    if target_max_rank < 1:
        raise SystemExit(f"REFUSED: recipe max_rank must be >= 1, got {target_max_rank}")

    raw_donors = recipe.get("donors")
    donor_specs: list[dict[str, Any]]
    if raw_donors:
        donor_specs = []
        for entry in raw_donors:
            bdir = entry.get("basis_dir")
            if bdir:
                bp = Path(bdir)
                if not bp.is_absolute() and not bp.exists():
                    alt = recipe_path.parent / bp
                    if alt.exists():
                        bp = alt
            else:
                bp = default_basis_dir
            donor_specs.append({
                "basis_dir": bp,
                "weight": float(entry.get("weight", 1.0)),
                "band_weights": entry.get("band_weights", recipe.get("band_weights")),
                "layer_weights": entry.get("layer_weights", recipe.get("layer_weights", {})),
                "module_weights": entry.get("module_weights", recipe.get("module_weights", {})),
                "default_layer_weight": float(entry.get("default_layer_weight", recipe.get("default_layer_weight", 1.0))),
                "default_module_weight": float(entry.get("default_module_weight", recipe.get("default_module_weight", 1.0))),
                "layer_module_overrides": entry.get("layer_module_overrides", recipe.get("layer_module_overrides", {})),
            })
    else:
        donor_specs = [{
            "basis_dir": default_basis_dir,
            "weight": 1.0,
            "band_weights": recipe.get("band_weights"),
            "layer_weights": recipe.get("layer_weights", {}),
            "module_weights": recipe.get("module_weights", {}),
            "default_layer_weight": float(recipe.get("default_layer_weight", 1.0)),
            "default_module_weight": float(recipe.get("default_module_weight", 1.0)),
            "layer_module_overrides": recipe.get("layer_module_overrides", {}),
        }]

    readers: list[SafeTensorReader] = []
    manifests: list[dict[str, Any]] = []
    accum_ba: dict[str, tuple[list[Any], list[Any]]] = {}
    all_basis_shapes: dict[str, tuple[int, int]] = {}
    donor_base_cfg_shas: dict[str, str] = {}
    donor_summaries: list[dict[str, Any]] = []
    try:
        for dspec in donor_specs:
            bdir = dspec["basis_dir"]
            basis_file = bdir / "svd_basis.safetensors"
            manifest_file = bdir / "manifest.json"
            if not basis_file.exists():
                raise FileNotFoundError(f"Missing svd_basis.safetensors in {bdir}")
            reader = SafeTensorReader(basis_file)
            readers.append(reader)
            manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {"tensors": {}}
            manifests.append(manifest)
            base_cfg_sha = (
                manifest.get("config_check", {}).get("base_config_sha256")
                or manifest.get("base_config_sha256")
                or ""
            )
            if base_cfg_sha:
                donor_base_cfg_shas[str(bdir)] = base_cfg_sha
            donor_summaries.append({
                "basis_dir": str(bdir),
                "weight": dspec["weight"],
                "base_id": manifest.get("base_id", ""),
                "ref_id": manifest.get("ref_id", ""),
                "base_config_sha256": base_cfg_sha,
            })

            keys = sorted(k[:-3] for k in reader.keys() if k.endswith("::U"))
            mtensors = manifest.get("tensors") or {}
            for k in keys:
                if k not in all_basis_shapes:
                    sh = mtensors.get(k, {}).get("shape")
                    if sh and len(sh) == 2:
                        all_basis_shapes[k] = (int(sh[0]), int(sh[1]))
                    else:
                        u_sh = reader.shape(f"{k}::U")
                        vh_sh = reader.shape(f"{k}::Vh")
                        all_basis_shapes[k] = (int(u_sh[0]), int(vh_sh[1]))

            lw_map = dspec["layer_weights"] or {}
            mw_map = dspec["module_weights"] or {}
            ov_map = dspec["layer_module_overrides"] or {}

            for k in keys:
                lidx = _extract_layer_idx(k)
                mod = _extract_module_name(k)
                if lidx is not None:
                    lw = float(lw_map.get(f"L{lidx}", lw_map.get(str(lidx), dspec["default_layer_weight"])))
                else:
                    lw = dspec["default_layer_weight"]
                mw = float(mw_map.get(mod, dspec["default_module_weight"])) if mod else dspec["default_module_weight"]
                ow = _lookup_layer_module_override(k, lidx, mod, ov_map)
                scalar = global_alpha * dspec["weight"] * lw * mw * ow
                if scalar == 0.0:
                    continue

                S = reader.get_tensor(f"{k}::S", device=device, dtype=torch.float32)
                bvec = _build_band_weight_vector(int(S.numel()), dspec["band_weights"], device)
                s_eff = S * bvec * scalar
                if not bool((s_eff != 0).any().item()):
                    del S, bvec, s_eff
                    continue
                U = reader.get_tensor(f"{k}::U", device=device, dtype=torch.float32)
                Vh = reader.get_tensor(f"{k}::Vh", device=device, dtype=torch.float32)
                pair = _signed_factorize_to_ba(U, s_eff, Vh)
                del U, S, Vh, bvec, s_eff
                if pair is not None:
                    B_k, A_k = pair
                    entry_ba = accum_ba.setdefault(k, ([], []))
                    entry_ba[0].append(B_k)
                    entry_ba[1].append(A_k)
    finally:
        for reader in readers:
            reader.close()

    if len(set(donor_base_cfg_shas.values())) > 1:
        raise SystemExit(
            f"REFUSED: donor base_config_sha256 mismatch across bases: {json.dumps(donor_base_cfg_shas)}"
        )

    if not accum_ba:
        raise SystemExit("REFUSED: no non-zero LoRA factors to export")

    factors: dict[str, tuple[Any, Any]] = {}
    per_tensor_norms: dict[str, dict[str, Any]] = {}
    n_zero_emitted = 0
    for k in sorted(all_basis_shapes.keys()):
        if k in accum_ba:
            B_list, A_list = accum_ba[k]
            if len(B_list) == 1 and int(B_list[0].shape[1]) <= target_max_rank:
                B_f, A_f = B_list[0], A_list[0]
            else:
                B_f, A_f = _compress_ba_factors(B_list, A_list, target_max_rank, device)
            factors[k] = (B_f, A_f)
            # Fast Frobenius norm via Gram matrices without forming full (out, in)
            gB = B_f.T @ B_f
            gA = A_f @ A_f.T
            fro2 = float((gB * gA).sum().item())
            per_tensor_norms[k] = {
                "rank": int(B_f.shape[1]),
                "patch_fro": round(math.sqrt(max(fro2, 0.0)), 6),
            }
        else:
            # Emit explicit zero rank-1 factors (padded to max_k by _write_lora_dir)
            # so vLLM QKVParallelLinear / MergedColumnParallelLinear packed loaders
            # always see uniform (all_layers x target_modules) keys.
            out_f, in_f = all_basis_shapes[k]
            factors[k] = (
                torch.zeros((out_f, 1), dtype=torch.float32),
                torch.zeros((1, in_f), dtype=torch.float32),
            )
            per_tensor_norms[k] = {
                "rank": 0,
                "patch_fro": 0.0,
                "zero_emitted": True,
            }
            n_zero_emitted += 1

    lora_dir = Path(args.output)
    max_k = _write_lora_dir(
        lora_dir,
        factors,
        args.lora_dtype,
        metadata={
            "recipe_path": str(recipe_path),
            "recipe": recipe,
            "donors": donor_summaries,
            "n_zero_emitted": n_zero_emitted,
            "per_tensor_norms": per_tensor_norms,
        },
    )
    print(
        f"COMPILED recipe -> {lora_dir} ({len(factors)} tensors, {n_zero_emitted} zero-emitted, "
        f"r={max_k}, dtype={args.lora_dtype})"
    )


def _available_patch_keys(patch_reader: SafeTensorReader) -> set[str]:
    keys = set()
    for k in patch_reader.keys():
        if k.endswith("::full"):
            keys.add(k[:-6])
        elif k.endswith("::US"):
            keys.add(k[:-4])
    return keys


def _get_patch_delta(patch_reader: SafeTensorReader, base_key: str, device: Any):
    import torch

    if f"{base_key}::full" in patch_reader:
        return patch_reader.get_tensor(f"{base_key}::full", device=device, dtype=torch.float32)
    if f"{base_key}::US" in patch_reader and f"{base_key}::Vh" in patch_reader:
        us = patch_reader.get_tensor(f"{base_key}::US", device=device, dtype=torch.float32)
        vh = patch_reader.get_tensor(f"{base_key}::Vh", device=device, dtype=torch.float32)
        d = us @ vh
        del us, vh
        return d
    return None


def _copy_sidecars(base_dir: Path, out_dir: Path) -> None:
    if not base_dir.is_dir():
        return
    for name in SIDECAR_FILES:
        src = base_dir / name
        dst = out_dir / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def _stream_write_checkpoint(
    base_reader: SafeTensorReader,
    output_path: Path,
    transform_fn: Any,
    base_dir: Path,
) -> int:
    """Stream tensors shard-by-shard from base_reader, applying transform_fn(key, base_tensor)."""
    from safetensors.torch import save_file

    n_modified = 0
    if output_path.suffix == ".safetensors":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out_sd: dict[str, Any] = {}
        for k in base_reader.keys():
            bt = base_reader.get_tensor(k)
            new_t, mod = transform_fn(k, bt)
            out_sd[k] = new_t.detach().cpu().contiguous()
            if mod:
                n_modified += 1
        save_file(out_sd, str(output_path))
        return n_modified

    output_path.mkdir(parents=True, exist_ok=True)
    if base_reader.is_sharded:
        smap = base_reader.shard_key_map()
        weight_map: dict[str, str] = {}
        total_bytes = 0
        for shard_path, skeys in sorted(smap.items(), key=lambda x: x[0].name):
            out_sd = {}
            for k in skeys:
                bt = base_reader.get_tensor(k)
                new_t, mod = transform_fn(k, bt)
                t_cpu = new_t.detach().cpu().contiguous()
                out_sd[k] = t_cpu
                weight_map[k] = shard_path.name
                total_bytes += t_cpu.numel() * t_cpu.element_size()
                if mod:
                    n_modified += 1
            save_file(out_sd, str(output_path / shard_path.name))
            out_sd.clear()
        idx_obj = {
            "metadata": {**base_reader.index_metadata, "total_size": total_bytes},
            "weight_map": weight_map,
        }
        (output_path / "model.safetensors.index.json").write_text(json.dumps(idx_obj, indent=2) + "\n")
    else:
        out_sd = {}
        for k in base_reader.keys():
            bt = base_reader.get_tensor(k)
            new_t, mod = transform_fn(k, bt)
            out_sd[k] = new_t.detach().cpu().contiguous()
            if mod:
                n_modified += 1
        save_file(out_sd, str(output_path / "model.safetensors"))
    _copy_sidecars(base_dir, output_path)
    return n_modified


def _check_patch_base_config_sha(
    base_dir: Path,
    patch_readers: list[SafeTensorReader],
    allow_config_mismatch: bool,
) -> None:
    cfg_p = base_dir / "config.json"
    if not base_dir.is_dir() or not cfg_p.exists():
        return
    base_sha = _sha256_file(cfg_p)
    mismatches: dict[str, list[str]] = {}
    for pr in patch_readers:
        psha = pr.metadata().get("base_config_sha256", "")
        if psha and psha != base_sha and not base_sha.startswith(psha):
            mismatches[str(pr.root)] = [base_sha, psha]
    if mismatches:
        msg = f"patch base_config_sha256 mismatch: {json.dumps(mismatches)}"
        if not allow_config_mismatch:
            raise SystemExit(f"REFUSED: {msg} (pass --allow-config-mismatch to override)")
        print(f"WARNING: --allow-config-mismatch overriding {msg}", file=sys.stderr)


def _cmd_apply(args: argparse.Namespace) -> None:
    import torch

    device = _resolve_device(args.device)
    out_dtype = _torch_dtype(args.out_dtype) if args.out_dtype else None
    base_p = Path(args.base)
    out_p = Path(args.output)
    with SafeTensorReader(base_p) as br, SafeTensorReader(args.patch) as pr:
        _check_patch_base_config_sha(base_p, [pr], allow_config_mismatch=args.allow_config_mismatch)
        pkeys = _available_patch_keys(pr)

        def transform(k: str, bt: Any):
            if k not in pkeys:
                if out_dtype is not None and bt.dtype != out_dtype:
                    return bt.to(out_dtype).contiguous(), False
                return bt, False
            d = _get_patch_delta(pr, k, device)
            if d is None:
                if out_dtype is not None and bt.dtype != out_dtype:
                    return bt.to(out_dtype).contiguous(), False
                return bt, False
            target_dtype = out_dtype if out_dtype is not None else bt.dtype
            bw = bt.to(device=device, dtype=torch.float32) if device.type != "cpu" else bt.float()
            res = (bw + args.alpha * d).to(target_dtype).cpu().contiguous()
            del bw, d
            return res, True

        n_mod = _stream_write_checkpoint(br, out_p, transform, base_p)
    print(f"APPLIED {n_mod} deltas (alpha={args.alpha}, out_dtype={args.out_dtype or 'preserve'}) -> {out_p}")


def _resolve_ties_single_key(stacked_tensors: list[Any], density: float = 0.5):
    import torch

    pruned = []
    for t in stacked_tensors:
        if 0.0 < density < 1.0:
            flat = t.abs().reshape(-1)
            n = int(flat.numel())
            if n > 0:
                k_idx = max(1, min(n, int(round((1.0 - density) * n))))
                thresh = torch.kthvalue(flat, k_idx).values
                t = torch.where(t.abs() >= thresh, t, torch.zeros_like(t))
        pruned.append(t)
    S = torch.stack(pruned, dim=0)
    elected = torch.sign(S.sum(dim=0))
    mask = torch.sign(S) == elected.unsqueeze(0)
    denom = mask.sum(dim=0).clamp(min=1)
    return (S * mask).sum(dim=0) / denom


def _cmd_compose(args: argparse.Namespace) -> None:
    import torch

    device = _resolve_device(args.device)
    out_dtype = _torch_dtype(args.out_dtype) if args.out_dtype else None
    base_p = Path(args.base)
    out_p = Path(args.output)
    ws = [float(x) for x in args.weights.split(",")] if args.weights else [1.0] * len(args.patches)
    if len(ws) != len(args.patches):
        raise SystemExit("REFUSED: weights count must match patches count")

    readers = [SafeTensorReader(p) for p in args.patches]
    try:
        _check_patch_base_config_sha(base_p, readers, allow_config_mismatch=args.allow_config_mismatch)
        patch_key_sets = [_available_patch_keys(r) for r in readers]
        all_patch_keys = set().union(*patch_key_sets) if patch_key_sets else set()
        dare_gen = torch.Generator(device="cpu").manual_seed(args.seed)

        with SafeTensorReader(base_p) as br:
            def transform(k: str, bt: Any):
                if k not in all_patch_keys:
                    if out_dtype is not None and bt.dtype != out_dtype:
                        return bt.to(out_dtype).contiguous(), False
                    return bt, False
                if args.op == "add":
                    acc = None
                    for r, pkset, w in zip(readers, patch_key_sets, ws):
                        if k not in pkset:
                            continue
                        d = _get_patch_delta(r, k, device)
                        if d is not None:
                            acc = w * d if acc is None else acc + w * d
                            del d
                    merged = acc
                elif args.op == "ties":
                    ts = []
                    for r, pkset, w in zip(readers, patch_key_sets, ws):
                        if k not in pkset:
                            continue
                        d = _get_patch_delta(r, k, device)
                        if d is not None:
                            ts.append(d * w)
                    merged = _resolve_ties_single_key(ts, density=args.density) if ts else None
                    del ts
                elif args.op == "dare":
                    acc = None
                    for r, pkset, w in zip(readers, patch_key_sets, ws):
                        if k not in pkset:
                            continue
                        d = _get_patch_delta(r, k, device)
                        if d is not None:
                            keep = (torch.rand(d.shape, generator=dare_gen) >= args.drop_p).float() / (1.0 - args.drop_p)
                            if device.type != "cpu":
                                keep = keep.to(device)
                            td = d * keep * w
                            acc = td if acc is None else acc + td
                            del d, keep, td
                    merged = acc
                else:
                    raise SystemExit(f"Unsupported op: {args.op}")

                if merged is None:
                    if out_dtype is not None and bt.dtype != out_dtype:
                        return bt.to(out_dtype).contiguous(), False
                    return bt, False
                target_dtype = out_dtype if out_dtype is not None else bt.dtype
                bw = bt.to(device=device, dtype=torch.float32) if device.type != "cpu" else bt.float()
                res = (bw + merged).to(target_dtype).cpu().contiguous()
                del bw, merged
                return res, True

            n_mod = _stream_write_checkpoint(br, out_p, transform, base_p)
    finally:
        for r in readers:
            r.close()

    print(
        f"COMPOSED {len(args.patches)} patches via op={args.op} ({n_mod} tensors, "
        f"out_dtype={args.out_dtype or 'preserve'}) -> {out_p}"
    )


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _cmd_audit(args: argparse.Namespace) -> None:
    def stats(path: str) -> dict[str, Any]:
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        n = len(rows)
        hm = sum(1 for r in rows if r.get("hit_max_tokens"))
        he = sum(1 for r in rows if r.get("hit_eos"))
        lp = sum(1 for r in rows if r.get("is_looping"))
        over = sum(1 for r in rows if (r.get("prompt_len", 0) + r.get("gen_tokens", 0)) > args.max_ctx)
        gen_toks = sorted(float(r.get("gen_tokens", 0)) for r in rows)
        return {
            "n": n,
            "hit_eos": he,
            "hit_eos_rate": round(he / n, 4) if n else 0.0,
            "hit_max": hm,
            "hit_max_rate": round(hm / n, 4) if n else 0.0,
            "looping": lp,
            "looping_rate": round(lp / n, 4) if n else 0.0,
            "ctx_overruns": over,
            "median_gen_tokens": round(_percentile(gen_toks, 0.5), 1),
            "p90_gen_tokens": round(_percentile(gen_toks, 0.9), 1),
        }

    cur = stats(args.gen)
    rep: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "gen": cur, "warnings": []}
    if cur["ctx_overruns"]:
        rep["warnings"].append(f"CTX_OVERRUN: {cur['ctx_overruns']} rows exceed max_ctx={args.max_ctx}")
    if args.baseline:
        base = stats(args.baseline)
        rep["baseline"] = base
        jump_pp = (cur["hit_max_rate"] - base["hit_max_rate"]) * 100.0
        rep["hit_max_jump_pp"] = round(jump_pp, 2)
        if jump_pp > 15.0:
            rep["warnings"].append(f"TRUNCATION_SPIKE: hit_max jumped +{jump_pp:.1f} pp vs baseline")
    print(json.dumps(rep, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="wsp-patch")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("census", help="Streaming parity + displacement + SVD energy band census")
    pc.add_argument("base")
    pc.add_argument("ref")
    pc.add_argument("--svd", action="store_true")
    pc.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    pc.add_argument("-o", "--output")
    pc.set_defaults(fn=_cmd_census)

    pe = sub.add_parser("extract", help="Extract low-rank, band-sliced, or complement weight delta")
    pe.add_argument("base")
    pe.add_argument("ref")
    g = pe.add_mutually_exclusive_group(required=True)
    g.add_argument("--rank", type=int)
    g.add_argument("--energy-tau", type=float)
    g.add_argument("--rank-slice", type=str)
    pe.add_argument("--scope", choices=("all", "attn", "mlp"), default="all")
    pe.add_argument("--layers", type=str, default=None, help="Comma/range list, e.g. 0,1,5-10")
    pe.add_argument("--alpha", type=float, default=1.0)
    pe.add_argument("--complement", action="store_true")
    pe.add_argument("--with-randctrl", type=str, default="")
    pe.add_argument("--export-lora", type=str, default=None)
    pe.add_argument("--lora-dtype", choices=DTYPE_NAMES, default="bf16")
    pe.add_argument("--patch-dtype", choices=DTYPE_NAMES, default="fp32")
    pe.add_argument("--allow-config-mismatch", action="store_true")
    pe.add_argument("--allow-partial", action="store_true")
    pe.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    pe.add_argument("-o", "--output", required=True)
    pe.set_defaults(fn=_cmd_extract)

    ps = sub.add_parser("cache-svd", help="Cache top-R singular triplets for fast recipe compilation")
    ps.add_argument("base")
    ps.add_argument("ref")
    ps.add_argument("--max-rank", type=int, default=64)
    ps.add_argument("--scope", choices=("all", "attn", "mlp"), default="all")
    ps.add_argument("--layers", type=str, default=None)
    ps.add_argument("--basis-dtype", choices=DTYPE_NAMES, default="fp32")
    ps.add_argument("--allow-config-mismatch", action="store_true")
    ps.add_argument("--allow-partial", action="store_true")
    ps.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ps.add_argument("-o", "--output", required=True)
    ps.set_defaults(fn=_cmd_cache_svd)

    pr = sub.add_parser("compile-recipe", help="Compile OpenEvolve recipe.json from cached SVD basis into LoRA")
    pr.add_argument("basis_dir")
    pr.add_argument("recipe")
    pr.add_argument("-o", "--output", required=True)
    pr.add_argument("--lora-dtype", choices=DTYPE_NAMES, default="bf16")
    pr.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    pr.set_defaults(fn=_cmd_compile_recipe)

    pa = sub.add_parser("apply", help="Stream-apply a patch onto base checkpoint")
    pa.add_argument("base")
    pa.add_argument("patch")
    pa.add_argument("--alpha", type=float, default=1.0)
    pa.add_argument("--out-dtype", choices=DTYPE_NAMES, default=None)
    pa.add_argument("--allow-config-mismatch", action="store_true")
    pa.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    pa.add_argument("-o", "--output", required=True)
    pa.set_defaults(fn=_cmd_apply)

    pm = sub.add_parser("compose", help="Stream-compose multiple patches onto base checkpoint")
    pm.add_argument("base")
    pm.add_argument("patches", nargs="+")
    pm.add_argument("--op", choices=("add", "ties", "dare"), default="add")
    pm.add_argument("--weights", type=str, default="")
    pm.add_argument("--density", type=float, default=0.5)
    pm.add_argument("--drop-p", type=float, default=0.2)
    pm.add_argument("--seed", type=int, default=3407)
    pm.add_argument("--out-dtype", choices=DTYPE_NAMES, default=None)
    pm.add_argument("--allow-config-mismatch", action="store_true")
    pm.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    pm.add_argument("-o", "--output", required=True)
    pm.set_defaults(fn=_cmd_compose)

    pu = sub.add_parser("audit", help="Audit generation JSONL for truncation, EOS, looping, and length")
    pu.add_argument("gen")
    pu.add_argument("--baseline")
    pu.add_argument("--max-ctx", type=int, default=4096)
    pu.set_defaults(fn=_cmd_audit)

    args = ap.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
