#!/usr/bin/env python3
"""wsp-patch — minimal reusable CLI for inspecting, extracting, composing, and
auditing low-rank weight-space deltas between matched base and RL checkpoints.

Deps: torch, safetensors, stdlib only.

Subcommands:
  census  <base_dir> <ref_dir> [--svd] [-o census.json]
  extract <base_dir> <ref_dir> (--rank R | --energy-tau T | --rank-slice S:E)
          [--scope all|attn|mlp] [--alpha A] [--complement]
          [--with-randctrl 3407,42,1337] [--force] -o patch.safetensors
  apply   <base_dir> <patch.safetensors> [--alpha A] -o <out_dir>
  compose <base_dir> <p1> <p2> ... [--op add|ties|dare] [--weights w1,w2] -o <out_dir>
  audit   <gen.jsonl> [--baseline base.jsonl] [--max-ctx 4096]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ATTN_TAGS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TAGS = ("gate_proj", "up_proj", "down_proj")
PROJ_TAGS = ATTN_TAGS + MLP_TAGS
SCHEMA_VERSION = "1.0"
CONFIG_KEYS = ("max_position_embeddings", "rope_theta", "rope_scaling",
               "vocab_size", "bos_token_id", "eos_token_id", "hidden_size",
               "num_hidden_layers")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_safetensors_cpu(model_dir: str | Path) -> dict[str, Any]:
    """Load all tensors from a single or sharded safetensors directory onto CPU."""
    from safetensors.torch import load_file
    p = Path(model_dir)
    if p.is_file() and p.suffix == ".safetensors":
        return dict(load_file(str(p), device="cpu"))
    idx = p / "model.safetensors.index.json"
    if idx.exists():
        wmap = json.loads(idx.read_text())["weight_map"]
        sd: dict[str, Any] = {}
        for shard in sorted(set(wmap.values())):
            sd.update(load_file(str(p / shard), device="cpu"))
        return sd
    single = p / "model.safetensors"
    if single.exists():
        return dict(load_file(str(single), device="cpu"))
    raise FileNotFoundError(f"No safetensors found in {model_dir}")


def _config_check(base_dir: Path, ref_dir: Path) -> dict[str, Any]:
    """Fail-loud architectural parity check (blocks YaRN / template / vocab confounds)."""
    bc, rc = base_dir / "config.json", ref_dir / "config.json"
    if not (bc.exists() and rc.exists()):
        return {"checked": False, "mismatches": [], "base_config_sha256": ""}
    bcfg, rcfg = json.loads(bc.read_text()), json.loads(rc.read_text())
    mism = {k: (bcfg.get(k), rcfg.get(k)) for k in CONFIG_KEYS if bcfg.get(k) != rcfg.get(k)}
    return {
        "checked": True,
        "mismatches": mism,
        "base_config_sha256": _sha256_file(bc)[:16],
        "ref_config_sha256": _sha256_file(rc)[:16],
    }


def _classify_key(k: str) -> str:
    if "embed_tokens" in k:
        return "embed"
    if "lm_head" in k:
        return "lm_head"
    if "norm" in k.lower():
        return "norm"
    if any(t in k for t in ATTN_TAGS) and k.endswith(".weight"):
        return "attn"
    if any(t in k for t in MLP_TAGS) and k.endswith(".weight"):
        return "mlp"
    return "other"


def _scope_match(k: str, scope: str) -> bool:
    cls = _classify_key(k)
    if scope == "all":
        return cls in ("attn", "mlp")
    return cls == scope


def compute_census(base_sd: dict, ref_sd: dict, do_svd: bool = True,
                   base_dir: Path | None = None, ref_dir: Path | None = None) -> dict[str, Any]:
    import torch
    groups: dict[str, list[float]] = {"proj2d": [], "attn": [], "mlp": [],
                                      "embed": [], "lm_head": [], "norm": []}
    srank, t1, t2, t8, t16 = [], [], [], [], []
    per_layer: dict[str, list[float]] = {}
    for k in sorted(set(base_sd) & set(ref_sd)):
        bw, rw = base_sd[k], ref_sd[k]
        if bw.shape != rw.shape:
            continue
        cls = _classify_key(k)
        if cls == "other":
            continue
        d = (rw.float() - bw.float())
        bn = float(torch.linalg.norm(bw.float()).item())
        dn = float(torch.linalg.norm(d).item())
        rel = dn / bn if bn > 0 else 0.0
        if cls in ("attn", "mlp"):
            if bw.ndim != 2:
                continue
            groups["proj2d"].append(rel)
            groups[cls].append(rel)
            m = re.search(r"layers\.(\d+)\.", k)
            if m:
                per_layer.setdefault(f"L{m.group(1)}", []).append(rel)
            if do_svd and dn > 0:
                S = torch.linalg.svdvals(d)
                S2 = S * S
                tot = float(S2.sum().item())
                if tot > 0:
                    srank.append(tot / float(S2[0].item()))
                    t1.append(float(S2[:1].sum().item() / tot))
                    t2.append(float(S2[:2].sum().item() / tot))
                    t8.append(float(S2[:8].sum().item() / tot))
                    t16.append(float(S2[:16].sum().item() / tot))
        elif cls in groups:
            groups[cls].append(rel)

    mean = lambda xs: round(sum(xs) / len(xs), 6) if xs else 0.0
    mrf = mean(groups["proj2d"])
    readiness = "low<0.5%" if mrf < 0.005 else ("untested_0.5_5%" if mrf < 0.05 else "danger>5%_basis_rotation_risk")
    cfg = _config_check(base_dir, ref_dir) if (base_dir and ref_dir) else {"checked": False, "mismatches": {}}
    return {
        "schema_version": SCHEMA_VERSION,
        "config_check": cfg,
        "n_proj2d": len(groups["proj2d"]),
        "mean_rel_fro": mrf,
        "max_rel_fro": round(max(groups["proj2d"]), 6) if groups["proj2d"] else 0.0,
        "attn_mean_rel_fro": mean(groups["attn"]),
        "mlp_mean_rel_fro": mean(groups["mlp"]),
        "embed_mean_rel_fro": mean(groups["embed"]),
        "lm_head_mean_rel_fro": mean(groups["lm_head"]),
        "norm_mean_rel_fro": mean(groups["norm"]),
        "norm_max_rel_fro": round(max(groups["norm"]), 6) if groups["norm"] else 0.0,
        "mean_stable_rank": mean(srank),
        "mean_top1_energy": mean(t1),
        "mean_top2_energy": mean(t2),
        "mean_top8_energy": mean(t8),
        "mean_top16_energy": mean(t16),
        "readiness": readiness,
        "per_layer_mean_rel_fro": {lk: mean(vs) for lk, vs in sorted(per_layer.items(), key=lambda x: int(x[0][1:]))},
    }


def _select_band(S: Any, rank: int | None, energy_tau: float | None, rank_slice: tuple[int, int] | None) -> tuple[int, int]:
    import torch
    ns = int(S.numel())
    if rank is not None:
        if rank < 1 or rank > ns:
            raise ValueError(f"Requested rank {rank} outside [1, {ns}]")
        return 0, rank
    if rank_slice is not None:
        s, e = rank_slice
        if s < 0 or e <= s or e > ns:
            raise ValueError(f"Requested rank_slice {s}:{e} outside [0, {ns}]")
        return s, e
    assert energy_tau is not None
    if not (0.0 < energy_tau <= 1.0):
        raise ValueError(f"energy_tau must be in (0, 1], got {energy_tau}")
    S2 = S * S
    cum = torch.cumsum(S2, dim=0) / S2.sum()
    idx = int(torch.searchsorted(cum, energy_tau).item()) + 1
    return 0, min(idx, ns)


def _extract_patch_tensors(base_sd: dict, ref_sd: dict, scope: str, rank: int | None,
                           energy_tau: float | None, rank_slice: tuple[int, int] | None,
                           complement: bool, is_randctrl: bool, seed: int) -> tuple[dict, int]:
    import torch
    out: dict[str, Any] = {}
    edited = 0
    gen = torch.Generator().manual_seed(seed)
    for k in sorted(set(base_sd) & set(ref_sd)):
        if not _scope_match(k, scope) or base_sd[k].ndim != 2:
            continue
        d = ref_sd[k].float() - base_sd[k].float()
        U, S, Vh = torch.linalg.svd(d, full_matrices=False)
        s0, s1 = _select_band(S, rank, energy_tau, rank_slice)
        Us, Ss, Vhs = U[:, s0:s1], S[s0:s1], Vh[s0:s1, :]
        if is_randctrl:
            if complement:
                raise ValueError("--complement cannot be combined with random control")
            qU, _ = torch.linalg.qr(torch.randn(Us.shape, generator=gen, dtype=torch.float32), mode="reduced")
            qV, _ = torch.linalg.qr(torch.randn((Vhs.shape[1], Vhs.shape[0]), generator=gen, dtype=torch.float32), mode="reduced")
            Us, Vhs = qU, qV.T
        if complement:
            if is_randctrl:
                raise ValueError("--complement invalid for randctrl")
            recon = d - (Us * Ss) @ Vhs
            out[f"{k}::full"] = recon.to(torch.bfloat16).contiguous()
            edited += d.numel()
        else:
            # Slices/transposes of SVD factors (incl. randctrl qV.T) are
            # non-contiguous views; pack before safetensors save_file().
            out[f"{k}::US"] = (Us * Ss).to(torch.bfloat16).contiguous()
            out[f"{k}::Vh"] = Vhs.to(torch.bfloat16).contiguous()
            edited += Us.numel() + Vhs.numel()
    return out, edited


def _reconstruct_deltas(patch_sd: dict) -> dict[str, Any]:
    deltas: dict[str, Any] = {}
    for k in patch_sd:
        if k.endswith("::full"):
            deltas[k[:-6]] = patch_sd[k].float()
        elif k.endswith("::US"):
            base_k = k[:-4]
            deltas[base_k] = patch_sd[k].float() @ patch_sd[f"{base_k}::Vh"].float()
    return deltas


def _resolve_ties(deltas_list: list[dict], weights: list[float], density: float = 0.5) -> dict[str, Any]:
    import torch
    out = {}
    for k in set().union(*[d.keys() for d in deltas_list]):
        stacked, ws = [], []
        for d, w in zip(deltas_list, weights):
            if k in d:
                t = d[k] * w
                flat = t.abs().reshape(-1)
                if 0 < density < 1:
                    thresh = torch.quantile(flat, 1.0 - density)
                    t = torch.where(t.abs() >= thresh, t, torch.zeros_like(t))
                stacked.append(t)
                ws.append(w)
        if not stacked:
            continue
        S = torch.stack(stacked, dim=0)
        elected = torch.sign(S.sum(dim=0))
        mask = torch.sign(S) == elected.unsqueeze(0)
        denom = mask.sum(dim=0).clamp(min=1)
        out[k] = (S * mask).sum(dim=0) / denom
    return out


def _cmd_census(args: argparse.Namespace) -> None:
    b, r = Path(args.base), Path(args.ref)
    rep = compute_census(load_safetensors_cpu(b), load_safetensors_cpu(r), do_svd=args.svd, base_dir=b, ref_dir=r)
    txt = json.dumps(rep, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(txt)
    print(txt, end="")


def _cmd_extract(args: argparse.Namespace) -> None:
    from safetensors.torch import save_file
    b, r = Path(args.base), Path(args.ref)
    cfg = _config_check(b, r)
    if cfg["checked"] and cfg["mismatches"] and not args.force:
        raise SystemExit(f"REFUSED: config mismatch {cfg['mismatches']} (pass --force to override)")
    bsd, rsd = load_safetensors_cpu(b), load_safetensors_cpu(r)
    cen = compute_census(bsd, rsd, do_svd=True, base_dir=b, ref_dir=r)
    if cen["mean_rel_fro"] > 0.05 and not args.force:
        raise SystemExit(f"REFUSED: mean_rel_fro={cen['mean_rel_fro']} > 0.05 (basis-rotation collapse risk; pass --force)")
    if cen["mean_rel_fro"] > 0.02:
        print(f"WARNING: mean_rel_fro={cen['mean_rel_fro']} > 0.02 (high shift)", file=sys.stderr)
    rslice = tuple(int(x) for x in args.rank_slice.split(":")) if args.rank_slice else None
    spec = f"r{args.rank}" if args.rank else (f"slice{args.rank_slice}" if rslice else f"tau{args.energy_tau}")
    if args.complement:
        spec += "_complement"
    total_p = sum(t.numel() for t in bsd.values())
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tensors, edited = _extract_patch_tensors(bsd, rsd, args.scope, args.rank, args.energy_tau, rslice, args.complement, False, args.seed)
    meta = {
        "schema_version": SCHEMA_VERSION, "base_id": str(b), "ref_id": str(r),
        "base_config_sha256": cfg.get("base_config_sha256", ""),
        "rank_spec": spec, "scope": args.scope, "alpha_default": str(args.alpha),
        "is_randctrl": "false", "seed": str(args.seed),
        "edited_weights": str(edited), "edited_frac": f"{edited / total_p:.6f}" if total_p else "0",
        "mean_rel_fro": str(cen["mean_rel_fro"]), "embed_rel_fro": str(cen["embed_mean_rel_fro"]),
        "norm_rel_fro": str(cen["norm_mean_rel_fro"]), "mean_stable_rank": str(cen["mean_stable_rank"]),
    }
    save_file(tensors, str(out_p), metadata=meta)
    print(f"WROTE {out_p} ({len(tensors)} tensors, edited_frac={meta['edited_frac']}, readiness={cen['readiness']})")
    if args.with_randctrl:
        for sd_str in args.with_randctrl.split(","):
            sd_i = int(sd_str.strip())
            rt, re_w = _extract_patch_tensors(bsd, rsd, args.scope, args.rank, args.energy_tau, rslice, False, True, sd_i)
            rm = {**meta, "is_randctrl": "true", "seed": str(sd_i), "edited_weights": str(re_w)}
            rp = out_p.with_name(f"{out_p.stem}_randctrl_s{sd_i}{out_p.suffix}")
            save_file(rt, str(rp), metadata=rm)
            print(f"WROTE {rp} (randctrl seed={sd_i})")


def _cmd_apply(args: argparse.Namespace) -> None:
    from safetensors.torch import save_file
    bsd = load_safetensors_cpu(args.base)
    psd = load_safetensors_cpu(args.patch)
    deltas = _reconstruct_deltas(psd)
    for k, d in deltas.items():
        if k in bsd:
            bsd[k] = (bsd[k].float() + args.alpha * d).to(bsd[k].dtype)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in bsd.items()}, str(out_p))
    print(f"APPLIED {len(deltas)} deltas (alpha={args.alpha}) -> {out_p}")


def _cmd_compose(args: argparse.Namespace) -> None:
    import torch
    from safetensors.torch import save_file
    bsd = load_safetensors_cpu(args.base)
    dlist = [_reconstruct_deltas(load_safetensors_cpu(p)) for p in args.patches]
    ws = [float(x) for x in args.weights.split(",")] if args.weights else [1.0] * len(dlist)
    if len(ws) != len(dlist):
        raise SystemExit("weights count must match patches count")
    if args.op == "add":
        merged: dict[str, Any] = {}
        for d, w in zip(dlist, ws):
            for k, t in d.items():
                merged[k] = merged[k] + w * t if k in merged else w * t
    elif args.op == "ties":
        merged = _resolve_ties(dlist, ws, density=args.density)
    elif args.op == "dare":
        gen = torch.Generator().manual_seed(args.seed)
        merged = {}
        for d, w in zip(dlist, ws):
            for k, t in d.items():
                keep = (torch.rand(t.shape, generator=gen) >= args.drop_p).float() / (1.0 - args.drop_p)
                td = t * keep * w
                merged[k] = merged[k] + td if k in merged else td
    else:
        raise SystemExit(f"Unsupported op: {args.op}")
    for k, d in merged.items():
        if k in bsd:
            bsd[k] = (bsd[k].float() + d).to(bsd[k].dtype)
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in bsd.items()}, str(out_p))
    print(f"COMPOSED {len(dlist)} patches via op={args.op} ({len(merged)} keys) -> {out_p}")


def _cmd_audit(args: argparse.Namespace) -> None:
    def stats(path: str) -> dict[str, Any]:
        rows = [json.loads(l) for l in open(path) if l.strip()]
        n = len(rows)
        hm = sum(1 for r in rows if r.get("hit_max_tokens"))
        he = sum(1 for r in rows if r.get("hit_eos"))
        lp = sum(1 for r in rows if r.get("is_looping"))
        over = sum(1 for r in rows if (r.get("prompt_len", 0) + r.get("gen_tokens", 0)) > args.max_ctx)
        return {"n": n, "hit_eos": he, "hit_max": hm, "hit_max_rate": round(hm / n, 4) if n else 0.0,
                "looping": lp, "ctx_overruns": over}
    cur = stats(args.gen)
    rep: dict[str, Any] = {"gen": cur, "warnings": []}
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

    pc = sub.add_parser("census")
    pc.add_argument("base"); pc.add_argument("ref")
    pc.add_argument("--svd", action="store_true"); pc.add_argument("-o", "--output")
    pc.set_defaults(fn=_cmd_census)

    pe = sub.add_parser("extract")
    pe.add_argument("base"); pe.add_argument("ref")
    g = pe.add_mutually_exclusive_group(required=True)
    g.add_argument("--rank", type=int); g.add_argument("--energy-tau", type=float)
    g.add_argument("--rank-slice", type=str)
    pe.add_argument("--scope", choices=("all", "attn", "mlp"), default="all")
    pe.add_argument("--alpha", type=float, default=1.0)
    pe.add_argument("--complement", action="store_true")
    pe.add_argument("--with-randctrl", type=str, default="")
    pe.add_argument("--seed", type=int, default=3407)
    pe.add_argument("--force", action="store_true")
    pe.add_argument("-o", "--output", required=True)
    pe.set_defaults(fn=_cmd_extract)

    pa = sub.add_parser("apply")
    pa.add_argument("base"); pa.add_argument("patch")
    pa.add_argument("--alpha", type=float, default=1.0)
    pa.add_argument("-o", "--output", required=True)
    pa.set_defaults(fn=_cmd_apply)

    pm = sub.add_parser("compose")
    pm.add_argument("base"); pm.add_argument("patches", nargs="+")
    pm.add_argument("--op", choices=("add", "ties", "dare"), default="add")
    pm.add_argument("--weights", type=str, default="")
    pm.add_argument("--density", type=float, default=0.5)
    pm.add_argument("--drop-p", type=float, default=0.2)
    pm.add_argument("--seed", type=int, default=3407)
    pm.add_argument("-o", "--output", required=True)
    pm.set_defaults(fn=_cmd_compose)

    pu = sub.add_parser("audit")
    pu.add_argument("gen"); pu.add_argument("--baseline")
    pu.add_argument("--max-ctx", type=int, default=4096)
    pu.set_defaults(fn=_cmd_audit)

    args = ap.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
