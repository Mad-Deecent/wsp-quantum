"""DeepScaleR alpha/rank anomaly probe (Critique E follow-up, TM check-in #13).

Question: DeepScaleR-1.5B has a 3.57x smaller relative shift (0.00098 vs
Nemotron-ProRL 0.00350) and the highest Top-2 energy (18.3%), yet the
Rank-2 graft at alpha=1.5 gave only 34.9% (37/106) on xbench vs 43.4%
(46/106) for the full reference. Is the under-transfer an UNDER-SCALED
alpha (alpha ~ 1/||dW|| would imply 1.5 x 3.57 ~ 5.4) or is the signal
DISTRIBUTED at higher rank (r=4-8)?

6 arms on xbench (N=106, /data/stage4a_xbench.jsonl), max_tok=4096,
batch=16 (~4-5 min/arm):
  deepscaler_r2_a2.0 / r2_a3.0 / r2_a4.0 / r2_a5.5   (under-scaling axis)
  deepscaler_r4_a1.5 / r8_a1.5                       (distributed-rank axis)

Paired exact McNemar vs the three banked xbench records:
  base              /work/stage4a/xbench_base_deepseek_1.5b.jsonl        (35/106, 33.0%)
  ref_deepscaler    /work/stage5a/xbench_ref_deepscaler_1.5b.jsonl       (46/106, 43.4%)
  deepscaler_r2_a1.5 /work/stage5a/xbench_deepscaler_r2_a1.5.jsonl       (37/106, 34.9%)

HARNESS DISCIPLINE:
- stage5a_worker.py imported VERBATIM (same prompts, scorer, left-padding
  slicing at prompt_len, loop metrics, exact McNemar) -> S5A.OUT_DIR
  overridden to /work/deepscaler_probe so stage5a/ outputs are untouched.
- SVD computed IN-MEMORY at max_rank=8 (one pass covers all arms; SVD
  truncation is nested). /work/patches/deepscaler_r{1,2}.safetensors are
  NEVER written; sha256 recorded before/after and verified unchanged.
- Loud rank guard before apply (no silent truncation, stage7-worker style).
- Per-arm JSONL (per-batch fsync inside stage5a evaluate_set) + summary
  rewritten atomically (tmp + fsync + os.replace + dir fsync) after every
  arm -> a deadline kill loses <=1 in-flight arm; partial sweep is valid.
"""
import gc
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import stage5a_worker as S5A  # verbatim harness: prompts/scorer/padding/McNemar

S5A.OUT_DIR = "/work/deepscaler_probe"  # redirect ALL evaluate_set writes; stage5a/ untouched
PROBE_DIR = S5A.OUT_DIR

XBENCH_DATA = "/data/stage4a_xbench.jsonl"
BASELINE_PATHS = {
    "base": "/work/stage4a/xbench_base_deepseek_1.5b.jsonl",
    "ref_deepscaler": "/work/stage5a/xbench_ref_deepscaler_1.5b.jsonl",
    "deepscaler_r2_a1.5": "/work/stage5a/xbench_deepscaler_r2_a1.5.jsonl",
}
EXPECTED_N = 106
MAX_SVD_RANK = 8
PATCH_FILES = [
    "/work/patches/deepscaler_r1.safetensors",
    "/work/patches/deepscaler_r2.safetensors",
]

# (arm_name, rank, alpha)
ARMS = [
    ("deepscaler_r2_a2.0", 2, 2.0),
    ("deepscaler_r2_a3.0", 2, 3.0),
    ("deepscaler_r2_a4.0", 2, 4.0),
    ("deepscaler_r2_a5.5", 2, 5.5),
    ("deepscaler_r4_a1.5", 4, 1.5),
    ("deepscaler_r8_a1.5", 8, 1.5),
]

ALL_SUFS = [
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
    "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias",
    "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
]


def sha16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_jsonl(path: str) -> list:
    return [json.loads(l) for l in open(path) if l.strip()]


def compute_svd_inmemory(base_cache: dict, ref_dir: str, max_rank: int):
    """Same math as S5A.compute_svd_and_export but WITHOUT patch export."""
    import torch

    ref = S5A.load_safetensors(ref_dir)
    svds = {}
    rels, t2s = [], []
    for li in range(28):
        for suf in ALL_SUFS:
            k = f"model.layers.{li}.{suf}"
            if k not in base_cache or k not in ref:
                continue
            w0 = base_cache[k].float().to("cuda")
            wr = ref[k].float().to("cuda")
            delta = wr - w0
            bn = float(torch.linalg.norm(w0).item())
            dn = float(torch.linalg.norm(delta).item())
            if bn > 0:
                rels.append(dn / bn)
            if w0.ndim == 2:
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                etot = float((S ** 2).sum().item())
                if etot > 0:
                    t2s.append(float((S[:2] ** 2).sum().item() / etot))
                r = min(max_rank, S.numel())
                svds[k] = ("2d", U[:, :r].cpu(), S[:r].cpu(), Vh[:r, :].cpu())
            else:
                svds[k] = ("1d", delta.cpu())
    del ref
    gc.collect()
    torch.cuda.empty_cache()
    stats = {
        "mean_rel_diff": round(sum(rels) / max(1, len(rels)), 6),
        "max_rel_diff": round(max(rels) if rels else 0.0, 6),
        "mean_top2_energy": round(sum(t2s) / max(1, len(t2s)), 4),
        "n_tensors": len(svds),
    }
    return svds, stats


def guard_ranks(svds: dict, max_rank: int):
    """Loud check: no silent rank truncation at apply time."""
    bad = [k for k, spec in svds.items() if spec[0] == "2d" and spec[2].numel() < max_rank]
    if bad:
        raise ValueError(f"SVD rank guard: tensors with <{max_rank} singular values: {bad[:5]}")


def write_summary(summary: dict):
    """Atomic + durable: tmp -> fsync -> os.replace -> dir fsync."""
    tmp = os.path.join(PROBE_DIR, "deepscaler_probe_summary.json.tmp")
    final = os.path.join(PROBE_DIR, "deepscaler_probe_summary.json")
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, final)
    dfd = os.open(PROBE_DIR, os.O_DIRECTORY)
    os.fsync(dfd)
    os.close(dfd)


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.time()
    os.makedirs(PROBE_DIR, exist_ok=True)

    # Patch integrity: record banked patch hashes; verify unchanged at exit.
    patch_sha_before = {p: sha16(p) for p in PATCH_FILES if os.path.exists(p)}

    xbench = load_jsonl(XBENCH_DATA)
    if len(xbench) != EXPECTED_N:
        raise RuntimeError(f"xbench N={len(xbench)} != {EXPECTED_N}")
    baselines = {tag: load_jsonl(p) for tag, p in BASELINE_PATHS.items()}
    for tag, recs in baselines.items():
        if len(recs) != EXPECTED_N:
            raise RuntimeError(f"baseline {tag}: N={len(recs)} != {EXPECTED_N}")

    baseline_stats = {}
    for tag, recs in baselines.items():
        baseline_stats[tag] = {
            "n": len(recs),
            "correct": sum(r["verdict"] == "correct" for r in recs),
            "acc": round(sum(r["verdict"] == "correct" for r in recs) / len(recs), 4),
        }

    print("DEEPSCALER_PROBE_START " + json.dumps({
        "arms": [a[0] for a in ARMS],
        "xbench_n": len(xbench),
        "max_tok": S5A.MAX_TOK,
        "batch_size": S5A.BATCH_SIZE,
        "svd_max_rank": MAX_SVD_RANK,
        "out_dir": PROBE_DIR,
        "baselines": baseline_stats,
    }), flush=True)

    tok = AutoTokenizer.from_pretrained(S5A.BASE_DIR)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        S5A.BASE_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)
    eos_ids.discard(None)

    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}

    svds, spectral = compute_svd_inmemory(base_cache, S5A.DSR_DIR, MAX_SVD_RANK)
    guard_ranks(svds, MAX_SVD_RANK)
    print("DEEPSCALER_PROBE_SPECTRAL " + json.dumps(spectral), flush=True)

    summary = {
        "probe": "wsp-quantum-deepscaler-probe",
        "critique": "E (DeepScaleR alpha/rank anomaly)",
        "question": "under-scaled alpha (~5.4) vs distributed rank (r=4-8): DeepScaleR r2_a1.5=34.9% vs ref_deepscaler=43.4% on xbench N=106",
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "config": {
            "max_tok": S5A.MAX_TOK,
            "batch_size": S5A.BATCH_SIZE,
            "svd_max_rank": MAX_SVD_RANK,
            "xbench_n": len(xbench),
            "baseline_files": BASELINE_PATHS,
        },
        "spectral_crosscheck": spectral,
        "baselines": baseline_stats,
        "arms": [],
        "patch_sha256_before": patch_sha_before,
    }
    write_summary(summary)

    for name, rank, alpha in ARMS:
        t0 = time.time()
        keys = S5A.apply_svd_list(model, base_cache, [(svds, rank, alpha)])
        mx, rx = S5A.evaluate_set(model, tok, eos_ids, xbench, "xbench", name)
        S5A.restore(model, base_cache, keys)
        mx["eval_wall_s"] = mx.pop("wall_s")
        mx["rank"] = rank
        mx["alpha"] = alpha
        mx["paired_vs"] = {
            tag: S5A.mcnemar_exact(baselines[tag], rx) for tag in BASELINE_PATHS
        }
        mx["arm_wall_s"] = round(time.time() - t0, 1)
        summary["arms"].append(mx)
        summary["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_summary(summary)  # after EVERY arm: bounded loss on deadline kill
        print("DEEPSCALER_PROBE_ARM " + json.dumps(mx), flush=True)

    # Final integrity + summary
    patch_sha_after = {p: sha16(p) for p in PATCH_FILES if os.path.exists(p)}
    summary["patch_sha256_after"] = patch_sha_after
    summary["patches_untouched"] = patch_sha_before == patch_sha_after
    summary["status"] = "complete"
    summary["total_wall_s"] = round(time.time() - t_start, 1)
    write_summary(summary)
    print("DEEPSCALER_PROBE_DONE " + json.dumps({
        "arms": len(summary["arms"]),
        "patches_untouched": summary["patches_untouched"],
        "total_wall_s": summary["total_wall_s"],
    }), flush=True)


if __name__ == "__main__":
    main()
