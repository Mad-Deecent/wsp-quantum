"""Stage 7 (V1.5-SFT -> V1.5-RL) spectral census & whole-proof Lean 4 generation worker.

Replaces the invalidated V1.5-Base -> V2-7B STEM-MCQ run with the clean, matched-architecture
RLVR pair:
  Base = deepseek-ai/DeepSeek-Prover-V1.5-SFT
  Ref  = deepseek-ai/DeepSeek-Prover-V1.5-RL
(Identical LlamaForCausalLM 30L/4096h/max_pos=4096/rope_theta=10000/no scaling, BOS/EOS 100000/100001.)

Decouples GPU generation from CPU Lean v4.9.0 verification:
  - GPU pod writes per-batch fsync'd JSONL completions to /work/stage7_v15/.
  - Host CPU runs scripts/minif2f_verifier.py (finite maxHeartbeats + #print axioms rejecting sorryAx).

Env controls:
  ARMS         comma-separated list (default: "census,sft_ref,rl_ref")
               Supported: census, sft_ref, rl_ref,
                          graft_all30_r{k}[_a{alpha}][_attn|_mlp],
                          randctrl_all30_r{k}[_a{alpha}][_attn|_mlp]
  SPLIT        "valid" (default, sanity) or "test" (N=244 blind ruler — only after valid sanity!)
  LIMIT        integer cap on items (0 = all; default 32 for valid sanity)
  MAX_NEW_TOK  max generated tokens (default 1024; prompt+gen must stay <= 4096)
  BATCH_SIZE   batch size (default 8 on 2g.48gb)
  SEED         random-control seed (default 3407)
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
from pathlib import Path

WORK = "/work"
BASE_PRE_DIR = os.path.join(WORK, "models", "DeepSeek-Prover-V1.5-Base")
SFT_DIR = os.path.join(WORK, "models", "DeepSeek-Prover-V1.5-SFT")
RL_DIR = os.path.join(WORK, "models", "DeepSeek-Prover-V1.5-RL")
MINIF2F_DIR = os.path.join(WORK, "minif2f")
OUT_DIR = os.path.join(WORK, "stage7_v15")

SPLIT = os.environ.get("SPLIT", "valid")
LIMIT = int(os.environ.get("LIMIT", "32"))
MAX_NEW_TOK = int(os.environ.get("MAX_NEW_TOK", "1024"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
SEED = int(os.environ.get("SEED", "3407"))
ARMS = [a.strip() for a in os.environ.get("ARMS", "census,sft_ref,rl_ref").split(",") if a.strip()]

CANONICAL_GEN_HEADER = (
    "import Mathlib\n"
    "import Aesop\n"
    "\n"
    "set_option maxHeartbeats 0\n"
    "\n"
    "open BigOperators Real Nat Topology Rat"
)
PROJ_TAGS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ATTN_TAGS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_TAGS = ("gate_proj", "up_proj", "down_proj")


def make_prompt(item: dict) -> str:
    stmt = item["formal_statement"].strip()
    if stmt.endswith("sorry"):
        stmt = stmt[: -len("sorry")].rstrip()
    if not stmt.endswith(":= by"):
        stmt = stmt + (" by" if stmt.endswith(":=") else " := by")
    # Disambiguate bare `π` -> `Real.pi` to match Mathlib v4.9.0 verifier cleanly
    stmt = re.sub(r"(?<![\w.])π(?![\w])", "Real.pi", stmt)
    informal = (item.get("informal_stmt") or "").strip()
    comment = f"/-- {informal} -/\n" if informal else ""
    return (
        "Complete the following Lean 4 code:\n\n"
        "```lean4\n"
        f"{CANONICAL_GEN_HEADER}\n\n"
        f"{comment}{stmt}\n"
    )


def load_safetensors_cpu(model_dir: str) -> dict:
    from safetensors import safe_open
    tensors = {}
    for fn in sorted(f for f in os.listdir(model_dir) if f.endswith(".safetensors")):
        with safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    return tensors


def is_2d_proj(k: str) -> bool:
    return k.endswith(".weight") and any(f".{t}." in k for t in PROJ_TAGS)


def pair_census(name: str, base_sd: dict, ref_sd: dict, do_svd: bool = True) -> dict:
    import torch
    t0 = time.time()
    keys = sorted(k for k in base_sd if k in ref_sd and base_sd[k].shape == ref_sd[k].shape)
    proj_rows = []
    by_module: dict[str, list[float]] = {}
    by_layer: dict[int, list[float]] = {}
    all_rel_nonzero = 0
    for k in keys:
        a = base_sd[k].float()
        b = ref_sd[k].float()
        diff = b - a
        na = float(torch.linalg.norm(a).item())
        nd = float(torch.linalg.norm(diff).item())
        if nd > 0:
            all_rel_nonzero += 1
        rel = nd / max(na, 1e-8)
        if not is_2d_proj(k):
            continue
        row = {"key": k, "shape": list(a.shape), "rel_fro": round(rel, 6), "diff_fro": round(nd, 6)}
        if do_svd and nd > 0:
            d_gpu = diff.to("cuda")
            sv = torch.linalg.svdvals(d_gpu)
            e = (sv ** 2)
            tot = float(e.sum().item()) + 1e-12
            row["top1_energy"] = round(float(e[:1].sum().item() / tot), 5)
            row["top2_energy"] = round(float(e[:2].sum().item() / tot), 5)
            row["top8_energy"] = round(float(e[:8].sum().item() / tot), 5)
            row["top32_energy"] = round(float(e[:32].sum().item() / tot), 5)
            del d_gpu, sv, e
        proj_rows.append(row)
        m = re.search(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.weight", k)
        if m:
            by_layer.setdefault(int(m.group(1)), []).append(rel)
            by_module.setdefault(f"{m.group(2)}.{m.group(3)}", []).append(rel)

    mean_rel = sum(r["rel_fro"] for r in proj_rows) / max(len(proj_rows), 1)
    max_rel = max((r["rel_fro"] for r in proj_rows), default=0.0)
    mean_top1 = sum(r.get("top1_energy", 0.0) for r in proj_rows) / max(len(proj_rows), 1)
    mean_top2 = sum(r.get("top2_energy", 0.0) for r in proj_rows) / max(len(proj_rows), 1)
    mean_top8 = sum(r.get("top8_energy", 0.0) for r in proj_rows) / max(len(proj_rows), 1)
    mean_top32 = sum(r.get("top32_energy", 0.0) for r in proj_rows) / max(len(proj_rows), 1)
    layer_means = {str(li): round(sum(vs) / len(vs), 6) for li, vs in sorted(by_layer.items())}
    mod_means = {mk: round(sum(vs) / len(vs), 6) for mk, vs in sorted(by_module.items())}
    torch.cuda.empty_cache()
    return {
        "pair": name,
        "shared_tensors": len(keys),
        "nonzero_delta_tensors": all_rel_nonzero,
        "proj_2d_count": len(proj_rows),
        "mean_rel_fro": round(mean_rel, 6),
        "max_rel_fro": round(max_rel, 6),
        "mean_top1_energy": round(mean_top1, 5),
        "mean_top2_energy": round(mean_top2, 5),
        "mean_top8_energy": round(mean_top8, 5),
        "mean_top32_energy": round(mean_top32, 5),
        "by_module_mean_rel_fro": mod_means,
        "by_layer_mean_rel_fro": layer_means,
        "wall_s": round(time.time() - t0, 1),
        "tensors": proj_rows,
    }


MAX_SVD_RANK = 16


def parse_arm(arm: str) -> dict:
    if arm in ("sft_ref", "rl_ref"):
        return {"kind": arm}
    m = re.fullmatch(r"(graft|randctrl)_all30_r(\d+)(?:_a([0-9.]+))?(?:_(attn|mlp))?", arm)
    if not m:
        raise ValueError(f"Unknown arm spec: {arm}")
    rank = int(m.group(2))
    if rank < 1 or rank > MAX_SVD_RANK:
        raise ValueError(f"Requested rank {rank} outside supported [1, {MAX_SVD_RANK}] (raise MAX_SVD_RANK first)")
    return {
        "kind": m.group(1),
        "rank": rank,
        "alpha": float(m.group(3)) if m.group(3) else 1.0,
        "scope": m.group(4) or "all",
    }


def apply_svd_arm(model, sft_cpu: dict, rl_cpu: dict, spec: dict, svd_cache: dict) -> tuple[list[str], int]:
    import torch
    rank = spec["rank"]
    alpha = spec["alpha"]
    scope = spec["scope"]
    is_rand = spec["kind"] == "randctrl"
    tags = ATTN_TAGS if scope == "attn" else (MLP_TAGS if scope == "mlp" else PROJ_TAGS)
    sd = dict(model.named_parameters())
    touched = []
    edited_weights = 0
    gen = torch.Generator(device="cuda").manual_seed(SEED + rank * 101 + (17 if scope == "attn" else 31 if scope == "mlp" else 0))
    with torch.no_grad():
        for k in sorted(sd.keys()):
            if not (k.endswith(".weight") and any(f".{t}." in k for t in tags)):
                continue
            if k not in sft_cpu or k not in rl_cpu:
                continue
            if k not in svd_cache:
                delta = (rl_cpu[k].float() - sft_cpu[k].float()).to("cuda")
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                r_keep = min(MAX_SVD_RANK, S.numel())
                svd_cache[k] = (U[:, :r_keep].cpu(), S[:r_keep].cpu(), Vh[:r_keep, :].cpu())
                del delta, U, S, Vh
            U_c, S_c, Vh_c = svd_cache[k]
            if S_c.numel() < rank:
                raise ValueError(f"Tensor {k} has only {S_c.numel()} cached singular values < requested rank {rank}")
            r = rank
            S_r = S_c[:r].to("cuda")
            if is_rand:
                m_dim, n_dim = U_c.shape[0], Vh_c.shape[1]
                rU, _ = torch.linalg.qr(torch.randn((m_dim, r), generator=gen, device="cuda", dtype=torch.float32))
                rV, _ = torch.linalg.qr(torch.randn((n_dim, r), generator=gen, device="cuda", dtype=torch.float32))
                patch = (rU * S_r) @ rV.T
                del rU, rV
            else:
                patch = (U_c[:, :r].to("cuda") * S_r) @ Vh_c[:r, :].to("cuda")
            w0 = sft_cpu[k].float().to("cuda")
            sd[k].copy_((w0 + alpha * patch).to(device=sd[k].device, dtype=sd[k].dtype))
            touched.append(k)
            edited_weights += (U_c.shape[0] + Vh_c.shape[1]) * r
            del patch, w0, S_r
    torch.cuda.empty_cache()
    return touched, edited_weights


def restore_from_cpu(model, sft_cpu: dict, keys: list[str]) -> None:
    import torch
    sd = dict(model.named_parameters())
    with torch.no_grad():
        for k in keys:
            sd[k].copy_(sft_cpu[k].to(device=sd[k].device, dtype=sd[k].dtype))


def generate_arm(model, tok, eos_ids: set[int], items: list[dict], arm_name: str, extra: dict | None = None) -> dict:
    import torch
    out_p = os.path.join(OUT_DIR, f"{SPLIT}_{arm_name}.jsonl")
    done_ids = set()
    recs = []
    if os.path.exists(out_p):
        with open(out_p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done_ids.add(r["id"])
                    recs.append(r)
    todo = [it for it in items if it["id"] not in done_ids]
    print(f"[gen:{arm_name}] split={SPLIT} total={len(items)} resume_done={len(done_ids)} todo={len(todo)} max_new_tok={MAX_NEW_TOK}", flush=True)
    t0 = time.time()
    # Stop on markdown fence closure or EOS during generation (handled post-hoc + via EOS)
    with open(out_p, "a") as fout:
        for bs in range(0, len(todo), BATCH_SIZE):
            batch = todo[bs : bs + BATCH_SIZE]
            prompts = [make_prompt(it) for it in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to("cuda")
            prompt_len = enc["input_ids"].shape[1]
            # Respect V1.5 max_position_embeddings=4096 strictly (no floor-of-64 overflow)
            remaining = 4096 - prompt_len
            if remaining < 64:
                raise ValueError(f"Prompt batch exceeds 4096 ctx headroom: prompt_len={prompt_len}, remaining={remaining}")
            eff_max_new = min(MAX_NEW_TOK, remaining)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=eff_max_new,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=list(eos_ids),
                )
            for j, it in enumerate(batch):
                raw_ids = out[j, prompt_len:].tolist()
                n_gen = len(raw_ids)
                hit_eos = False
                for idx, tid in enumerate(raw_ids):
                    if tid in eos_ids:
                        n_gen = idx
                        hit_eos = True
                        break
                hit_max = (not hit_eos) and (len(raw_ids) >= eff_max_new)
                text = tok.decode(raw_ids[:n_gen], skip_special_tokens=True)
                rec = {
                    "id": it["id"],
                    "split": SPLIT,
                    "arm": arm_name,
                    "prompt_len": prompt_len,
                    "eff_max_new": eff_max_new,
                    "gen_tokens": n_gen,
                    "hit_eos": hit_eos,
                    "hit_max_tokens": hit_max,
                    "has_close_fence": "```" in text,
                    "has_sorry": "sorry" in text,
                    "completion": text,
                }
                fout.write(json.dumps(rec) + "\n")
                recs.append(rec)
            fout.flush()
            os.fsync(fout.fileno())
            print(f"[gen:{arm_name}] batch {bs + len(batch)}/{len(todo)} elapsed={time.time()-t0:.1f}s", flush=True)
    toks = sorted(r["gen_tokens"] for r in recs)
    n = len(recs)
    med = ((toks[n // 2 - 1] + toks[n // 2]) / 2.0) if (n and n % 2 == 0) else (toks[n // 2] if n else 0)
    summary = {
        "arm": arm_name,
        "split": SPLIT,
        "n": n,
        "hit_eos": sum(r["hit_eos"] for r in recs),
        "hit_max": sum(r["hit_max_tokens"] for r in recs),
        "has_close_fence": sum(r["has_close_fence"] for r in recs),
        "has_sorry": sum(r["has_sorry"] for r in recs),
        "median_tokens": med,
        "wall_s": round(time.time() - t0, 1),
    }
    if extra:
        summary.update(extra)
    return summary


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(OUT_DIR, exist_ok=True)
    data_path = os.path.join(MINIF2F_DIR, f"{SPLIT}.jsonl")
    items = [json.loads(l) for l in open(data_path) if l.strip()]
    if LIMIT > 0:
        items = items[:LIMIT]
    print(f"STAGE7_V15 start arms={ARMS} split={SPLIT} n={len(items)} max_new_tok={MAX_NEW_TOK} batch={BATCH_SIZE}", flush=True)

    if "census" in ARMS:
        sft_cpu = load_safetensors_cpu(SFT_DIR)
        rl_cpu = load_safetensors_cpu(RL_DIR)
        c_rl = pair_census("DeepSeek-Prover-V1.5-SFT -> V1.5-RL", sft_cpu, rl_cpu, do_svd=True)
        print(f"CENSUS SFT->RL mean_rel_fro={c_rl['mean_rel_fro']} max={c_rl['max_rel_fro']} top1={c_rl['mean_top1_energy']} top2={c_rl['mean_top2_energy']} top8={c_rl['mean_top8_energy']} wall={c_rl['wall_s']}s", flush=True)
        del rl_cpu
        gc.collect()
        base_cpu = load_safetensors_cpu(BASE_PRE_DIR)
        c_sft = pair_census("DeepSeek-Prover-V1.5-Base -> V1.5-SFT", base_cpu, sft_cpu, do_svd=True)
        print(f"CENSUS Base->SFT mean_rel_fro={c_sft['mean_rel_fro']} max={c_sft['max_rel_fro']} top1={c_sft['mean_top1_energy']} top2={c_sft['mean_top2_energy']} top8={c_sft['mean_top8_energy']} wall={c_sft['wall_s']}s", flush=True)
        del base_cpu, sft_cpu
        gc.collect()
        census_out = {"sft_to_rl": c_rl, "base_to_sft": c_sft}
        with open(os.path.join(OUT_DIR, "delta_w_census_v15.json"), "w") as f:
            json.dump(census_out, f, indent=2)

    gen_arms = [a for a in ARMS if a != "census"]
    if not gen_arms:
        print("STAGE7_V15_ALL_DONE (census only)", flush=True)
        return

    sft_arms = [a for a in gen_arms if a != "rl_ref"]
    summaries = []
    if sft_arms:
        tok = AutoTokenizer.from_pretrained(SFT_DIR)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            SFT_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
        )
        model.eval()
        eos_ids = {tok.eos_token_id, tok.pad_token_id}
        gc_eos = model.generation_config.eos_token_id
        if isinstance(gc_eos, list):
            eos_ids.update(gc_eos)
        elif gc_eos is not None:
            eos_ids.add(gc_eos)
        eos_ids.discard(None)

        need_svd = any(a != "sft_ref" for a in sft_arms)
        sft_cpu = load_safetensors_cpu(SFT_DIR) if need_svd else {}
        rl_cpu = load_safetensors_cpu(RL_DIR) if need_svd else {}
        svd_cache: dict = {}

        for arm in sft_arms:
            spec = parse_arm(arm)
            if spec["kind"] == "sft_ref":
                s = generate_arm(model, tok, eos_ids, items, arm, {"edited_weights": 0, "edited_frac": 0.0})
            else:
                touched, ew = apply_svd_arm(model, sft_cpu, rl_cpu, spec, svd_cache)
                total_p = sum(p.numel() for p in model.parameters())
                s = generate_arm(model, tok, eos_ids, items, arm, {"edited_weights": ew, "edited_frac": round(ew / total_p, 6)})
                restore_from_cpu(model, sft_cpu, touched)
            summaries.append(s)
            print("STAGE7_V15_ARM " + json.dumps(s), flush=True)

        del model, sft_cpu, rl_cpu, svd_cache
        gc.collect()
        torch.cuda.empty_cache()

    if "rl_ref" in gen_arms:
        tok = AutoTokenizer.from_pretrained(RL_DIR)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            RL_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
        )
        model.eval()
        eos_ids = {tok.eos_token_id, tok.pad_token_id}
        gc_eos = model.generation_config.eos_token_id
        if isinstance(gc_eos, list):
            eos_ids.update(gc_eos)
        elif gc_eos is not None:
            eos_ids.add(gc_eos)
        eos_ids.discard(None)
        s = generate_arm(model, tok, eos_ids, items, "rl_ref", {"edited_frac": 1.0})
        summaries.append(s)
        print("STAGE7_V15_ARM " + json.dumps(s), flush=True)

    sum_p = os.path.join(OUT_DIR, f"gen_summary_{SPLIT}.json")
    existing = []
    if os.path.exists(sum_p):
        try:
            existing = json.load(open(sum_p)).get("arms", [])
        except Exception:
            existing = []
    by_name = {a["arm"]: a for a in existing}
    for s in summaries:
        by_name[s["arm"]] = s
    with open(sum_p, "w") as f:
        json.dump({"split": SPLIT, "limit": LIMIT, "max_new_tok": MAX_NEW_TOK, "arms": list(by_name.values())}, f, indent=2)
    print(f"STAGE7_V15_ALL_DONE split={SPLIT} arms={len(summaries)}", flush=True)


if __name__ == "__main__":
    main()
