"""Stage 4B worker: Cross-Family WSP SVD Transfer Test on QUASAR (Qwen3-4B OpenQASM 3.0).

Tests whether the Rank-1 / Rank-2 x alpha=1.5 SVD denoising & amplification law
discovered on Qwen2-1.5B (GPQA-Diamond) transfers to a completely different 4B model
family (`Qwen3ForCausalLM`, 36 layers) and domain (OpenQASM 3.0 QAOA/VQE quantum circuits):
  - Base: Qwen/Qwen3-4B-Instruct-2507
  - Ref : Benyucong/rl_quantum_4b (QUASAR)
  - Arms: base, graft_r1_a1.0, graft_r2_a1.0, graft_r2_a1.5, graft_r8_a1.0, randctrl_r2_a1.5, ref_quasar_4b
  - Plus 36-layer mechanistic ΔW census saved to /work/stage4b/quasar_diff_census.json!
"""
import gc
import json
import os
import re
import sys
import time

sys.path.insert(0, "/code")
from qasm3_sim import score_quasar_item

WORK = "/work"
BASE_DIR = os.path.join(WORK, "models", "Qwen3-4B-Instruct-2507")
REF_DIR = os.path.join(WORK, "models", "rl_quantum_4b")
OUT_DIR = os.path.join(WORK, "stage4b")
DATA_PATH = "/data/quasar_test64.jsonl"

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
MAX_TOK = int(os.environ.get("MAX_TOK", "2048"))


def make_prompt(tok, item: dict) -> str:
    sys_msg = (
        "You are a quantum computing expert. Output a complete, valid OpenQASM 3.0 quantum circuit "
        "inside a ```qasm3``` code block that solves the requested problem."
    )
    return tok.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": item["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )


def eval_quasar(model, tok, eos_ids, items, arm_name: str):
    import torch

    save_path = os.path.join(OUT_DIR, f"quasar64_{arm_name}.jsonl")
    if os.path.exists(save_path):
        os.remove(save_path)
    t0 = time.time()
    recs = []
    for bs in range(0, len(items), BATCH_SIZE):
        batch = items[bs : bs + BATCH_SIZE]
        prompts = [make_prompt(tok, it) for it in batch]
        enc = tok(prompts, padding=True, return_tensors="pt").to("cuda")
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=MAX_TOK,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        chunk = []
        for j, it in enumerate(batch):
            raw_ids = out[j, prompt_len:].tolist()
            n_gen = len(raw_ids)
            hit_eos = False
            for idx, tid in enumerate(raw_ids):
                if tid in eos_ids:
                    n_gen = idx
                    hit_eos = True
                    break
            hit_max = (not hit_eos) and (len(raw_ids) >= MAX_TOK)
            gen = tok.decode(raw_ids[:n_gen], skip_special_tokens=True)
            sc = score_quasar_item(it, gen)
            chunk.append({
                "id": it["id"],
                "source": "QUASAR-QASM3",
                "problem_type": it["problem_type"],
                "opt_type": it["opt_type"],
                "n_qubits": it["n_qubits"],
                "verdict": "correct" if sc["srev_pass"] else ("wrong" if sc["valid_qasm"] else "missing"),
                "gen_tokens": n_gen,
                "hit_eos": hit_eos,
                "hit_max_tokens": hit_max,
                "is_looping": False,
                **sc,
            })
        recs.extend(chunk)
        with open(save_path, "a") as f:
            for r in chunk:
                f.write(json.dumps(r) + "\n")
            f.flush()
            os.fsync(f.fileno())
    n = len(recs)
    valid_n = sum(1 for r in recs if r["valid_qasm"])
    srev_n = sum(1 for r in recs if r["srev_pass"])
    mean_approx = sum(r["approx_ratio"] for r in recs) / n
    valid_approx = sum(r["approx_ratio"] for r in recs if r["valid_qasm"]) / max(1, valid_n)
    return {
        "name": arm_name,
        "n": n,
        "valid_qasm_rate": round(valid_n / n, 4),
        "valid_qasm_n": valid_n,
        "srev_pass_rate": round(srev_n / n, 4),
        "srev_pass_n": srev_n,
        "mean_approx_ratio": round(mean_approx, 4),
        "valid_mean_approx_ratio": round(valid_approx, 4),
        "hit_max": sum(1 for r in recs if r["hit_max_tokens"]),
        "median_tokens": sorted(r["gen_tokens"] for r in recs)[n // 2],
        "wall_s": round(time.time() - t0, 1),
    }, recs


def load_safetensors_dir(mdir: str) -> dict:
    from safetensors import safe_open

    out = {}
    for fn in sorted(f for f in os.listdir(mdir) if f.endswith(".safetensors")):
        with safe_open(os.path.join(mdir, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def compute_svds_and_census(base_cache: dict, ref_tensors: dict, suffixes: list[str], n_layers: int, max_rank: int = 8):
    import torch

    svds = {}
    rows = []
    for li in range(n_layers):
        for suf in suffixes:
            k = f"model.layers.{li}.{suf}"
            if k not in base_cache or k not in ref_tensors:
                continue
            w0 = base_cache[k].float().to("cuda")
            wr = ref_tensors[k].float().to("cuda")
            delta = wr - w0
            bn = float(torch.linalg.norm(w0).item())
            dn = float(torch.linalg.norm(delta).item())
            rel = dn / bn if bn > 0 else 0.0
            entry = {"name": k, "rel_diff": round(rel, 6)}
            if w0.ndim == 2 and dn > 0:
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                etot = float((S ** 2).sum().item())
                entry["top1_energy"] = round(float((S[:1] ** 2).sum().item() / etot), 4)
                entry["top2_energy"] = round(float((S[:2] ** 2).sum().item() / etot), 4)
                entry["top8_energy"] = round(float((S[:8] ** 2).sum().item() / etot), 4)
                r = min(max_rank, S.numel())
                svds[k] = ("2d", U[:, :r].cpu(), S[:r].cpu(), Vh[:r, :].cpu())
            else:
                svds[k] = ("1d", delta.cpu())
            rows.append(entry)
    rows.sort(key=lambda x: -x["rel_diff"])
    with open(os.path.join(OUT_DIR, "quasar_diff_census.json"), "w") as f:
        json.dump({"top20": rows[:20], "all_tensors": rows}, f, indent=2)
    print("QUASAR_DIFF_TOP5 " + json.dumps(rows[:5]), flush=True)
    return svds


def apply_svd(model, base_cache: dict, svds: dict, rank: int, alpha: float, random_seed: int | None = None):
    import torch

    total_params = sum(p.numel() for p in model.parameters())
    sd = dict(model.named_parameters())
    eff_p = 0
    gen = torch.Generator(device="cuda").manual_seed(random_seed) if random_seed is not None else None
    with torch.no_grad():
        for k, spec in svds.items():
            w0 = base_cache[k].float().to("cuda")
            if spec[0] == "2d":
                _, U, S, Vh = spec
                r = min(rank, S.numel())
                if random_seed is not None:
                    rU, _ = torch.linalg.qr(torch.randn(w0.shape[0], r, generator=gen, device="cuda"))
                    rV, _ = torch.linalg.qr(torch.randn(w0.shape[1], r, generator=gen, device="cuda"))
                    delta_hat = alpha * ((rU * S[:r].to("cuda")) @ rV.T)
                else:
                    delta_hat = alpha * ((U[:, :r].to("cuda") * S[:r].to("cuda")) @ Vh[:r, :].to("cuda"))
                eff_p += r * (w0.shape[0] + w0.shape[1])
            else:
                delta_hat = alpha * spec[1].to("cuda")
                eff_p += w0.numel()
            sd[k].copy_((w0 + delta_hat).to(device=sd[k].device, dtype=sd[k].dtype))
    return eff_p, round(eff_p / total_params, 6)


def restore(model, base_cache: dict, keys):
    import torch

    sd = dict(model.named_parameters())
    with torch.no_grad():
        for k in keys:
            sd[k].copy_(base_cache[k].to(device=sd[k].device, dtype=sd[k].dtype))


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(OUT_DIR, exist_ok=True)
    items = [json.loads(l) for l in open(DATA_PATH) if l.strip()]
    print(f"[stage4b] loaded {len(items)} QUASAR OpenQASM 3.0 items", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_DIR)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        BASE_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)
    eos_ids.discard(None)

    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
    ref_tensors = load_safetensors_dir(REF_DIR)
    sufs = [
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    ]
    svds = compute_svds_and_census(base_cache, ref_tensors, sufs, n_layers=len(model.model.layers), max_rank=8)
    del ref_tensors
    gc.collect()

    summary = []
    # 1. Base Qwen3-4B-Instruct-2507
    m0, _ = eval_quasar(model, tok, eos_ids, items, "base_qwen3_4b")
    m0["edited_frac"] = 0.0
    summary.append(m0)
    print("STAGE4B_ARM " + json.dumps(m0), flush=True)

    # 2. Rank-1, Rank-2, Rank-2 x a1.5, Rank-8, and spectrum-matched random Rank-2 x a1.5 control
    for name, rk, alpha, rseed in [
        ("graft_r1_a1.0", 1, 1.0, None),
        ("graft_r2_a1.0", 2, 1.0, None),
        ("graft_r2_a1.5", 2, 1.5, None),
        ("graft_r8_a1.0", 8, 1.0, None),
        ("randctrl_r2_a1.5", 2, 1.5, 3407),
    ]:
        ep, ef = apply_svd(model, base_cache, svds, rk, alpha, random_seed=rseed)
        m, _ = eval_quasar(model, tok, eos_ids, items, name)
        m["edited_weights"] = ep
        m["edited_frac"] = ef
        m["alpha"] = alpha
        summary.append(m)
        print("STAGE4B_ARM " + json.dumps(m), flush=True)
        restore(model, base_cache, list(svds.keys()))

    # 3. Full QUASAR rl_quantum_4b reference
    del model, base_cache, svds
    gc.collect()
    torch.cuda.empty_cache()
    ref_model = AutoModelForCausalLM.from_pretrained(
        REF_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    ref_model.eval()
    mref, _ = eval_quasar(ref_model, tok, eos_ids, items, "ref_quasar_4b")
    mref["edited_frac"] = 1.0
    summary.append(mref)
    print("STAGE4B_ARM " + json.dumps(mref), flush=True)

    with open(os.path.join(OUT_DIR, "stage4b_summary.json"), "w") as f:
        json.dump({"n": len(items), "results": summary}, f, indent=2)
    print("STAGE4B_ALL_DONE " + json.dumps({"n": len(items), "arms": len(summary)}), flush=True)


if __name__ == "__main__":
    main()
