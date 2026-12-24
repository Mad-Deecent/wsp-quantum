"""Stage 5A worker: N=4 Cross-RL Generalization (DeepScaleR + DLER), Spectral Patch Composition & Patch Export.

Runs on 1g.24gb MIG slice #1 after Stage 4A/4B finish:
  1. Computes 28-layer ΔW spectral censuses for DeepScaleR-1.5B and DLER-R1-1.5B
     (exact same DeepSeek-R1-Distill-Qwen-1.5B base!).
  2. Exports standalone portable Rank-1 / Rank-2 .safetensors spectral patches
     for Nemotron-ProRL, DeepScaleR, and DLER (~2.4–4.7 MB each) with SHA256 hashes.
  3. Evaluates on stage4a_xbench.jsonl (56 UGPhysics-QM + 50 MATH-500 = 106) AND
     heldout.jsonl (40 GPQA-Diamond + 24 UGPhysics-QM = 64):
       - DeepScaleR: r1_a1.5, r2_a1.5, full ref
       - DLER      : r1_a1.5, r2_a1.5, full ref
       - Composition (ZERO retraining, 0.136% effective params):
           * compose_nemotron_r1_plus_dler_r1       (Nemotron reasoning + DLER conciseness!)
           * compose_nemotron_r1_plus_deepscaler_r1 (Nemotron STEM + DeepScaleR math!)
"""
import gc
import hashlib
import json
import math
import os
import re
import time

WORK = "/work"
BASE_DIR = os.path.join(WORK, "models", "DeepSeek-R1-Distill-Qwen-1.5B")
NEM_DIR = os.path.join(WORK, "models", "Nemotron-Research-Reasoning-Qwen-1.5B")
DSR_DIR = os.path.join(WORK, "models", "DeepScaleR-1.5B-Preview")
DLER_DIR = os.path.join(WORK, "models", "DLER-R1-1.5B-Research")
S1_DIR = os.path.join(WORK, "stage1")
S4A_DIR = os.path.join(WORK, "stage4a")
OUT_DIR = os.path.join(WORK, "stage5a")
PATCH_DIR = os.path.join(WORK, "patches")

XBENCH_PATH = "/data/stage4a_xbench.jsonl"
HELDOUT_PATH = "/data/heldout.jsonl"
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
MAX_TOK = int(os.environ.get("MAX_TOK", "4096"))


def normalize_num(text: str) -> str:
    if text is None:
        return ""
    text = str(text).strip()
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", text)
    text = re.sub(r"\$", "", text)
    text = re.sub(r"\\!|\\,|\\;", "", text)
    text = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = re.sub(r"\{|\}", "", text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = " ".join(text.split()).lower().strip()
    return re.sub(r"\s*([+\-*/=^,()\[\]])\s*", r"\1", text)


def extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    found = []
    for m in re.finditer(r"\\boxed\{", text):
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            inner = text[start : i - 1].strip()
            if inner:
                found.append(inner)
    return found[-1] if found else ""


def extract_mcq_letter(text: str) -> str:
    boxed = extract_last_boxed(text)
    if boxed:
        m = re.search(r"\b([A-Da-d])\b", boxed)
        if m:
            return m.group(1).upper()
        c = re.sub(r"[^A-Da-d]", "", boxed)
        if len(c) == 1:
            return c.upper()
    after = text.split("</think>")[-1] if "</think>" in text else (text or "")[-400:]
    for pat in (
        r"(?:final\s+answer|answer\s+is|correct\s+answer\s+is|option)\s*[:\s*\(\[]*([A-Da-d])(?:\b|[\)\]\.\*])",
        r"\*\*([A-Da-d])\*\*",
    ):
        ms = re.findall(pat, after, re.IGNORECASE)
        if ms:
            return ms[-1].upper()
    return ""


def score_item(item: dict, text: str):
    if item["kind"] == "mcq":
        pred = extract_mcq_letter(text)
        exp = str(item["answer"]).strip().upper()
        if not pred:
            return "missing", "", exp
        return ("correct" if pred == exp else "wrong"), pred, exp
    pred = normalize_num(extract_last_boxed(text))
    exp = normalize_num(item["answer"])
    if not pred:
        return "missing", "", exp
    if pred == exp:
        return "correct", pred, exp
    try:
        def to_f(s):
            m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
            if m and float(m.group(2)) != 0:
                return float(m.group(1)) / float(m.group(2))
            return float(s)
        pf, ef = to_f(pred), to_f(exp)
        if abs(pf - ef) <= max(1e-4, 1e-3 * abs(ef)):
            return "correct", pred, exp
    except Exception:
        pass
    return "wrong", pred, exp


def loop_metrics(text: str) -> dict:
    tail = (text or "")[-1200:]
    max_rep30 = 0
    if len(tail) >= 60:
        for i in range(0, len(tail) - 30, 10):
            c = tail.count(tail[i : i + 30])
            if c > max_rep30:
                max_rep30 = c
    words = tail.split()
    uniq_4gram = 1.0
    if len(words) >= 20:
        grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        uniq_4gram = round(len(set(grams)) / len(grams), 3)
    return {
        "max_30char_repeats_tail": max_rep30,
        "uniq_4gram_ratio_tail": uniq_4gram,
        "is_looping": bool(max_rep30 >= 4 or uniq_4gram < 0.45),
    }


def make_prompt(tok, item: dict) -> str:
    if item["kind"] == "mcq":
        instr = (
            "Solve this graduate-level STEM problem step by step. "
            "Put only the final option letter (A, B, C, or D) inside \\boxed{}."
        )
    else:
        instr = "Solve this problem step by step. Put your final answer inside \\boxed{}."
    return tok.apply_chat_template(
        [{"role": "user", "content": instr + "\n\n" + item["problem"]}],
        tokenize=False,
        add_generation_prompt=True,
    )


def evaluate_set(model, tok, eos_ids, items, split_tag: str, arm_name: str):
    import torch

    save_path = os.path.join(OUT_DIR, f"{split_tag}_{arm_name}.jsonl")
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
            verdict, pred, exp = score_item(it, gen)
            lm = loop_metrics(gen)
            chunk.append({
                "id": it["id"],
                "source": it["source"],
                "verdict": verdict,
                "predicted": pred,
                "expected": exp,
                "gen_tokens": n_gen,
                "hit_eos": hit_eos,
                "hit_max_tokens": hit_max,
                "closed_think": "</think>" in gen,
                **lm,
            })
        recs.extend(chunk)
        with open(save_path, "a") as f:
            for r in chunk:
                f.write(json.dumps(r) + "\n")
            f.flush()
            os.fsync(f.fileno())
    by_src = {}
    for src in sorted(set(r["source"] for r in recs)):
        sr = [r for r in recs if r["source"] == src]
        by_src[src] = {
            "n": len(sr),
            "correct": sum(r["verdict"] == "correct" for r in sr),
            "acc": round(sum(r["verdict"] == "correct" for r in sr) / len(sr), 4),
            "hit_max": sum(r["hit_max_tokens"] for r in sr),
            "looping": sum(r["is_looping"] for r in sr),
            "median_tokens": sorted(r["gen_tokens"] for r in sr)[len(sr) // 2],
        }
    return {
        "split": split_tag,
        "name": arm_name,
        "n": len(recs),
        "acc": round(sum(r["verdict"] == "correct" for r in recs) / len(recs), 4),
        "correct": sum(r["verdict"] == "correct" for r in recs),
        "wrong": sum(r["verdict"] == "wrong" for r in recs),
        "missing": sum(r["verdict"] == "missing" for r in recs),
        "hit_max": sum(r["hit_max_tokens"] for r in recs),
        "looping": sum(r["is_looping"] for r in recs),
        "closed_think": sum(r["closed_think"] for r in recs),
        "median_tokens": sorted(r["gen_tokens"] for r in recs)[len(recs) // 2],
        "wall_s": round(time.time() - t0, 1),
        "by_source": by_src,
    }, recs


def mcnemar_exact(b_recs, c_recs):
    bmap = {r["id"]: r["verdict"] == "correct" for r in b_recs}
    cmap = {r["id"]: r["verdict"] == "correct" for r in c_recs}
    rescues = sum(1 for i in bmap if (not bmap[i]) and cmap.get(i, False))
    regressions = sum(1 for i in bmap if bmap[i] and (not cmap.get(i, False)))
    n = rescues + regressions
    k = min(rescues, regressions)
    p = min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) * (0.5 ** n)) if n else 1.0
    return {"rescues": rescues, "regressions": regressions, "net": rescues - regressions, "mcnemar_p": round(p, 6)}


def load_safetensors(mdir: str) -> dict:
    from safetensors import safe_open

    out = {}
    for fn in sorted(f for f in os.listdir(mdir) if f.endswith(".safetensors")):
        with safe_open(os.path.join(mdir, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def compute_svd_and_export(tag: str, base_cache: dict, ref_dir: str, suffixes: list[str], max_rank: int = 2):
    import torch
    from safetensors.torch import save_file

    ref = load_safetensors(ref_dir)
    svds = {}
    rels, t1s, t2s = [], [], []
    for li in range(28):
        for suf in suffixes:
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
                    t1s.append(float((S[:1] ** 2).sum().item() / etot))
                    t2s.append(float((S[:2] ** 2).sum().item() / etot))
                r = min(max_rank, S.numel())
                svds[k] = ("2d", U[:, :r].cpu(), S[:r].cpu(), Vh[:r, :].cpu())
            else:
                svds[k] = ("1d", delta.cpu())
    del ref
    gc.collect()

    # Export portable Rank-1 and Rank-2 safetensors spectral patches (~2.4MB / ~4.7MB)
    patch_meta = {}
    for rk in (1, 2):
        tensors = {}
        for k, spec in svds.items():
            if spec[0] == "2d":
                _, U, S, Vh = spec
                # Store compact factors U*sqrt(S) and sqrt(S)*Vh in bf16
                sq = torch.sqrt(S[:rk].clamp(min=0))
                tensors[f"{k}.A"] = (U[:, :rk] * sq).to(torch.bfloat16).contiguous()
                tensors[f"{k}.B"] = (sq[:, None] * Vh[:rk, :]).to(torch.bfloat16).contiguous()
            else:
                tensors[f"{k}.bias_delta"] = spec[1].to(torch.bfloat16).contiguous()
        p_out = os.path.join(PATCH_DIR, f"{tag}_r{rk}.safetensors")
        save_file(tensors, p_out)
        sz = os.path.getsize(p_out)
        sha = hashlib.sha256(open(p_out, "rb").read()).hexdigest()[:16]
        patch_meta[f"r{rk}"] = {"path": p_out, "bytes": sz, "mb": round(sz / 1e6, 2), "sha256_16": sha}

    stats = {
        "tag": tag,
        "mean_rel_diff": round(sum(rels) / max(1, len(rels)), 6),
        "max_rel_diff": round(max(rels) if rels else 0.0, 6),
        "mean_top1_energy": round(sum(t1s) / max(1, len(t1s)), 4),
        "mean_top2_energy": round(sum(t2s) / max(1, len(t2s)), 4),
        "patches": patch_meta,
    }
    print("STAGE5A_SPECTRAL " + json.dumps(stats), flush=True)
    return svds, stats


def apply_svd_list(model, base_cache: dict, specs_list: list[tuple[dict, int, float]]):
    """Apply one or more (svds, rank, alpha) spectral patches additively on base_cache."""
    import torch

    sd = dict(model.named_parameters())
    all_keys = set()
    for svds, _, _ in specs_list:
        all_keys.update(svds.keys())
    with torch.no_grad():
        for k in all_keys:
            w = base_cache[k].float().to("cuda")
            for svds, rk, alpha in specs_list:
                if k not in svds:
                    continue
                spec = svds[k]
                if spec[0] == "2d":
                    _, U, S, Vh = spec
                    r = min(rk, S.numel())
                    w = w + alpha * ((U[:, :r].to("cuda") * S[:r].to("cuda")) @ Vh[:r, :].to("cuda"))
                else:
                    w = w + alpha * spec[1].to("cuda")
            sd[k].copy_(w.to(device=sd[k].device, dtype=sd[k].dtype))
    return list(all_keys)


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
    os.makedirs(PATCH_DIR, exist_ok=True)
    xbench = [json.loads(l) for l in open(XBENCH_PATH) if l.strip()]
    heldout = [json.loads(l) for l in open(HELDOUT_PATH) if l.strip()]
    base_hold = [json.loads(l) for l in open(os.path.join(S1_DIR, "deepseek_r1_1.5b_heldout.jsonl")) if l.strip()]
    base_xb = [json.loads(l) for l in open(os.path.join(S4A_DIR, "xbench_base_deepseek_1.5b.jsonl")) if l.strip()]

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
    all_sufs = [
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    ]

    svd_nem, st_nem = compute_svd_and_export("nemotron_prorl", base_cache, NEM_DIR, all_sufs, max_rank=2)
    svd_dsr, st_dsr = compute_svd_and_export("deepscaler", base_cache, DSR_DIR, all_sufs, max_rank=2)
    svd_dler, st_dler = compute_svd_and_export("dler_r1", base_cache, DLER_DIR, all_sufs, max_rank=2)

    results = []
    # Evaluate single-model spectral patches + spectral compositions!
    arms = [
        ("deepscaler_r1_a1.5", [(svd_dsr, 1, 1.5)]),
        ("deepscaler_r2_a1.5", [(svd_dsr, 2, 1.5)]),
        ("dler_r1_a1.5", [(svd_dler, 1, 1.5)]),
        ("dler_r2_a1.5", [(svd_dler, 2, 1.5)]),
        ("compose_nemotron_r1_plus_dler_r1", [(svd_nem, 1, 1.2), (svd_dler, 1, 1.0)]),
        ("compose_nemotron_r1_plus_deepscaler_r1", [(svd_nem, 1, 1.0), (svd_dsr, 1, 1.0)]),
    ]
    for name, spec_list in arms:
        keys = apply_svd_list(model, base_cache, spec_list)
        mx, rx = evaluate_set(model, tok, eos_ids, xbench, "xbench", name)
        mx["paired_vs_base"] = mcnemar_exact(base_xb, rx)
        results.append(mx)
        print("STAGE5A_ARM " + json.dumps(mx), flush=True)

        mh, rh = evaluate_set(model, tok, eos_ids, heldout, "heldout", name)
        mh["paired_vs_base"] = mcnemar_exact(base_hold, rh)
        results.append(mh)
        print("STAGE5A_ARM " + json.dumps(mh), flush=True)
        restore(model, base_cache, keys)

    # Full reference evals for DeepScaleR & DLER
    del model, base_cache, svd_nem, svd_dsr, svd_dler
    gc.collect()
    torch.cuda.empty_cache()

    for rname, rdir in [("ref_deepscaler_1.5b", DSR_DIR), ("ref_dler_1.5b", DLER_DIR)]:
        rm = AutoModelForCausalLM.from_pretrained(rdir, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
        rm.eval()
        mx, rx = evaluate_set(rm, tok, eos_ids, xbench, "xbench", rname)
        mx["paired_vs_base"] = mcnemar_exact(base_xb, rx)
        results.append(mx)
        print("STAGE5A_ARM " + json.dumps(mx), flush=True)

        mh, rh = evaluate_set(rm, tok, eos_ids, heldout, "heldout", rname)
        mh["paired_vs_base"] = mcnemar_exact(base_hold, rh)
        results.append(mh)
        print("STAGE5A_ARM " + json.dumps(mh), flush=True)
        del rm
        gc.collect()
        torch.cuda.empty_cache()

    out = {
        "spectral_stats": [st_nem, st_dsr, st_dler],
        "results": results,
    }
    with open(os.path.join(OUT_DIR, "stage5a_summary.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("STAGE5A_ALL_DONE " + json.dumps({"arms": len(results)}), flush=True)


if __name__ == "__main__":
    main()
