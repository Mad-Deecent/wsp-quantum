"""Stage 4A worker: α-Ceiling (GPQA-198) & Cross-Benchmark Generalization (UGPhysics-QM + MATH-500).

Tests:
  Part 1 — GPQA-Diamond N=198 α-ceiling curve (continuing Stage 3A):
    - graft_all28_r1_a1.5  (Rank-1, 0.068%, alpha=1.5)
    - graft_all28_r2_a2.0  (Rank-2, 0.133%, alpha=2.0)
    - graft_all28_r2_a2.5  (Rank-2, 0.133%, alpha=2.5)
    (Paired directly against saved Stage 3A base_deepseek_1.5b & ref_nemotron_1.5b!)
  Part 2 — Cross-benchmark generalization on stage4a_xbench.jsonl (56 UGPhysics-QM + 50 MATH-500 = 106):
    - base_deepseek_1.5b
    - graft_all28_r1_a1.5
    - graft_all28_r2_a1.5
    - graft_all28_r2_a2.0
    - ref_nemotron_1.5b
"""
import gc
import json
import math
import os
import re
import time

WORK = "/work"
BASE_DIR = os.path.join(WORK, "models", "DeepSeek-R1-Distill-Qwen-1.5B")
REF_DIR = os.path.join(WORK, "models", "Nemotron-Research-Reasoning-Qwen-1.5B")
S3A_DIR = os.path.join(WORK, "stage3a")
OUT_DIR = os.path.join(WORK, "stage4a")
GPQA_PATH = "/data/gpqa_full198.jsonl"
XBENCH_PATH = "/data/stage4a_xbench.jsonl"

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
        instr = (
            "Solve this problem step by step. "
            "Put your final answer inside \\boxed{}."
        )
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


def load_ref_tensors(mdir: str) -> dict:
    from safetensors import safe_open

    out = {}
    for fn in sorted(f for f in os.listdir(mdir) if f.endswith(".safetensors")):
        with safe_open(os.path.join(mdir, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def precompute_svd(base_cache: dict, ref_tensors: dict, suffixes: list[str], max_rank: int = 2):
    """Precompute top-2 SVD of ΔW once on GPU so every α sweep is instantaneous."""
    import torch

    svds = {}
    for li in range(28):
        for suf in suffixes:
            k = f"model.layers.{li}.{suf}"
            if k not in base_cache or k not in ref_tensors:
                continue
            w0 = base_cache[k].float().to("cuda")
            wr = ref_tensors[k].float().to("cuda")
            delta = wr - w0
            if w0.ndim == 2:
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                r = min(max_rank, S.numel())
                svds[k] = ("2d", U[:, :r].cpu(), S[:r].cpu(), Vh[:r, :].cpu())
            else:
                svds[k] = ("1d", delta.cpu())
    return svds


def apply_svd(model, base_cache: dict, svds: dict, rank: int, alpha: float):
    import torch

    sd = dict(model.named_parameters())
    with torch.no_grad():
        for k, spec in svds.items():
            w0 = base_cache[k].float().to("cuda")
            if spec[0] == "2d":
                _, U, S, Vh = spec
                r = min(rank, S.numel())
                delta_hat = alpha * ((U[:, :r].to("cuda") * S[:r].to("cuda")) @ Vh[:r, :].to("cuda"))
            else:
                delta_hat = alpha * spec[1].to("cuda")
            sd[k].copy_((w0 + delta_hat).to(device=sd[k].device, dtype=sd[k].dtype))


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
    gpqa = [json.loads(l) for l in open(GPQA_PATH) if l.strip()]
    xbench = [json.loads(l) for l in open(XBENCH_PATH) if l.strip()]
    base_gpqa_recs = [json.loads(l) for l in open(os.path.join(S3A_DIR, "gpqa198_base_deepseek_1.5b.jsonl")) if l.strip()]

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
    ref_tensors = load_ref_tensors(REF_DIR)
    all_sufs = [
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    ]
    svds = precompute_svd(base_cache, ref_tensors, all_sufs, max_rank=2)
    del ref_tensors
    gc.collect()
    print(f"[stage4a] precomputed top-2 SVD for {len(svds)} tensors", flush=True)

    summary = []

    # Part 1: Cross-benchmark baseline (UGPhysics-QM 56 + MATH-500 50 = 106)
    m_xb_base, recs_xb_base = evaluate_set(model, tok, eos_ids, xbench, "xbench", "base_deepseek_1.5b")
    summary.append(m_xb_base)
    print("STAGE4A_ARM " + json.dumps(m_xb_base), flush=True)

    # Part 2: Sweep α on Rank-1 and Rank-2 across GPQA-198 AND xbench!
    for name, rk, alpha, do_gpqa, do_xbench in [
        ("graft_all28_r1_a1.5", 1, 1.5, True, True),
        ("graft_all28_r2_a1.5", 2, 1.5, False, True),  # GPQA-198 already measured in Stage 3A (56/198=28.3%)!
        ("graft_all28_r2_a2.0", 2, 2.0, True, True),
        ("graft_all28_r2_a2.5", 2, 2.5, True, False),
    ]:
        apply_svd(model, base_cache, svds, rk, alpha)
        if do_xbench:
            m, r = evaluate_set(model, tok, eos_ids, xbench, "xbench", name)
            m["paired_vs_base"] = mcnemar_exact(recs_xb_base, r)
            summary.append(m)
            print("STAGE4A_ARM " + json.dumps(m), flush=True)
        if do_gpqa:
            m, r = evaluate_set(model, tok, eos_ids, gpqa, "gpqa198", name)
            m["paired_vs_base"] = mcnemar_exact(base_gpqa_recs, r)
            summary.append(m)
            print("STAGE4A_ARM " + json.dumps(m), flush=True)
        restore(model, base_cache, list(svds.keys()))

    # Part 3: Full Nemotron-ProRL reference on xbench
    del model, base_cache, svds
    gc.collect()
    torch.cuda.empty_cache()
    ref_model = AutoModelForCausalLM.from_pretrained(
        REF_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    ref_model.eval()
    m_xb_ref, recs_xb_ref = evaluate_set(ref_model, tok, eos_ids, xbench, "xbench", "ref_nemotron_1.5b")
    m_xb_ref["paired_vs_base"] = mcnemar_exact(recs_xb_base, recs_xb_ref)
    summary.append(m_xb_ref)
    print("STAGE4A_ARM " + json.dumps(m_xb_ref), flush=True)

    with open(os.path.join(OUT_DIR, "stage4a_summary.json"), "w") as f:
        json.dump({"results": summary}, f, indent=2)
    print("STAGE4A_ALL_DONE " + json.dumps({"arms": len(summary)}), flush=True)


if __name__ == "__main__":
    main()
