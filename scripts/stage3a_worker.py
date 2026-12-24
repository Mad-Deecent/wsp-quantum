"""Stage 3A worker: Full N=198 GPQA-Diamond Validation + Rank-1/Rank-2 & Scaling α Sweep.

Tests whether Rank-2 (0.133% params) beating Full Nemotron-ProRL holds across ALL 198
GPQA-Diamond questions with exact paired McNemar statistics, plus tests Rank-1 (0.068%)
and Rank-2 scaled by alpha=1.5.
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
OUT_DIR = os.path.join(WORK, "stage3a")
DATA_PATH = "/data/gpqa_full198.jsonl"

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
MAX_TOK = int(os.environ.get("MAX_TOK", "4096"))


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


def score_mcq(item: dict, text: str):
    pred = extract_mcq_letter(text)
    exp = str(item["answer"]).strip().upper()
    if not pred:
        return "missing", "", exp
    return ("correct" if pred == exp else "wrong"), pred, exp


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
    instr = (
        "Solve this graduate-level STEM problem step by step. "
        "Put only the final option letter (A, B, C, or D) inside \\boxed{}."
    )
    return tok.apply_chat_template(
        [{"role": "user", "content": instr + "\n\n" + item["problem"]}],
        tokenize=False,
        add_generation_prompt=True,
    )


def evaluate_all(model, tok, eos_ids, items, arm_name: str):
    import torch

    save_path = os.path.join(OUT_DIR, f"gpqa198_{arm_name}.jsonl")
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
            verdict, pred, exp = score_mcq(it, gen)
            lm = loop_metrics(gen)
            chunk.append({
                "id": it["id"],
                "source": "GPQA-Diamond-198",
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
        if (bs // BATCH_SIZE + 1) % 4 == 0 or bs + BATCH_SIZE >= len(items):
            print(
                f"  [{arm_name}] {len(recs)}/{len(items)} elapsed={time.time()-t0:.0f}s "
                f"c={sum(r['verdict']=='correct' for r in recs)} "
                f"w={sum(r['verdict']=='wrong' for r in recs)} "
                f"m={sum(r['verdict']=='missing' for r in recs)} "
                f"loop={sum(r['is_looping'] for r in recs)}",
                flush=True,
            )
    return {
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
    }, recs


def mcnemar_exact(b_recs, c_recs):
    bmap = {r["id"]: r["verdict"] == "correct" for r in b_recs}
    cmap = {r["id"]: r["verdict"] == "correct" for r in c_recs}
    rescues = sum(1 for i in bmap if (not bmap[i]) and cmap.get(i, False))
    regressions = sum(1 for i in bmap if bmap[i] and (not cmap.get(i, False)))
    n = rescues + regressions
    if n == 0:
        p = 1.0
    else:
        k = min(rescues, regressions)
        tail = sum(math.comb(n, j) for j in range(0, k + 1)) * (0.5 ** n)
        p = min(1.0, 2.0 * tail)
    return {"rescues": rescues, "regressions": regressions, "net": rescues - regressions, "mcnemar_p": round(p, 6)}


def load_ref_tensors(mdir: str) -> dict:
    from safetensors import safe_open

    out = {}
    for fn in sorted(f for f in os.listdir(mdir) if f.endswith(".safetensors")):
        with safe_open(os.path.join(mdir, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def apply_svd_graft(model, base_cache: dict, ref_tensors: dict, suffixes: list[str], rank: int, alpha: float = 1.0):
    import torch

    total_params = sum(p.numel() for p in model.parameters())
    sd = dict(model.named_parameters())
    touched = []
    eff_params = 0
    for li in range(28):
        for suf in suffixes:
            k = f"model.layers.{li}.{suf}"
            if k not in sd or k not in ref_tensors or k not in base_cache:
                continue
            w0 = base_cache[k].float().to("cuda")
            wr = ref_tensors[k].float().to("cuda")
            delta = wr - w0
            if w0.ndim == 2:
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                r = min(rank, S.numel())
                delta_hat = alpha * ((U[:, :r] * S[:r]) @ Vh[:r, :])
                eff_params += r * (w0.shape[0] + w0.shape[1])
            else:
                delta_hat = alpha * delta
                eff_params += w0.numel()
            with torch.no_grad():
                sd[k].copy_((w0 + delta_hat).to(device=sd[k].device, dtype=sd[k].dtype))
            touched.append(k)
    return touched, eff_params, round(eff_params / total_params, 6)


def restore(model, base_cache: dict, keys: list[str]):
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
    print(f"[stage3a] loaded {len(items)} full GPQA-Diamond items", flush=True)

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

    summary = []

    # 1. Baseline (N=198)
    m_base, recs_base = evaluate_all(model, tok, eos_ids, items, "base_deepseek_1.5b")
    m_base["edited_frac"] = 0.0
    summary.append(m_base)
    print("STAGE3A_ARM " + json.dumps(m_base), flush=True)

    # 2. Rank-1 (0.068%), Rank-2 (0.133%), Rank-2 alpha=1.5
    for name, rk, alpha in [
        ("graft_all28_r1", 1, 1.0),
        ("graft_all28_r2", 2, 1.0),
        ("graft_all28_r2_a1.5", 2, 1.5),
    ]:
        touched, eff_p, eff_f = apply_svd_graft(model, base_cache, ref_tensors, all_sufs, rk, alpha=alpha)
        met, recs = evaluate_all(model, tok, eos_ids, items, name)
        met["edited_weights"] = eff_p
        met["edited_frac"] = eff_f
        met["alpha"] = alpha
        met["paired_vs_base"] = mcnemar_exact(recs_base, recs)
        summary.append(met)
        print("STAGE3A_ARM " + json.dumps(met), flush=True)
        restore(model, base_cache, touched)

    # 3. Full Nemotron-ProRL reference (N=198)
    del model, base_cache, ref_tensors
    gc.collect()
    torch.cuda.empty_cache()

    ref_model = AutoModelForCausalLM.from_pretrained(
        REF_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    ref_model.eval()
    m_ref, recs_ref = evaluate_all(ref_model, tok, eos_ids, items, "ref_nemotron_1.5b")
    m_ref["edited_frac"] = 1.0
    m_ref["paired_vs_base"] = mcnemar_exact(recs_base, recs_ref)
    summary.append(m_ref)
    print("STAGE3A_ARM " + json.dumps(m_ref), flush=True)

    with open(os.path.join(OUT_DIR, "stage3a_summary.json"), "w") as f:
        json.dump({"n": len(items), "results": summary}, f, indent=2)
    print("STAGE3A_ALL_DONE " + json.dumps({"n": len(items), "arms": len(summary)}), flush=True)


if __name__ == "__main__":
    main()
