"""Stage 6A worker: Full N=198 GPQA-Diamond Validation of Zero-Retraining Spectral Patch Composition.

Validates whether compose_nemotron_r1_plus_dler_r1 (two 2.4 MB Rank-1 patches = 0.136% params)
and compose_nemotron_r2_plus_dler_r2 (0.266% params) + dler_r2_a1.5 (0.133% params) beat
full 100% Nemotron-ProRL (51/198 = 25.8%) and r2_a2.0 (62/198 = 31.3%) across ALL 198
GPQA-Diamond questions with exact paired McNemar statistics.
"""
import json
import math
import os
import re
import time

WORK = "/work"
BASE_DIR = os.path.join(WORK, "models", "DeepSeek-R1-Distill-Qwen-1.5B")
PATCH_DIR = os.path.join(WORK, "patches")
S3A_DIR = os.path.join(WORK, "stage3a")
S4A_DIR = os.path.join(WORK, "stage4a")
OUT_DIR = os.path.join(WORK, "stage6a")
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


def mcnemar_exact(a_recs, b_recs):
    amap = {r["id"]: r["verdict"] == "correct" for r in a_recs}
    bmap = {r["id"]: r["verdict"] == "correct" for r in b_recs}
    rescues = sum(1 for i in amap if (not amap[i]) and bmap.get(i, False))
    regressions = sum(1 for i in amap if amap[i] and (not bmap.get(i, False)))
    n = rescues + regressions
    k = min(rescues, regressions)
    p = min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) * (0.5 ** n)) if n else 1.0
    return {"rescues": rescues, "regressions": regressions, "net": rescues - regressions, "mcnemar_p": round(p, 6)}


def apply_portable_patches(model, base_cache: dict, patch_specs: list[tuple[str, float]]):
    """Apply one or more exported portable .safetensors spectral patches directly on GPU."""
    import torch
    from safetensors import safe_open

    sd = dict(model.named_parameters())
    loaded = []
    touched = set()
    for fname, alpha in patch_specs:
        pt = {}
        with safe_open(os.path.join(PATCH_DIR, fname), framework="pt", device="cpu") as f:
            for k in f.keys():
                pt[k] = f.get_tensor(k)
        loaded.append((pt, alpha))
        for k in pt:
            base_k = k.rsplit(".", 1)[0]
            if base_k in sd:
                touched.add(base_k)

    with torch.no_grad():
        for k in touched:
            w = base_cache[k].float().to("cuda")
            for pt, alpha in loaded:
                if f"{k}.A" in pt and f"{k}.B" in pt:
                    A = pt[f"{k}.A"].float().to("cuda")
                    B = pt[f"{k}.B"].float().to("cuda")
                    w = w + alpha * (A @ B)
                elif f"{k}.bias_delta" in pt:
                    w = w + alpha * pt[f"{k}.bias_delta"].float().to("cuda")
            sd[k].copy_(w.to(device=sd[k].device, dtype=sd[k].dtype))
    return list(touched)


def restore(model, base_cache: dict, keys):
    import torch

    sd = dict(model.named_parameters())
    with torch.no_grad():
        for k in keys:
            sd[k].copy_(base_cache[k].to(device=sd[k].device, dtype=sd[k].dtype))


def eval_gpqa198(model, tok, eos_ids, items, arm_name: str):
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
            out = model.generate(**enc, max_new_tokens=MAX_TOK, do_sample=False, pad_token_id=tok.pad_token_id)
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
                "source": "GPQA-Diamond",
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


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(OUT_DIR, exist_ok=True)
    items = [json.loads(l) for l in open(DATA_PATH) if l.strip()]
    base_recs = [json.loads(l) for l in open(os.path.join(S3A_DIR, "gpqa198_base_deepseek_1.5b.jsonl")) if l.strip()]
    ref_nem = [json.loads(l) for l in open(os.path.join(S3A_DIR, "gpqa198_ref_nemotron_1.5b.jsonl")) if l.strip()]
    r2_a20 = [json.loads(l) for l in open(os.path.join(S4A_DIR, "gpqa198_graft_all28_r2_a2.0.jsonl")) if l.strip()]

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

    arms = [
        ("compose_nem_r1_1.2_plus_dler_r1_1.0", [("nemotron_prorl_r1.safetensors", 1.2), ("dler_r1_r1.safetensors", 1.0)], 0.00136),
        ("compose_nem_r2_1.5_plus_dler_r2_1.0", [("nemotron_prorl_r2.safetensors", 1.5), ("dler_r1_r2.safetensors", 1.0)], 0.00266),
        ("dler_r2_a1.5", [("dler_r1_r2.safetensors", 1.5)], 0.00133),
    ]
    results = []
    for name, pspecs, efrac in arms:
        touched = apply_portable_patches(model, base_cache, pspecs)
        met, recs = eval_gpqa198(model, tok, eos_ids, items, name)
        met["edited_frac"] = efrac
        met["paired_vs_base"] = mcnemar_exact(base_recs, recs)
        met["paired_vs_ref_nemotron"] = mcnemar_exact(ref_nem, recs)
        met["paired_vs_r2_a2.0"] = mcnemar_exact(r2_a20, recs)
        results.append(met)
        print("STAGE6A_ARM " + json.dumps(met), flush=True)
        restore(model, base_cache, touched)

    with open(os.path.join(OUT_DIR, "stage6a_summary.json"), "w") as f:
        json.dump({"n": len(items), "results": results}, f, indent=2)
    print("STAGE6A_ALL_DONE " + json.dumps({"arms": len(results)}), flush=True)


if __name__ == "__main__":
    main()
