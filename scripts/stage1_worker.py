"""Stage 1 worker: Quantum-Proxy WSP Baseline + Mechanistic Weight-Diff Census.

Runs on a 1g.24gb MIG slice in wsp-experiments:
  1. Downloads/caches BF16 safetensors for the matched 1.78B Qwen2 pair:
       - deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B  (WSP target)
       - nvidia/Nemotron-Research-Reasoning-Qwen-1.5B (ProRL STEM/Physics reference)
  2. Evaluates BOTH models on practice.jsonl (24) and heldout.jsonl (64)
     covering GPQA-Diamond (MCQ) and UGPhysics QuantumMechanics (numeric),
     using fixed left-padding slice + strict last-\\boxed{} / MCQ extraction +
     Exp-8 tail-loop telemetry.
  3. Computes full 28-layer mechanistic weight-diff census (W_Nemotron - W_DeepSeek):
     per-tensor relative Frobenius delta, SVD top-k energy concentration, and top
     changed MLP down_proj columns — saved to /work/analysis/weight_diff_census.json.
"""
import gc
import json
import os
import re
import time

WORK = "/work"
MODELS_DIR = os.path.join(WORK, "models")
OUT_DIR = os.path.join(WORK, "stage1")
ANALYSIS_DIR = os.path.join(WORK, "analysis")
DATA_DIR = "/data"

TARGET_REPO = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
REF_REPO = "nvidia/Nemotron-Research-Reasoning-Qwen-1.5B"
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "4096"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))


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
    text = re.sub(r"\s*([+\-*/=^,()\[\]])\s*", r"\1", text)
    return text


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
    """Extract final A/B/C/D answer from last \\boxed{...} or explicit final-answer cue."""
    boxed = extract_last_boxed(text)
    if boxed:
        m = re.search(r"\b([A-Da-d])\b", boxed)
        if m:
            return m.group(1).upper()
        c = re.sub(r"[^A-Da-d]", "", boxed)
        if len(c) == 1:
            return c.upper()
    # Look after </think> if present, else last 400 chars
    after = text.split("</think>")[-1] if "</think>" in text else text[-400:]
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
    else:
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
            tol = max(1e-4, 1e-3 * abs(ef))
            if abs(pf - ef) <= tol:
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


def make_prompt(tokenizer, item: dict) -> str:
    if item["kind"] == "mcq":
        instr = (
            "Solve this graduate-level STEM problem step by step. "
            "Put only the final option letter (A, B, C, or D) inside \\boxed{}."
        )
    else:
        instr = (
            "Solve this physics problem step by step. "
            "Put your final numerical answer inside \\boxed{}."
        )
    msgs = [
        {"role": "user", "content": instr + "\n\n" + item["problem"]},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def download_model(repo_id: str, local_name: str) -> str:
    from huggingface_hub import snapshot_download

    dest = os.path.join(MODELS_DIR, local_name)
    os.makedirs(dest, exist_ok=True)
    if os.path.exists(os.path.join(dest, "config.json")) and any(
        f.endswith(".safetensors") for f in os.listdir(dest)
    ):
        print(f"[download] {local_name} already cached at {dest}", flush=True)
        return dest
    t0 = time.time()
    print(f"[download] pulling {repo_id} -> {dest}...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=dest,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "tokenizer*"],
    )
    print(f"[download] {local_name} ready in {time.time() - t0:.1f}s", flush=True)
    return dest


def eval_model(model_dir: str, tag: str, splits: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    print(f"\n[eval] loading {tag} from {model_dir} (bf16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    print(f"[eval] {tag} loaded in {time.time() - t0:.1f}s (eos={tok.eos_token_id}, pad={tok.pad_token_id})", flush=True)

    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)
    eos_ids.discard(None)

    all_summaries = {}
    for split_name, items in splits.items():
        out_path = os.path.join(OUT_DIR, f"{tag}_{split_name}.jsonl")
        if os.path.exists(out_path):
            os.remove(out_path)
        recs = []
        ts = time.time()
        for bs in range(0, len(items), BATCH_SIZE):
            batch = items[bs : bs + BATCH_SIZE]
            prompts = [make_prompt(tok, it) for it in batch]
            enc = tok(prompts, padding=True, return_tensors="pt").to("cuda")
            prompt_len = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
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
                hit_max = (not hit_eos) and (len(raw_ids) >= MAX_NEW_TOKENS)
                gen = tok.decode(raw_ids[:n_gen], skip_special_tokens=True)
                verdict, pred, exp = score_item(it, gen)
                lm = loop_metrics(gen)
                recs.append({
                    "id": it["id"],
                    "source": it["source"],
                    "kind": it["kind"],
                    "verdict": verdict,
                    "predicted": pred,
                    "expected": exp,
                    "gen_tokens": n_gen,
                    "hit_eos": hit_eos,
                    "hit_max_tokens": hit_max,
                    "closed_think": "</think>" in gen,
                    **lm,
                    "full_text": gen,
                })
            with open(out_path, "a") as f:
                for r in recs[-len(batch):]:
                    f.write(json.dumps(r) + "\n")
                f.flush()
            print(
                f"  [{tag}/{split_name}] {min(bs + BATCH_SIZE, len(items))}/{len(items)} "
                f"elapsed={time.time() - ts:.0f}s "
                f"c={sum(r['verdict']=='correct' for r in recs)} "
                f"w={sum(r['verdict']=='wrong' for r in recs)} "
                f"m={sum(r['verdict']=='missing' for r in recs)} "
                f"max={sum(r['hit_max_tokens'] for r in recs)} "
                f"loop={sum(r['is_looping'] for r in recs)}",
                flush=True,
            )

        by_source = {}
        for src in sorted(set(r["source"] for r in recs)):
            sr = [r for r in recs if r["source"] == src]
            by_source[src] = {
                "n": len(sr),
                "correct": sum(r["verdict"] == "correct" for r in sr),
                "wrong": sum(r["verdict"] == "wrong" for r in sr),
                "missing": sum(r["verdict"] == "missing" for r in sr),
                "acc": round(sum(r["verdict"] == "correct" for r in sr) / len(sr), 4),
                "hit_max": sum(r["hit_max_tokens"] for r in sr),
                "looping": sum(r["is_looping"] for r in sr),
                "median_tokens": sorted(r["gen_tokens"] for r in sr)[len(sr) // 2],
            }
        all_summaries[split_name] = {
            "n": len(recs),
            "acc": round(sum(r["verdict"] == "correct" for r in recs) / len(recs), 4),
            "correct": sum(r["verdict"] == "correct" for r in recs),
            "wrong": sum(r["verdict"] == "wrong" for r in recs),
            "missing": sum(r["verdict"] == "missing" for r in recs),
            "hit_max": sum(r["hit_max_tokens"] for r in recs),
            "looping": sum(r["is_looping"] for r in recs),
            "closed_think": sum(r["closed_think"] for r in recs),
            "median_tokens": sorted(r["gen_tokens"] for r in recs)[len(recs) // 2],
            "wall_s": round(time.time() - ts, 1),
            "by_source": by_source,
        }
        print("SPLIT_DONE " + json.dumps({"tag": tag, "split": split_name, **all_summaries[split_name]}), flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return all_summaries


def compute_weight_diff_census(base_dir: str, ref_dir: str):
    """Layer-by-layer mechanistic diff W_Nemotron - W_DeepSeek on GPU."""
    import torch
    from safetensors import safe_open

    t0 = time.time()
    print("\n[diff] computing mechanistic weight-diff census (Nemotron - DeepSeek)...", flush=True)

    def load_all_tensors(mdir):
        files = sorted(f for f in os.listdir(mdir) if f.endswith(".safetensors"))
        tensors = {}
        for fn in files:
            with safe_open(os.path.join(mdir, fn), framework="pt", device="cpu") as f:
                for k in f.keys():
                    tensors[k] = f.get_tensor(k)
        return tensors

    w_base = load_all_tensors(base_dir)
    w_ref = load_all_tensors(ref_dir)
    common = sorted(set(w_base) & set(w_ref))
    print(f"[diff] common tensors={len(common)} (base={len(w_base)}, ref={len(w_ref)})", flush=True)

    rows = []
    top_mlp_cols = []
    for k in common:
        a = w_base[k].float().to("cuda")
        b = w_ref[k].float().to("cuda")
        if a.shape != b.shape:
            continue
        d = b - a
        base_norm = float(torch.linalg.norm(a).item())
        diff_norm = float(torch.linalg.norm(d).item())
        rel = diff_norm / base_norm if base_norm > 0 else 0.0
        entry = {
            "name": k,
            "shape": list(a.shape),
            "base_norm": round(base_norm, 4),
            "diff_norm": round(diff_norm, 4),
            "rel_diff": round(rel, 6),
        }
        # SVD energy concentration on 2D projection matrices
        if a.ndim == 2 and min(a.shape) <= 4096 and diff_norm > 0:
            s = torch.linalg.svdvals(d)
            e_tot = float((s ** 2).sum().item())
            if e_tot > 0:
                entry["top1_energy"] = round(float((s[:1] ** 2).sum().item() / e_tot), 4)
                entry["top8_energy"] = round(float((s[:8] ** 2).sum().item() / e_tot), 4)
                entry["top32_energy"] = round(float((s[:32] ** 2).sum().item() / e_tot), 4)
                entry["eff_rank"] = round(float((s.sum().item() ** 2) / e_tot), 1)
            if "mlp.down_proj.weight" in k:
                # Output columns of down_proj (dim 1 = hidden neurons in intermediate size)
                col_norms = torch.linalg.norm(d, dim=0)
                vals, idxs = torch.topk(col_norms, k=min(16, col_norms.numel()))
                top_mlp_cols.append({
                    "layer_tensor": k,
                    "top16_neuron_idx": idxs.cpu().tolist(),
                    "top16_col_diff_norm": [round(float(v), 5) for v in vals.cpu().tolist()],
                    "median_col_diff_norm": round(float(col_norms.median().item()), 5),
                })
        rows.append(entry)
        del a, b, d

    # Aggregate by layer index and module type
    by_layer = {}
    for r in rows:
        m = re.search(r"layers\.(\d+)\.(self_attn|mlp)\.([a-z_]+)", r["name"])
        if m:
            ly = int(m.group(1))
            comp = f"{m.group(2)}.{m.group(3)}"
            by_layer.setdefault(ly, {})[comp] = r["rel_diff"]

    top_rel = sorted(rows, key=lambda r: -r["rel_diff"])[:20]
    census = {
        "target": TARGET_REPO,
        "reference": REF_REPO,
        "num_common_tensors": len(common),
        "elapsed_s": round(time.time() - t0, 1),
        "top20_by_rel_diff": top_rel,
        "by_layer_rel_diff": by_layer,
        "top_mlp_down_proj_neurons": top_mlp_cols,
        "all_tensors": rows,
    }
    out_path = os.path.join(ANALYSIS_DIR, "weight_diff_census.json")
    with open(out_path, "w") as f:
        json.dump(census, f, indent=2)
    print(
        "DIFF_DONE "
        + json.dumps({
            "elapsed_s": census["elapsed_s"],
            "top5": [(r["name"], r["rel_diff"], r.get("top8_energy")) for r in top_rel[:5]],
        }),
        flush=True,
    )


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    os.makedirs(os.path.join(WORK, "tmp"), exist_ok=True)
    os.makedirs(os.path.join(WORK, "hf"), exist_ok=True)

    splits = {
        "practice": [json.loads(l) for l in open(os.path.join(DATA_DIR, "practice.jsonl")) if l.strip()],
        "heldout": [json.loads(l) for l in open(os.path.join(DATA_DIR, "heldout.jsonl")) if l.strip()],
    }
    print(f"[stage1] splits loaded: practice={len(splits['practice'])}, heldout={len(splits['heldout'])}", flush=True)

    base_dir = download_model(TARGET_REPO, "DeepSeek-R1-Distill-Qwen-1.5B")
    ref_dir = download_model(REF_REPO, "Nemotron-Research-Reasoning-Qwen-1.5B")

    s_base = eval_model(base_dir, "deepseek_r1_1.5b", splits)
    s_ref = eval_model(ref_dir, "nemotron_prorl_1.5b", splits)
    compute_weight_diff_census(base_dir, ref_dir)

    summary = {"target": s_base, "reference": s_ref, "max_new_tokens": MAX_NEW_TOKENS}
    with open(os.path.join(OUT_DIR, "stage1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("STAGE1_ALL_DONE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
