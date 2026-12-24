"""Stage 2B worker: Rank-Compression & Circuit-Decomposition Frontier on Heldout (n=64).

Runs two parallel slices via ARM_SET env var across both 1g.24gb MIG slices:
  - ARM_SET=ranks     : r1_all28 (0.065%), r2_all28 (0.13%), r4_all28 (0.26%)
  - ARM_SET=decompose : r8_attn_only, r8_mlp_only, randctrl_r8_all28 (norm-matched control)

All arms scored directly on heldout.jsonl (n=64, max_new_tokens=4096) with exact
paired rescues vs regressions against Stage 1 DeepSeek-R1-Distill-Qwen-1.5B baseline.
"""
import json
import os
import re
import time

WORK = "/work"
BASE_DIR = os.path.join(WORK, "models", "DeepSeek-R1-Distill-Qwen-1.5B")
REF_DIR = os.path.join(WORK, "models", "Nemotron-Research-Reasoning-Qwen-1.5B")
STAGE1_DIR = os.path.join(WORK, "stage1")
OUT_DIR = os.path.join(WORK, "stage2b")
DATA_DIR = "/data"

ARM_SET = os.environ.get("ARM_SET", "ranks")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
HOLD_MAX_TOK = int(os.environ.get("HOLD_MAX_TOK", "4096"))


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
            "Solve this physics problem step by step. "
            "Put your final numerical answer inside \\boxed{}."
        )
    return tok.apply_chat_template(
        [{"role": "user", "content": instr + "\n\n" + item["problem"]}],
        tokenize=False,
        add_generation_prompt=True,
    )


def evaluate_heldout(model, tok, eos_ids, items, save_jsonl: str):
    import torch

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
                max_new_tokens=HOLD_MAX_TOK,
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
            hit_max = (not hit_eos) and (len(raw_ids) >= HOLD_MAX_TOK)
            gen = tok.decode(raw_ids[:n_gen], skip_special_tokens=True)
            verdict, pred, exp = score_item(it, gen)
            lm = loop_metrics(gen)
            recs.append({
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
    with open(save_jsonl, "w") as f:
        for r in recs:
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


def load_ref_tensors(mdir: str) -> dict:
    from safetensors import safe_open

    out = {}
    for fn in sorted(f for f in os.listdir(mdir) if f.endswith(".safetensors")):
        with safe_open(os.path.join(mdir, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def apply_svd_graft(model, base_cache: dict, ref_tensors: dict, layers: list[int], suffixes: list[str], rank: int, random_seed: int | None = None):
    import torch

    total_params = sum(p.numel() for p in model.parameters())
    sd = dict(model.named_parameters())
    touched = []
    eff_params = 0
    gen = torch.Generator(device="cuda").manual_seed(random_seed) if random_seed is not None else None

    for li in layers:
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
                if random_seed is not None:
                    # Exact singular-value-spectrum-matched random rank-r perturbation
                    rU, _ = torch.linalg.qr(torch.randn(w0.shape[0], r, generator=gen, device="cuda"))
                    rV, _ = torch.linalg.qr(torch.randn(w0.shape[1], r, generator=gen, device="cuda"))
                    delta_hat = (rU * S[:r]) @ rV.T
                else:
                    delta_hat = (U[:, :r] * S[:r]) @ Vh[:r, :]
                eff_params += r * (w0.shape[0] + w0.shape[1])
            else:
                if random_seed is not None:
                    rv = torch.randn(delta.shape, generator=gen, device="cuda")
                    delta_hat = rv * (torch.linalg.norm(delta) / max(torch.linalg.norm(rv), 1e-8))
                else:
                    delta_hat = delta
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


def paired_diff(base_recs: list[dict], cand_recs: list[dict]) -> dict:
    bmap = {r["id"]: r["verdict"] for r in base_recs}
    cmap = {r["id"]: r["verdict"] for r in cand_recs}
    rescues = sum(1 for i in bmap if bmap[i] != "correct" and cmap.get(i) == "correct")
    regressions = sum(1 for i in bmap if bmap[i] == "correct" and cmap.get(i) != "correct")
    return {"rescues": rescues, "regressions": regressions, "net": rescues - regressions}


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(OUT_DIR, exist_ok=True)
    heldout = [json.loads(l) for l in open(os.path.join(DATA_DIR, "heldout.jsonl")) if l.strip()]
    base_heldout_recs = [
        json.loads(l) for l in open(os.path.join(STAGE1_DIR, "deepseek_r1_1.5b_heldout.jsonl")) if l.strip()
    ]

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

    attn_sufs = [
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias",
    ]
    mlp_sufs = ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
    all_sufs = attn_sufs + mlp_sufs
    all28 = list(range(28))

    if ARM_SET == "ranks":
        specs = [
            ("graft_all28_r1", all28, all_sufs, 1, None),
            ("graft_all28_r2", all28, all_sufs, 2, None),
            ("graft_all28_r4", all28, all_sufs, 4, None),
        ]
    else:
        specs = [
            ("graft_all28_r8_attn_only", all28, attn_sufs, 8, None),
            ("graft_all28_r8_mlp_only", all28, mlp_sufs, 8, None),
            ("randctrl_all28_r8", all28, all_sufs, 8, 3407),
        ]

    summary_rows = []
    for name, lys, sufs, rk, rseed in specs:
        touched, eff_p, eff_f = apply_svd_graft(model, base_cache, ref_tensors, lys, sufs, rk, random_seed=rseed)
        save_p = os.path.join(OUT_DIR, f"heldout_{name}.jsonl")
        met, recs = evaluate_heldout(model, tok, eos_ids, heldout, save_p)
        row = {
            "name": name,
            "arm_set": ARM_SET,
            "split": "heldout",
            "rank": rk,
            "random_control": rseed is not None,
            "edited_weights": eff_p,
            "edited_frac": eff_f,
            "paired_vs_base": paired_diff(base_heldout_recs, recs),
            **met,
        }
        summary_rows.append(row)
        print("STAGE2B_ARM " + json.dumps({k: v for k, v in row.items() if k != "by_source"}), flush=True)
        restore(model, base_cache, touched)

    out_sum = os.path.join(OUT_DIR, f"stage2b_{ARM_SET}_summary.json")
    with open(out_sum, "w") as f:
        json.dump({"arm_set": ARM_SET, "results": summary_rows}, f, indent=2)
    print(f"STAGE2B_DONE arm_set={ARM_SET} n={len(summary_rows)}", flush=True)


if __name__ == "__main__":
    main()
