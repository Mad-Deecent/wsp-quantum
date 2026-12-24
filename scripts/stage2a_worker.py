"""Stage 2A worker: Pure MIT Exp-8 Loop-Direction Ablation + Mechanistic Sparse ΔW Graft.

Runs offline on a 1g.24gb MIG slice in wsp-experiments against DeepSeek-R1-Distill-Qwen-1.5B:
  Part 1 (Pure single-model Exp-8 WSP — ZERO reference weights, ZERO gradients):
    - Harvests contrastive residual activations on practice looping tails vs productive prefixes.
    - Localizes per-layer loop direction d_l and top-64 MLP down_proj writer columns.
    - Sweeps targeted rank-1/top-64 direction ablation + norm-matched random control on practice.
  Part 2 (Mechanistic sparse ΔW circuit graft from Nemotron-ProRL-1.5B):
    - Tests L17 v_proj rank-8, L14-19 attn KV rank-8, L14-19 all rank-8, L14-19 full,
      and all-layers rank-8 SVD grafts on practice.
  Part 3 (Private Held-out Verification, n=64, max_new_tokens=4096):
    - Evaluates best pure Exp-8 ablation, its random control, and best sparse ΔW graft
      on private heldout.jsonl with exact paired rescues vs regressions against Stage 1 baseline.
"""
import copy
import gc
import json
import os
import re
import time

WORK = "/work"
BASE_DIR = os.path.join(WORK, "models", "DeepSeek-R1-Distill-Qwen-1.5B")
REF_DIR = os.path.join(WORK, "models", "Nemotron-Research-Reasoning-Qwen-1.5B")
STAGE1_DIR = os.path.join(WORK, "stage1")
OUT_DIR = os.path.join(WORK, "stage2a")
DATA_DIR = "/data"

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
PRAC_MAX_TOK = int(os.environ.get("PRAC_MAX_TOK", "2048"))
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


def evaluate_split(model, tok, eos_ids, items, max_new: int, save_jsonl: str | None = None):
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
                max_new_tokens=max_new,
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
            hit_max = (not hit_eos) and (len(raw_ids) >= max_new)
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
    if save_jsonl:
        with open(save_jsonl, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
            f.flush()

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


def harvest_loop_directions(model, tok, practice_items):
    """Harvest contrastive loop directions d_l = norm(mean(h_loop) - mean(h_prod)) on practice traces."""
    import torch

    prac_s1 = {
        r["id"]: r
        for r in map(json.loads, open(os.path.join(STAGE1_DIR, "deepseek_r1_1.5b_practice.jsonl")))
    }
    item_by_id = {it["id"]: it for it in practice_items}

    loop_texts = []
    prod_texts = []
    for cid, r in prac_s1.items():
        full = r.get("full_text", "")
        prompt = make_prompt(tok, item_by_id[cid])
        if r.get("is_looping") and r.get("uniq_4gram_ratio_tail", 1.0) < 0.5:
            # Take prefix + tail containing active loop (cap total tokens cleanly)
            ids = tok(prompt + full, add_special_tokens=False)["input_ids"]
            if len(ids) > 1024:
                loop_texts.append(ids[-768:])
            if len(ids) > 512:
                prod_texts.append(ids[len(tok(prompt, add_special_tokens=False)["input_ids"]) :][:384])
        elif r.get("closed_think"):
            ids = tok(prompt + full, add_special_tokens=False)["input_ids"]
            p_len = len(tok(prompt, add_special_tokens=False)["input_ids"])
            prod_texts.append(ids[p_len : p_len + 384])

    print(f"[exp8] harvesting contrastive activations: n_loop={len(loop_texts)}, n_prod={len(prod_texts)}", flush=True)
    n_layers = len(model.model.layers)
    hidden_size = model.config.hidden_size
    sum_loop = [torch.zeros(hidden_size, dtype=torch.float32, device="cuda") for _ in range(n_layers)]
    cnt_loop = [0] * n_layers
    sum_prod = [torch.zeros(hidden_size, dtype=torch.float32, device="cuda") for _ in range(n_layers)]
    cnt_prod = [0] * n_layers

    mode = {"kind": "loop"}
    hooks = []

    def make_hook(li):
        def fn(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out  # [B, T, D]
            # Use last 128 tokens of window for loop, all tokens for prod
            seg = h[:, -128:, :].float() if mode["kind"] == "loop" else h[:, 32:, :].float()
            if seg.shape[1] == 0:
                return
            v = seg.reshape(-1, hidden_size).sum(dim=0)
            n = seg.shape[0] * seg.shape[1]
            if mode["kind"] == "loop":
                sum_loop[li] += v
                cnt_loop[li] += n
            else:
                sum_prod[li] += v
                cnt_prod[li] += n
        return fn

    for li in range(n_layers):
        hooks.append(model.model.layers[li].register_forward_hook(make_hook(li)))

    with torch.no_grad():
        mode["kind"] = "loop"
        for seq in loop_texts[:10]:
            t = torch.tensor([seq], dtype=torch.long, device="cuda")
            model(input_ids=t)
        mode["kind"] = "prod"
        for seq in prod_texts[:12]:
            if len(seq) < 40:
                continue
            t = torch.tensor([seq], dtype=torch.long, device="cuda")
            model(input_ids=t)

    for hk in hooks:
        hk.remove()

    dirs = {}
    layer_norms = {}
    for li in range(n_layers):
        if cnt_loop[li] > 0 and cnt_prod[li] > 0:
            diff = (sum_loop[li] / cnt_loop[li]) - (sum_prod[li] / cnt_prod[li])
            nm = float(torch.linalg.norm(diff).item())
            layer_norms[li] = round(nm, 4)
            dirs[li] = (diff / max(nm, 1e-8)).detach().cpu()
    print("[exp8] residual loop-diff norms by layer (top 8):", sorted(layer_norms.items(), key=lambda kv: -kv[1])[:8], flush=True)
    return dirs, layer_norms


def apply_loop_ablation(model, base_cache: dict, dirs: dict, layers: list[int], top_k_cols: int | None, strength: float, random_seed: int | None = None):
    """Edit mlp.down_proj output columns along loop direction d_l (returns edited weight count)."""
    import torch

    total_params = sum(p.numel() for p in model.parameters())
    edited_weights = 0
    gen = torch.Generator(device="cuda").manual_seed(random_seed) if random_seed is not None else None

    for li in layers:
        name = f"model.layers.{li}.mlp.down_proj.weight"
        param = model.model.layers[li].mlp.down_proj.weight
        w0 = base_cache[name].float().to("cuda")  # [hidden, inter]
        d = dirs[li].float().to("cuda")  # unit vector [hidden]
        if random_seed is not None:
            r = torch.randn(d.shape, generator=gen, device="cuda", dtype=torch.float32)
            # Orthogonalize to true loop direction so control is strictly independent
            r = r - torch.dot(r, d) * d
            d = r / torch.linalg.norm(r)

        # Projection of each column onto d: proj[j] = d^T W[:, j]
        proj = torch.matmul(d, w0)  # [inter]
        w_new = w0.clone()
        if top_k_cols is not None:
            # Top-k positive writers of loop direction (exact MIT Exp-8 style)
            _, idxs = torch.topk(proj, k=min(top_k_cols, proj.numel()))
            # Subtract strength * outer(d, proj[idxs]) from selected columns
            w_new[:, idxs] -= strength * torch.outer(d, proj[idxs])
            edited_weights += w0.shape[0] * idxs.numel()
        else:
            w_new -= strength * torch.outer(d, proj)
            edited_weights += w0.numel()
        with torch.no_grad():
            param.copy_(w_new.to(param.dtype))
    return edited_weights, round(edited_weights / total_params, 6)


def restore_from_cache(model, base_cache: dict, keys: list[str] | None = None):
    import torch

    sd = dict(model.named_parameters())
    target_keys = keys if keys is not None else list(base_cache.keys())
    with torch.no_grad():
        for k in target_keys:
            if k in sd and k in base_cache:
                sd[k].copy_(base_cache[k].to(device=sd[k].device, dtype=sd[k].dtype))


def load_ref_tensors(mdir: str) -> dict:
    from safetensors import safe_open

    out = {}
    for fn in sorted(f for f in os.listdir(mdir) if f.endswith(".safetensors")):
        with safe_open(os.path.join(mdir, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def apply_sparse_graft(model, base_cache: dict, ref_tensors: dict, layers: list[int], suffixes: list[str], rank: int | None):
    """Apply W_base + SVD_rank(W_ref - W_base) on selected layers/tensors."""
    import torch

    total_params = sum(p.numel() for p in model.parameters())
    sd = dict(model.named_parameters())
    touched_keys = []
    effective_params = 0
    for li in layers:
        for suf in suffixes:
            k = f"model.layers.{li}.{suf}"
            if k not in sd or k not in ref_tensors or k not in base_cache:
                continue
            w0 = base_cache[k].float().to("cuda")
            wr = ref_tensors[k].float().to("cuda")
            delta = wr - w0
            if rank is not None and w0.ndim == 2:
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                r = min(rank, S.numel())
                delta_hat = (U[:, :r] * S[:r]) @ Vh[:r, :]
                effective_params += r * (w0.shape[0] + w0.shape[1])
            else:
                delta_hat = delta
                effective_params += w0.numel()
            with torch.no_grad():
                sd[k].copy_((w0 + delta_hat).to(device=sd[k].device, dtype=sd[k].dtype))
            touched_keys.append(k)
    return touched_keys, effective_params, round(effective_params / total_params, 6)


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
    res_jsonl = os.path.join(OUT_DIR, "stage2a_results.jsonl")
    if os.path.exists(res_jsonl):
        os.replace(res_jsonl, res_jsonl + ".prev-" + str(int(time.time())))

    practice = [json.loads(l) for l in open(os.path.join(DATA_DIR, "practice.jsonl")) if l.strip()]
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

    # Keep exact CPU copy of original weights for bit-identical restore between edits
    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
    results = []

    def record(entry):
        results.append(entry)
        with open(res_jsonl, "a") as f:
            f.write(json.dumps(entry) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print("STAGE2A_ARM " + json.dumps({k: v for k, v in entry.items() if k != "by_source"}), flush=True)

    # 0. Practice baseline at PRAC_MAX_TOK (exact apples-to-apples screening baseline)
    m0, _ = evaluate_split(model, tok, eos_ids, practice, PRAC_MAX_TOK)
    record({"name": "baseline_practice", "family": "baseline", "split": "practice", "max_tok": PRAC_MAX_TOK, "edited_frac": 0.0, **m0})

    # Part 1: Pure Single-Model Exp-8 Loop-Direction Ablation (ZERO reference weights!)
    dirs, layer_norms = harvest_loop_directions(model, tok, practice)
    top_layers = [ly for ly, _ in sorted(layer_norms.items(), key=lambda kv: -kv[1]) if 10 <= ly <= 24][:4]
    print(f"[exp8] auto-localized top mid-late loop layers: {top_layers}", flush=True)

    exp8_specs = [
        ("exp8_L15_19_top64_s2", [15, 19], 64, 2.0, None),
        ("exp8_L15_19_top64_s4", [15, 19], 64, 4.0, None),
        ("exp8_L15_19_full_s2", [15, 19], None, 2.0, None),
        ("exp8_auto4_top64_s2", top_layers, 64, 2.0, None),
        ("exp8_auto4_full_s1.5", top_layers, None, 1.5, None),
        ("exp8_L14_19_full_s1", [14, 15, 16, 17, 18, 19], None, 1.0, None),
        ("exp8_control_rand_L15_19_top64_s2", [15, 19], 64, 2.0, 3407),
    ]
    exp8_scores = []
    for name, lys, tk, strength, rseed in exp8_specs:
        edited_n, edited_frac = apply_loop_ablation(model, base_cache, dirs, lys, tk, strength, random_seed=rseed)
        met, _ = evaluate_split(model, tok, eos_ids, practice, PRAC_MAX_TOK)
        entry = {
            "name": name,
            "family": "exp8_control" if rseed is not None else "exp8_ablation",
            "split": "practice",
            "max_tok": PRAC_MAX_TOK,
            "layers": lys,
            "top_k_cols": tk,
            "strength": strength,
            "edited_weights": edited_n,
            "edited_frac": edited_frac,
            **met,
        }
        record(entry)
        if rseed is None:
            exp8_scores.append((met["acc"], -met["looping"], -met["hit_max"], name, lys, tk, strength))
        restore_from_cache(model, base_cache, [f"model.layers.{li}.mlp.down_proj.weight" for li in lys])

    # Part 2: Mechanistic Sparse ΔW Circuit Grafts (Nemotron - DeepSeek)
    ref_tensors = load_ref_tensors(REF_DIR)
    all_proj = [
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias",
        "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    ]
    kv_only = ["self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.k_proj.bias", "self_attn.v_proj.bias"]
    graft_specs = [
        ("graft_L17_vproj_r8", [17], ["self_attn.v_proj.weight", "self_attn.v_proj.bias"], 8),
        ("graft_L14_19_kv_r8", [14, 15, 16, 17, 18, 19], kv_only, 8),
        ("graft_L14_19_all_r8", [14, 15, 16, 17, 18, 19], all_proj, 8),
        ("graft_L14_19_full", [14, 15, 16, 17, 18, 19], all_proj, None),
        ("graft_all28_r8", list(range(28)), all_proj, 8),
        ("graft_all28_kv_full", list(range(28)), kv_only, None),
    ]
    graft_scores = []
    for name, lys, sufs, rk in graft_specs:
        touched, eff_p, eff_frac = apply_sparse_graft(model, base_cache, ref_tensors, lys, sufs, rk)
        met, _ = evaluate_split(model, tok, eos_ids, practice, PRAC_MAX_TOK)
        entry = {
            "name": name,
            "family": "sparse_graft",
            "split": "practice",
            "max_tok": PRAC_MAX_TOK,
            "layers": lys,
            "rank": rk,
            "edited_weights": eff_p,
            "edited_frac": eff_frac,
            **met,
        }
        record(entry)
        graft_scores.append((met["acc"], -met["looping"], -met["hit_max"], name, lys, sufs, rk))
        restore_from_cache(model, base_cache, touched)

    # Part 3: Private Held-Out Verification (n=64, exact Stage 1 protocol max_new_tokens=4096)
    best_exp8 = sorted(exp8_scores, reverse=True)[0]
    best_graft = sorted(graft_scores, reverse=True)[0]
    print(f"\n[heldout] verifying best Exp-8 ({best_exp8[3]}), its random control, and best graft ({best_graft[3]})...", flush=True)

    # 3a. Best pure Exp-8 ablation on private heldout
    _, _, _, ename, elys, etk, estr = best_exp8
    ed_n, ed_f = apply_loop_ablation(model, base_cache, dirs, elys, etk, estr, random_seed=None)
    hm, hrecs = evaluate_split(model, tok, eos_ids, heldout, HOLD_MAX_TOK, os.path.join(OUT_DIR, f"heldout_{ename}.jsonl"))
    record({
        "name": f"heldout_{ename}",
        "family": "heldout_exp8",
        "split": "heldout",
        "max_tok": HOLD_MAX_TOK,
        "edited_weights": ed_n,
        "edited_frac": ed_f,
        "paired_vs_base": paired_diff(base_heldout_recs, hrecs),
        **hm,
    })
    restore_from_cache(model, base_cache, [f"model.layers.{li}.mlp.down_proj.weight" for li in elys])

    # 3b. Norm-matched random control for the winning Exp-8 geometry on private heldout
    ed_n, ed_f = apply_loop_ablation(model, base_cache, dirs, elys, etk, estr, random_seed=3407)
    hm_c, hrecs_c = evaluate_split(model, tok, eos_ids, heldout, HOLD_MAX_TOK, os.path.join(OUT_DIR, f"heldout_randctrl_{ename}.jsonl"))
    record({
        "name": f"heldout_randctrl_{ename}",
        "family": "heldout_control",
        "split": "heldout",
        "max_tok": HOLD_MAX_TOK,
        "edited_weights": ed_n,
        "edited_frac": ed_f,
        "paired_vs_base": paired_diff(base_heldout_recs, hrecs_c),
        **hm_c,
    })
    restore_from_cache(model, base_cache, [f"model.layers.{li}.mlp.down_proj.weight" for li in elys])

    # 3c. Best sparse ΔW graft on private heldout
    _, _, _, gname, glys, gsufs, grk = best_graft
    touched, eff_p, eff_f = apply_sparse_graft(model, base_cache, ref_tensors, glys, gsufs, grk)
    hm_g, hrecs_g = evaluate_split(model, tok, eos_ids, heldout, HOLD_MAX_TOK, os.path.join(OUT_DIR, f"heldout_{gname}.jsonl"))
    record({
        "name": f"heldout_{gname}",
        "family": "heldout_graft",
        "split": "heldout",
        "max_tok": HOLD_MAX_TOK,
        "edited_weights": eff_p,
        "edited_frac": eff_f,
        "paired_vs_base": paired_diff(base_heldout_recs, hrecs_g),
        **hm_g,
    })
    restore_from_cache(model, base_cache, touched)

    summary = {
        "best_exp8_practice": ename,
        "best_graft_practice": gname,
        "residual_loop_norms": layer_norms,
        "results": results,
    }
    with open(os.path.join(OUT_DIR, "stage2a_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("STAGE2A_ALL_DONE " + json.dumps({"best_exp8": ename, "best_graft": gname, "n_arms": len(results)}), flush=True)


if __name__ == "__main__":
    main()
