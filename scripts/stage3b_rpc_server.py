"""Stage 3B GPU RPC server: Zero-Reference-Model Agentic Exp-8 WSP Sandbox.

Runs on the second 1g.24gb MIG slice in wsp-experiments. Holds ONLY
DeepSeek-R1-Distill-Qwen-1.5B (NEVER loads Nemotron weights) + an immutable CPU
base_cache for bit-identical reset between editors.

Polls /work/stage3b/rpc/req_*.json and writes /work/stage3b/rpc/resp_<id>.json:
  - exec_py      : runs editor-written Python inspection/editing code under
                   torch.no_grad() (zero gradients enforced!) with access to
                   `model`, `tok`, `practice_items`, `baseline_practice_traces`,
                   `base_cache`, `torch`, `numpy`, and helper `restore_base()`.
  - eval_practice: deterministic greedy eval on practice.jsonl (n=24, max_tok=2048).
  - eval_heldout : evaluator-only private grading on heldout.jsonl (n=64, max_tok=4096)
                   + exact paired rescues/regressions vs Stage 1 baseline.
  - restore      : restores model to bit-identical base_cache.
  - shutdown     : exits cleanly so the Job finishes and releases the MIG slice.
"""
import io
import json
import os
import re
import sys
import time
import traceback
from contextlib import redirect_stdout

WORK = "/work"
BASE_DIR = os.path.join(WORK, "models", "DeepSeek-R1-Distill-Qwen-1.5B")
STAGE1_DIR = os.path.join(WORK, "stage1")
S3B_DIR = os.path.join(WORK, "stage3b")
RPC_DIR = os.path.join(S3B_DIR, "rpc")
DATA_DIR = "/data"
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
IDLE_TIMEOUT_S = int(os.environ.get("IDLE_TIMEOUT_S", "3600"))

FORBIDDEN_RE = re.compile(
    r"\b(backward|requires_grad|torch\.optim|Adam|SGD|Nemotron|heldout|stage1_summary|stage2|stage3a|subprocess|urllib|socket|requests|shutil|os\.system|os\.popen)\b"
)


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


def count_changed_weights(model, base_cache) -> dict:
    import torch

    total = 0
    changed = 0
    changed_tensors = []
    with torch.no_grad():
        for k, p in model.named_parameters():
            n = p.numel()
            total += n
            b = base_cache[k].to(device=p.device, dtype=p.dtype)
            diff_n = int((p != b).sum().item())
            if diff_n > 0:
                changed += diff_n
                rel = float(torch.linalg.norm((p.float() - b.float())).item() / max(float(torch.linalg.norm(b.float()).item()), 1e-8))
                changed_tensors.append({"name": k, "changed": diff_n, "rel_diff": round(rel, 6)})
    return {
        "changed_weights": changed,
        "total_weights": total,
        "changed_frac": round(changed / max(1, total), 6),
        "n_changed_tensors": len(changed_tensors),
        "changed_tensors": changed_tensors[:25],
    }


def run_eval(model, tok, eos_ids, items, max_new: int, save_jsonl: str | None = None):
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
                "tail": gen[-260:],
            })
    if save_jsonl:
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
        "samples": [
            {k: r[k] for k in ("id", "source", "verdict", "gen_tokens", "is_looping", "closed_think", "tail")}
            for r in recs[:4]
        ],
    }, recs


def main():
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(RPC_DIR, exist_ok=True)
    # Clean stale requests from any prior run
    for fn in os.listdir(RPC_DIR):
        if fn.startswith(("req_", "resp_", "ready")):
            try:
                os.remove(os.path.join(RPC_DIR, fn))
            except OSError:
                pass

    practice = [json.loads(l) for l in open(os.path.join(DATA_DIR, "practice.jsonl")) if l.strip()]
    heldout = [json.loads(l) for l in open(os.path.join(DATA_DIR, "heldout.jsonl")) if l.strip()]
    base_prac_traces = [
        json.loads(l) for l in open(os.path.join(STAGE1_DIR, "deepseek_r1_1.5b_practice.jsonl")) if l.strip()
    ]
    base_held_recs = [
        json.loads(l) for l in open(os.path.join(STAGE1_DIR, "deepseek_r1_1.5b_heldout.jsonl")) if l.strip()
    ]

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE_DIR)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        BASE_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.set_grad_enabled(False)

    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)
    eos_ids.discard(None)

    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}

    def restore_base():
        with torch.no_grad():
            for k, p in model.named_parameters():
                p.copy_(base_cache[k].to(device=p.device, dtype=p.dtype))

    # Persistent namespace per trial (cleared on restore_trial)
    user_ns = {}

    def reset_ns():
        user_ns.clear()
        user_ns.update({
            "torch": torch,
            "np": np,
            "model": model,
            "tok": tok,
            "practice_items": practice,
            "baseline_practice_traces": base_prac_traces,
            "base_cache": base_cache,
            "make_prompt": lambda item: make_prompt(tok, item),
            "restore_base": restore_base,
        })

    reset_ns()
    with open(os.path.join(RPC_DIR, "ready.json"), "w") as f:
        json.dump({"ready": True, "load_s": round(time.time() - t0, 1), "n_practice": len(practice)}, f)
    print(f"STAGE3B_RPC_READY load_s={time.time()-t0:.1f}", flush=True)

    last_active = time.time()
    while time.time() - last_active < IDLE_TIMEOUT_S:
        reqs = sorted(f for f in os.listdir(RPC_DIR) if f.startswith("req_") and f.endswith(".json"))
        if not reqs:
            time.sleep(0.5)
            continue
        req_fn = reqs[0]
        req_path = os.path.join(RPC_DIR, req_fn)
        req_id = req_fn[len("req_") : -len(".json")]
        last_active = time.time()
        try:
            req = json.load(open(req_path))
        except Exception:
            time.sleep(0.2)
            continue
        os.remove(req_path)

        cmd = req.get("cmd")
        resp = {"id": req_id, "cmd": cmd, "ok": True}
        try:
            if cmd == "shutdown":
                resp["msg"] = "shutting down"
                tmp = os.path.join(RPC_DIR, f".resp_{req_id}.tmp")
                with open(tmp, "w") as f:
                    json.dump(resp, f)
                os.replace(tmp, os.path.join(RPC_DIR, f"resp_{req_id}.json"))
                print("STAGE3B_RPC_SHUTDOWN", flush=True)
                return
            elif cmd == "restore":
                restore_base()
                if req.get("reset_ns"):
                    reset_ns()
                resp["weight_diff"] = count_changed_weights(model, base_cache)
            elif cmd == "exec_py":
                code = str(req.get("code", ""))
                m_bad = FORBIDDEN_RE.search(code)
                if m_bad:
                    resp["ok"] = False
                    resp["error"] = f"Forbidden token in zero-gradient WSP sandbox: {m_bad.group(0)}"
                else:
                    buf = io.StringIO()
                    t_py = time.time()
                    with torch.no_grad(), redirect_stdout(buf):
                        exec(compile(code, "<wsp_editor>", "exec"), user_ns, user_ns)
                    resp["stdout"] = buf.getvalue()[:12000]
                    resp["elapsed_s"] = round(time.time() - t_py, 2)
                    resp["weight_diff"] = count_changed_weights(model, base_cache)
            elif cmd == "eval_practice":
                max_tok = int(req.get("max_new_tokens", 2048))
                met, _ = run_eval(model, tok, eos_ids, practice, max_tok)
                resp["metrics"] = met
                resp["weight_diff"] = count_changed_weights(model, base_cache)
            elif cmd == "eval_heldout":
                editor = str(req.get("editor", "unknown"))
                save_p = os.path.join(S3B_DIR, f"heldout_editor_{editor}.jsonl")
                met, recs = run_eval(model, tok, eos_ids, heldout, 4096, save_jsonl=save_p)
                bmap = {r["id"]: r["verdict"] == "correct" for r in base_held_recs}
                cmap = {r["id"]: r["verdict"] == "correct" for r in recs}
                rescues = sum(1 for i in bmap if (not bmap[i]) and cmap.get(i, False))
                regressions = sum(1 for i in bmap if bmap[i] and (not cmap.get(i, False)))
                met["paired_vs_base"] = {"rescues": rescues, "regressions": regressions, "net": rescues - regressions}
                resp["metrics"] = met
                resp["weight_diff"] = count_changed_weights(model, base_cache)
                print(f"STAGE3B_HELDOUT editor={editor} acc={met['acc']} net={rescues-regressions} loop={met['looping']}", flush=True)
            else:
                resp["ok"] = False
                resp["error"] = f"unknown cmd: {cmd}"
        except Exception as exc:
            resp["ok"] = False
            resp["error"] = f"{type(exc).__name__}: {exc}"
            resp["traceback"] = traceback.format_exc()[-2000:]

        tmp = os.path.join(RPC_DIR, f".resp_{req_id}.tmp")
        with open(tmp, "w") as f:
            json.dump(resp, f)
        os.replace(tmp, os.path.join(RPC_DIR, f"resp_{req_id}.json"))


if __name__ == "__main__":
    main()
