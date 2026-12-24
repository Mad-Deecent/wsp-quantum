"""Stage 6B worker: Practical OOD Collateral-Damage Audit + Merged Export + QUASAR Causal Proof.

Part 1 — Practical / Out-of-Domain Audit (n=103: 40 HumanEval + 39 IFEval + 24 JSON-ToolCall):
  Tests base_deepseek_1.5b, graft_r2_a2.0 (0.133%), compose_nem_r1_1.2_plus_dler_r1_1.0 (0.136%),
  ref_nemotron_1.5b (100%), and ref_dler_1.5b (100%) at max_new_tokens=2048.
  Also exports a ready-to-serve merged BF16 Hugging Face checkpoint at
  /work/exported/DeepSeek-R1-1.5B-Spectral-NemDLER-R1/.

Part 2 — QUASAR Qwen3-4B Basis-Rotation Causal Intervention (n=64 OpenQASM 3.0):
  Tests embed_norm_only, r2+embed_norm, r8+embed_norm, and r64+embed_norm to causally
  verify whether internal basis rotation explains Stage 4B's 0% low-rank collapse.
"""
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, "/code")
from qasm3_sim import score_quasar_item

WORK = "/work"
BASE_15 = os.path.join(WORK, "models", "DeepSeek-R1-Distill-Qwen-1.5B")
NEM_15 = os.path.join(WORK, "models", "Nemotron-Research-Reasoning-Qwen-1.5B")
DLER_15 = os.path.join(WORK, "models", "DLER-R1-1.5B-Research")
PATCH_DIR = os.path.join(WORK, "patches")
BASE_4B = os.path.join(WORK, "models", "Qwen3-4B-Instruct-2507")
QUASAR_4B = os.path.join(WORK, "models", "rl_quantum_4b")
OUT_DIR = os.path.join(WORK, "stage6b")
EXPORT_DIR = os.path.join(WORK, "exported", "DeepSeek-R1-1.5B-Spectral-NemDLER-R1")

OOD_PATH = "/data/ood_suite.jsonl"
QUASAR_PATH = "/data/quasar_test64.jsonl"
BATCH_15 = int(os.environ.get("BATCH_15", "16"))
BATCH_4B = int(os.environ.get("BATCH_4B", "8"))
MAX_TOK = int(os.environ.get("MAX_TOK", "2048"))


def strip_think(text: str) -> tuple[str, bool]:
    if not text:
        return "", False
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), True
    return text.strip(), False


def score_humaneval(item: dict, text: str) -> tuple[bool, str]:
    ans, _ = strip_think(text)
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", ans, re.S | re.I)
    code = blocks[-1].strip() if blocks else ans.strip()
    if not code:
        return False, "empty"
    ep = item["entry_point"]
    # If model wrote only the body or full def, assemble cleanly with prompt header
    if f"def {ep}" in code:
        header = item["prompt"].split(f"def {ep}")[0]
        script = header + "\n" + code + "\n\n" + item["test"] + f"\n\ncheck({ep})\n"
    else:
        indented = "\n".join(("    " + ln if ln.strip() else ln) for ln in code.splitlines())
        script = item["prompt"] + "\n" + indented + "\n\n" + item["test"] + f"\n\ncheck({ep})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        tp = tf.name
    try:
        p = subprocess.run([sys.executable, "-I", tp], capture_output=True, text=True, timeout=3)
        return (p.returncode == 0), ("" if p.returncode == 0 else (p.stderr or p.stdout)[-120:])
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:120]
    finally:
        try:
            os.remove(tp)
        except OSError:
            pass


def check_ifeval_one(iid: str, kw: dict, resp: str) -> bool:
    kw = kw or {}
    if iid == "keywords:forbidden_words":
        for w in kw.get("forbidden_words") or []:
            if re.search(r"\b" + re.escape(str(w)) + r"\b", resp, re.I):
                return False
        return True
    if iid == "keywords:existence":
        for w in kw.get("keywords") or []:
            if not re.search(re.escape(str(w)), resp, re.I):
                return False
        return True
    if iid == "length_constraints:number_words":
        nw = len(re.findall(r"\b\w+\b", resp))
        rel = str(kw.get("relation", "at least")).lower()
        target = int(kw.get("num_words", 0))
        return (nw >= target) if "at least" in rel else (nw < target)
    if iid == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\n\s*\n", resp.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*[\*\-•]\s+\S", resp)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if iid == "detectable_format:json_format":
        s = resp.strip()
        m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S | re.I)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", resp))
    if iid == "change_case:english_lowercase":
        return resp == resp.lower() and any(c.isalpha() for c in resp)
    if iid == "change_case:english_capital":
        return resp == resp.upper() and any(c.isalpha() for c in resp)
    if iid == "punctuation:no_comma":
        return "," not in resp
    if iid == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip()
        return resp.strip().rstrip('"\'').endswith(ep)
    return False


def score_ifeval(item: dict, text: str) -> tuple[bool, str]:
    ans, _ = strip_think(text)
    if not ans:
        return False, "empty"
    ids = item["instruction_id_list"]
    kws = item["kwargs"]
    ok_all = True
    failed = []
    for iid, kw in zip(ids, kws):
        if not check_ifeval_one(iid, kw, ans):
            ok_all = False
            failed.append(iid)
    return ok_all, ",".join(failed)


def score_json_tool(item: dict, text: str) -> tuple[bool, str]:
    ans, _ = strip_think(text)
    s = ans.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S | re.I)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
    except Exception as e:
        return False, f"bad_json:{e}"
    if not isinstance(obj, dict):
        return False, "not_dict"
    if obj.get("tool") != item["tool"]:
        return False, f"wrong_tool:{obj.get('tool')}"
    args = obj.get("arguments")
    if not isinstance(args, dict):
        return False, "no_arguments_dict"
    for rk in item["required_keys"]:
        if rk not in args:
            return False, f"missing_key:{rk}"
    for k, rule in (item.get("schema") or {}).items():
        val = args.get(k)
        if rule == "int" and not (isinstance(val, int) and not isinstance(val, bool)):
            return False, f"type_int:{k}"
        elif rule == "bool" and not isinstance(val, bool):
            return False, f"type_bool:{k}"
        elif rule == "list" and not isinstance(val, list):
            return False, f"type_list:{k}"
        elif isinstance(rule, list) and str(val).lower() not in [str(x).lower() for x in rule]:
            return False, f"enum:{k}={val}"
    return True, ""


def score_ood_item(item: dict, text: str) -> tuple[bool, str]:
    if item["kind"] == "humaneval":
        return score_humaneval(item, text)
    if item["kind"] == "ifeval":
        return score_ifeval(item, text)
    return score_json_tool(item, text)


def make_ood_prompt(tok, item: dict) -> str:
    if item["kind"] == "humaneval":
        content = (
            "Complete the following Python function. Return the complete function inside a ```python``` code block.\n\n"
            + item["prompt"]
        )
    else:
        content = item["prompt"]
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def mcnemar_exact(a_recs, b_recs):
    amap = {r["id"]: r["passed"] for r in a_recs}
    bmap = {r["id"]: r["passed"] for r in b_recs}
    rescues = sum(1 for i in amap if (not amap[i]) and bmap.get(i, False))
    regressions = sum(1 for i in amap if amap[i] and (not bmap.get(i, False)))
    n = rescues + regressions
    k = min(rescues, regressions)
    p = min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) * (0.5 ** n)) if n else 1.0
    return {"rescues": rescues, "regressions": regressions, "net": rescues - regressions, "mcnemar_p": round(p, 6)}


def apply_portable_patches(model, base_cache: dict, patch_specs: list[tuple[str, float]]):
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
            bk = k.rsplit(".", 1)[0]
            if bk in sd:
                touched.add(bk)
    with torch.no_grad():
        for k in touched:
            w = base_cache[k].float().to("cuda")
            for pt, alpha in loaded:
                if f"{k}.A" in pt and f"{k}.B" in pt:
                    w = w + alpha * (pt[f"{k}.A"].float().to("cuda") @ pt[f"{k}.B"].float().to("cuda"))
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


def eval_ood(model, tok, eos_ids, items, arm_name: str):
    import torch

    save_p = os.path.join(OUT_DIR, f"ood_{arm_name}.jsonl")
    t0 = time.time()
    recs = []
    for bs in range(0, len(items), BATCH_15):
        batch = items[bs : bs + BATCH_15]
        prompts = [make_ood_prompt(tok, it) for it in batch]
        enc = tok(prompts, padding=True, return_tensors="pt").to("cuda")
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_TOK, do_sample=False, pad_token_id=tok.pad_token_id)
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
            passed, err = score_ood_item(it, gen)
            recs.append({
                "id": it["id"],
                "source": it["source"],
                "passed": passed,
                "verdict": "correct" if passed else ("missing" if hit_max else "wrong"),
                "err": err,
                "gen_tokens": n_gen,
                "hit_max_tokens": hit_max,
                "closed_think": "</think>" in gen,
            })
    with open(save_p, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
        f.flush()
    by_src = {}
    for src in sorted(set(r["source"] for r in recs)):
        sr = [r for r in recs if r["source"] == src]
        by_src[src] = {
            "n": len(sr),
            "passed": sum(r["passed"] for r in sr),
            "acc": round(sum(r["passed"] for r in sr) / len(sr), 4),
            "hit_max": sum(r["hit_max_tokens"] for r in sr),
            "median_tokens": sorted(r["gen_tokens"] for r in sr)[len(sr) // 2],
        }
    return {
        "arm": arm_name,
        "n": len(recs),
        "passed": sum(r["passed"] for r in recs),
        "acc": round(sum(r["passed"] for r in recs) / len(recs), 4),
        "hit_max": sum(r["hit_max_tokens"] for r in recs),
        "closed_think": sum(r["closed_think"] for r in recs),
        "median_tokens": sorted(r["gen_tokens"] for r in recs)[len(recs) // 2],
        "wall_s": round(time.time() - t0, 1),
        "by_source": by_src,
    }, recs


def run_quasar_causal():
    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = [json.loads(l) for l in open(QUASAR_PATH) if l.strip()]
    tok = AutoTokenizer.from_pretrained(BASE_4B)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(BASE_4B, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model.eval()
    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)
    eos_ids.discard(None)

    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
    ref = {}
    for fn in sorted(f for f in os.listdir(QUASAR_4B) if f.endswith(".safetensors")):
        with safe_open(os.path.join(QUASAR_4B, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                ref[k] = f.get_tensor(k)

    # Identify embed_tokens + all RMSNorm keys (including q_norm, k_norm, input_layernorm, post_attention_layernorm, model.norm)
    sd = dict(model.named_parameters())
    basis_keys = [k for k in sd if k in ref and ("embed_tokens" in k or "norm" in k or "lm_head" in k)]
    proj_keys = [
        k for k in sd if k in ref and k.endswith(".weight") and any(
            m in k for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        )
    ]
    # Report exact embed_tokens & norm rel_diff!
    basis_rels = {}
    for bk in basis_keys[:10]:
        a, b = base_cache[bk].float(), ref[bk].float()
        basis_rels[bk] = round(float(torch.linalg.norm(b - a).item() / max(float(torch.linalg.norm(a).item()), 1e-8)), 5)
    print(f"[quasar-causal] basis_keys={len(basis_keys)} proj_keys={len(proj_keys)} sample_basis_rel={basis_rels}", flush=True)

    # Precompute top-64 SVD for proj_keys on GPU
    svds = {}
    for k in proj_keys:
        w0 = base_cache[k].float().to("cuda")
        wr = ref[k].float().to("cuda")
        U, S, Vh = torch.linalg.svd(wr - w0, full_matrices=False)
        r = min(64, S.numel())
        svds[k] = (U[:, :r].cpu(), S[:r].cpu(), Vh[:r, :].cpu())

    sys_msg = (
        "You are a quantum computing expert. Output a complete, valid OpenQASM 3.0 quantum circuit "
        "inside a ```qasm3``` code block that solves the requested problem."
    )

    def eval_q(arm_name: str):
        t0 = time.time()
        recs = []
        for bs in range(0, len(items), BATCH_4B):
            batch = items[bs : bs + BATCH_4B]
            prompts = [
                tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": it["prompt"]}], tokenize=False, add_generation_prompt=True)
                for it in batch
            ]
            enc = tok(prompts, padding=True, return_tensors="pt").to("cuda")
            plen = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=2048, do_sample=False, pad_token_id=tok.pad_token_id)
            for j, it in enumerate(batch):
                raw = out[j, plen:].tolist()
                ng = len(raw)
                for idx, tid in enumerate(raw):
                    if tid in eos_ids:
                        ng = idx
                        break
                gen = tok.decode(raw[:ng], skip_special_tokens=True)
                sc = score_quasar_item(it, gen)
                recs.append({"id": it["id"], "gen_tokens": ng, **sc})
        n = len(recs)
        vn = sum(r["valid_qasm"] for r in recs)
        sn = sum(r["srev_pass"] for r in recs)
        return {
            "name": arm_name,
            "n": n,
            "valid_qasm_rate": round(vn / n, 4),
            "valid_qasm_n": vn,
            "srev_pass_rate": round(sn / n, 4),
            "srev_pass_n": sn,
            "mean_approx_ratio": round(sum(r["approx_ratio"] for r in recs) / n, 4),
            "median_tokens": sorted(r["gen_tokens"] for r in recs)[n // 2],
            "wall_s": round(time.time() - t0, 1),
        }

    q_results = []
    # Apply basis_keys once, then sweep rank in (0, 2, 8, 64)
    with torch.no_grad():
        for k in basis_keys:
            sd[k].copy_(ref[k].to(device=sd[k].device, dtype=sd[k].dtype))

    for name, rk in [
        ("quasar_embed_norm_only", 0),
        ("quasar_r2_plus_embed_norm", 2),
        ("quasar_r8_plus_embed_norm", 8),
        ("quasar_r64_plus_embed_norm", 64),
    ]:
        if rk > 0:
            with torch.no_grad():
                for k in proj_keys:
                    U, S, Vh = svds[k]
                    r = min(rk, S.numel())
                    w0 = base_cache[k].float().to("cuda")
                    dh = (U[:, :r].to("cuda") * S[:r].to("cuda")) @ Vh[:r, :].to("cuda")
                    sd[k].copy_((w0 + dh).to(device=sd[k].device, dtype=sd[k].dtype))
        res = eval_q(name)
        q_results.append(res)
        print("STAGE6B_QUASAR " + json.dumps(res), flush=True)
        if rk > 0:
            restore(model, base_cache, proj_keys)

    return {"basis_keys_count": len(basis_keys), "sample_basis_rel": basis_rels, "results": q_results}


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(OUT_DIR, exist_ok=True)
    ood_items = [json.loads(l) for l in open(OOD_PATH) if l.strip()]
    print(f"[stage6b] Part 1: OOD practical audit on {len(ood_items)} items", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE_15)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(BASE_15, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    model.eval()
    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)
    eos_ids.discard(None)
    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}

    ood_summary = []
    m_base, r_base = eval_ood(model, tok, eos_ids, ood_items, "base_deepseek_1.5b")
    ood_summary.append(m_base)
    print("STAGE6B_OOD " + json.dumps(m_base), flush=True)

    for name, pspecs, do_export in [
        ("graft_r2_a2.0", [("nemotron_prorl_r2.safetensors", 2.0)], False),
        ("compose_nem_r1_1.2_plus_dler_r1_1.0", [("nemotron_prorl_r1.safetensors", 1.2), ("dler_r1_r1.safetensors", 1.0)], True),
    ]:
        touched = apply_portable_patches(model, base_cache, pspecs)
        m, r = eval_ood(model, tok, eos_ids, ood_items, name)
        m["paired_vs_base"] = mcnemar_exact(r_base, r)
        ood_summary.append(m)
        print("STAGE6B_OOD " + json.dumps(m), flush=True)
        if do_export:
            os.makedirs(EXPORT_DIR, exist_ok=True)
            model.save_pretrained(EXPORT_DIR, safe_serialization=True)
            tok.save_pretrained(EXPORT_DIR)
            print(f"[stage6b] exported merged vLLM-ready checkpoint to {EXPORT_DIR}", flush=True)
        restore(model, base_cache, touched)

    del model, base_cache
    gc.collect()
    torch.cuda.empty_cache()

    for rname, rdir in [("ref_nemotron_1.5b", NEM_15), ("ref_dler_1.5b", DLER_15)]:
        rm = AutoModelForCausalLM.from_pretrained(rdir, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
        rm.eval()
        m, r = eval_ood(rm, tok, eos_ids, ood_items, rname)
        m["paired_vs_base"] = mcnemar_exact(r_base, r)
        ood_summary.append(m)
        print("STAGE6B_OOD " + json.dumps(m), flush=True)
        del rm
        gc.collect()
        torch.cuda.empty_cache()

    print("\n[stage6b] Part 2: QUASAR 4B basis-rotation causal intervention...", flush=True)
    quasar_causal = run_quasar_causal()

    final = {"ood_results": ood_summary, "quasar_causal": quasar_causal, "exported_dir": EXPORT_DIR}
    with open(os.path.join(OUT_DIR, "stage6b_summary.json"), "w") as f:
        json.dump(final, f, indent=2)
    print("STAGE6B_ALL_DONE " + json.dumps({"ood_arms": len(ood_summary), "quasar_arms": len(quasar_causal["results"])}), flush=True)


if __name__ == "__main__":
    main()
