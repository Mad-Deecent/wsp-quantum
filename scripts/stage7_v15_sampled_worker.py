"""Stage 7 (V1.5) sampled pass@4 / avg@4 follow-up worker — Follow-up #3.

Sampled generation over Stage 7 V1.5 miniF2F-test (N=244) with K_SAMPLES=4
samples per item across the 5 paired arms:
  sft_ref, rl_ref, graft_all30_r1, graft_all30_r16, randctrl_all30_r8

Sampling: do_sample=True, temperature=0.6, top_p=0.95, seed=3407 (re-seeded
per arm so sampling noise is identical across arms). num_return_sequences=
K_SAMPLES -> 16 seq/step on 2g.48gb with BATCH_SIZE=4.

Writes ONLY to /work/stage7_v15_sampled (NEVER touches /work/stage7_v15).
GPU generation is decoupled from CPU Lean verification; the host verifier
runs scripts/minif2f_verifier.py afterwards via lean4-minif2f-v1 fanout.

Env controls:
  ARMS          default "sft_ref,rl_ref,graft_all30_r1,graft_all30_r16,randctrl_all30_r8"
  SPLIT         default "test" (N=244)
  MAX_NEW_TOK   default 1024 (prompt+gen must stay <= 4096 ctx)
  K_SAMPLES     default 4 (pass@4 / avg@4)
  TEMPERATURE   default 0.6
  TOP_P         default 0.95
  BATCH_SIZE    default 4
  SEED          default 3407
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
for _p in ("/code", _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from stage7_v15_worker import (  # noqa: E402
    make_prompt,
    load_safetensors_cpu,
    parse_arm,
    apply_svd_arm,
    restore_from_cpu,
)

WORK = "/work"
SFT_DIR = os.path.join(WORK, "models", "DeepSeek-Prover-V1.5-SFT")
RL_DIR = os.path.join(WORK, "models", "DeepSeek-Prover-V1.5-RL")
MINIF2F_DIR = os.path.join(WORK, "minif2f")
OUT_DIR = os.path.join(WORK, "stage7_v15_sampled")
CTX_MAX = 4096

SPLIT = os.environ.get("SPLIT", "test")
MAX_NEW_TOK = int(os.environ.get("MAX_NEW_TOK", "1024"))
K_SAMPLES = int(os.environ.get("K_SAMPLES", "4"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.6"))
TOP_P = float(os.environ.get("TOP_P", "0.95"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
SEED = int(os.environ.get("SEED", "3407"))
ARMS = [
    a.strip()
    for a in os.environ.get(
        "ARMS", "sft_ref,rl_ref,graft_all30_r1,graft_all30_r16,randctrl_all30_r8"
    ).split(",")
    if a.strip()
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_sampled_arm(model, tok, eos_ids: set[int], items: list[dict], arm_name: str, extra: dict | None = None) -> dict:
    import torch

    out_p = os.path.join(OUT_DIR, f"sampled_{SPLIT}_{arm_name}.jsonl")
    done: set[tuple[str, int]] = set()
    recs: list[dict] = []
    if os.path.exists(out_p):
        with open(out_p) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["id"], r["sample_idx"]))
                    recs.append(r)
    todo = [it for it in items if any((it["id"], s) not in done for s in range(K_SAMPLES))]
    print(
        f"[sampled:{arm_name}] split={SPLIT} total={len(items)} k={K_SAMPLES} "
        f"resume_done={len(done)} todo={len(todo)} max_new_tok={MAX_NEW_TOK} "
        f"T={TEMPERATURE} top_p={TOP_P} seed={SEED}",
        flush=True,
    )
    t0 = time.time()
    # Per-arm determinism: identical sampling noise across arms.
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    with open(out_p, "a") as fout:
        for bs in range(0, len(todo), BATCH_SIZE):
            batch = todo[bs : bs + BATCH_SIZE]
            prompts = [make_prompt(it) for it in batch]
            # Per-item context guard (4096 - prompt_len), matching stage7_v15_worker.py.
            for it, p in zip(batch, prompts):
                p_len = len(tok(p, add_special_tokens=True)["input_ids"])
                remaining = CTX_MAX - p_len
                if remaining < 64:
                    raise ValueError(
                        f"Prompt exceeds 4096 ctx headroom: id={it['id']} prompt_len={p_len} remaining={remaining}"
                    )
            enc = tok(prompts, padding=True, return_tensors="pt").to("cuda")
            prompt_len = enc["input_ids"].shape[1]
            remaining = CTX_MAX - prompt_len
            if remaining < 64:
                raise ValueError(f"Prompt batch exceeds 4096 ctx headroom: prompt_len={prompt_len}, remaining={remaining}")
            eff_max_new = min(MAX_NEW_TOK, remaining)
            with torch.no_grad():
                out = model.generate(
                    **enc,
                    max_new_tokens=eff_max_new,
                    do_sample=True,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    num_return_sequences=K_SAMPLES,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=list(eos_ids),
                )
            for j, it in enumerate(batch):
                p_sha = hashlib.sha256(prompts[j].encode("utf-8")).hexdigest()
                for s in range(K_SAMPLES):
                    row = j * K_SAMPLES + s
                    if (it["id"], s) in done:
                        continue
                    raw_ids = out[row, prompt_len:].tolist()
                    n_gen = len(raw_ids)
                    hit_eos = False
                    for idx, tid in enumerate(raw_ids):
                        if tid in eos_ids:
                            n_gen = idx
                            hit_eos = True
                            break
                    hit_max = (not hit_eos) and (len(raw_ids) >= eff_max_new)
                    text = tok.decode(raw_ids[:n_gen], skip_special_tokens=True)
                    rec = {
                        "id": it["id"],
                        "split": SPLIT,
                        "arm": arm_name,
                        "sample_idx": s,
                        "prompt_sha256": p_sha,
                        "completion": text,
                        "gen_tokens": n_gen,
                        "hit_eos": hit_eos,
                        "hit_max_tokens": hit_max,
                        "temperature": TEMPERATURE,
                        "top_p": TOP_P,
                        "seed": SEED,
                    }
                    fout.write(json.dumps(rec) + "\n")
                    recs.append(rec)
                    done.add((it["id"], s))
            fout.flush()
            os.fsync(fout.fileno())
            print(f"[sampled:{arm_name}] batch {bs + len(batch)}/{len(todo)} elapsed={time.time()-t0:.1f}s", flush=True)
    toks = sorted(r["gen_tokens"] for r in recs)
    n = len(recs)
    med = ((toks[n // 2 - 1] + toks[n // 2]) / 2.0) if (n and n % 2 == 0) else (toks[n // 2] if n else 0)
    n_items = len({r["id"] for r in recs})
    summary = {
        "arm": arm_name,
        "split": SPLIT,
        "n": n,
        "n_items": n_items,
        "k_samples": K_SAMPLES,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "seed": SEED,
        "hit_eos": sum(r["hit_eos"] for r in recs),
        "hit_max": sum(r["hit_max_tokens"] for r in recs),
        "median_tokens": med,
        "wall_s": round(time.time() - t0, 1),
    }
    if extra:
        summary.update(extra)
    return summary


def _load_model(tok_dir: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tok_dir)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        tok_dir, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    gc_eos = model.generation_config.eos_token_id
    if isinstance(gc_eos, list):
        eos_ids.update(gc_eos)
    elif gc_eos is not None:
        eos_ids.add(gc_eos)
    eos_ids.discard(None)
    return model, tok, eos_ids


def main():
    import torch

    os.makedirs(OUT_DIR, exist_ok=True)
    data_path = os.path.join(MINIF2F_DIR, f"{SPLIT}.jsonl")
    input_sha_before = sha256_file(data_path)
    items = [json.loads(l) for l in open(data_path) if l.strip()]
    print(
        f"STAGE7_V15_SAMPLED start arms={ARMS} split={SPLIT} n={len(items)} k={K_SAMPLES} "
        f"max_new_tok={MAX_NEW_TOK} batch={BATCH_SIZE} T={TEMPERATURE} top_p={TOP_P} seed={SEED}",
        flush=True,
    )

    gen_arms = [a for a in ARMS if a != "census"]
    summaries = []
    if any(a != "rl_ref" for a in gen_arms):
        model, tok, eos_ids = _load_model(SFT_DIR)
        sft_arms = [a for a in gen_arms if a != "rl_ref"]
        need_svd = any(a != "sft_ref" for a in sft_arms)
        sft_cpu = load_safetensors_cpu(SFT_DIR) if need_svd else {}
        rl_cpu = load_safetensors_cpu(RL_DIR) if need_svd else {}
        svd_cache: dict = {}
        for arm in sft_arms:
            spec = parse_arm(arm)
            if spec["kind"] == "sft_ref":
                s = generate_sampled_arm(model, tok, eos_ids, items, arm, {"edited_weights": 0, "edited_frac": 0.0})
            else:
                touched, ew = apply_svd_arm(model, sft_cpu, rl_cpu, spec, svd_cache)
                total_p = sum(p.numel() for p in model.parameters())
                s = generate_sampled_arm(
                    model, tok, eos_ids, items, arm,
                    {"edited_weights": ew, "edited_frac": round(ew / total_p, 6)},
                )
                restore_from_cpu(model, sft_cpu, touched)
            summaries.append(s)
            print("STAGE7_V15_SAMPLED_ARM " + json.dumps(s), flush=True)
        del model, sft_cpu, rl_cpu, svd_cache
        gc.collect()
        torch.cuda.empty_cache()

    if "rl_ref" in gen_arms:
        model, tok, eos_ids = _load_model(RL_DIR)
        s = generate_sampled_arm(model, tok, eos_ids, items, "rl_ref", {"edited_frac": 1.0})
        summaries.append(s)
        print("STAGE7_V15_SAMPLED_ARM " + json.dumps(s), flush=True)

    input_sha_after = sha256_file(data_path)
    inputs_untouched = input_sha_before == input_sha_after
    sum_p = os.path.join(OUT_DIR, f"gen_summary_sampled_{SPLIT}.json")
    existing = []
    if os.path.exists(sum_p):
        try:
            existing = json.load(open(sum_p)).get("arms", [])
        except Exception:
            existing = []
    by_name = {a["arm"]: a for a in existing}
    for s in summaries:
        by_name[s["arm"]] = s
    with open(sum_p, "w") as f:
        json.dump(
            {
                "split": SPLIT,
                "k_samples": K_SAMPLES,
                "max_new_tok": MAX_NEW_TOK,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "seed": SEED,
                "input_sha256_before": input_sha_before,
                "input_sha256_after": input_sha_after,
                "inputs_untouched": inputs_untouched,
                "arms": list(by_name.values()),
            },
            f,
            indent=2,
        )
    print(f"STAGE7_V15_SAMPLED_ALL_DONE split={SPLIT} arms={len(summaries)} inputs_untouched={inputs_untouched}", flush=True)


if __name__ == "__main__":
    main()