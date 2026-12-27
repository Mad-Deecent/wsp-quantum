---
name: wsp-lab
description: Operate the streaming weight-space laboratory CLI (scripts/wsp_patch.py) for checkpoint parity audits, GPU/CPU streaming SVD censuses, disjoint spectral-band extraction, complementary ablations, random controls, SVD basis caching, and PEFT/vLLM LoRA export.
---

# Weight-Space Laboratory (`wsp-lab`)

Always read `AGENTS.md` and `STATE.json` before running jobs.

## Core Principles
1. **Never load two full checkpoints into RAM.** Always stream tensor-by-tensor with `safetensors.safe_open` and compute SVD in `float32` (prefer `--device cuda` on an allocated `wsp-experiments` MIG slice; a 3B–7B full SVD census takes <15s on GPU vs ~60m on CPU).
2. **Fail loud on parity mismatches.** Before extracting any patch, run `wsp_patch.py census` and inspect:
   - `only_in_base`, `only_in_ref`, `shape_mismatches` (must be empty for scoped layers).
   - `config_check.mismatches` (`rope_theta`, `num_loops`, `vocab_size`, `bos_token_id`, `eos_token_id`) and `tokenizer_check` (`chat_template` hash/diff).
   - If `rope_theta` differs (e.g., `Nanbeige4.2-3B` `7e7` vs `4.3-3B` `1.2e8`), evaluate base both with and without the updated `rope_theta` so context-extension scaling is never confounded with weight-space capability gains.
3. **Standardize on PEFT/vLLM LoRA Export for Tiny Compute.**
   - Any low-rank delta $\Delta W_r = U_r \operatorname{diag}(S_r) V_r^\top$ exports directly to `adapter_config.json` + `adapter_model.safetensors` with `lora_A = \sqrt{S_r} V_r^\top` and `lora_B = U_r \sqrt{S_r}` (`lora_alpha = r`, `r = rank`).
   - For OpenEvolve loops, run `cache-svd --max-rank 64` **once** per donor pair, then compile candidate per-layer/module/band recipes into LoRA directories in `<0.5s`.

## Required Experimental Arms for Any Subspace Claim
- `base_ref` and `full_rl_ref`
- `top_k` (e.g., `0:16`) and **complementary ablation** `drop_top_k` (`--complement`, `16:end`)
- Disjoint spectral bands (`0:4`, `4:16`, `16:32`, `32:64`, `64:end`) when mapping functional localization
- `>= 3` seeds of rank-matched, Frobenius-norm-matched random orthogonal controls (`3407,42,1337`)
