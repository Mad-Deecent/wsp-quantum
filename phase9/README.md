# `wsp-quantum` (Phase 9) — Zero-Training Weight-Space Cartridges & Spectral Boundary Testing

`wsp-quantum` (Phase 9) is a follow-up lab to the frozen [`wsp-quantum`](../README.md) repo. Its goal is practical and narrow: test **when** pure Weight-Space Programming (WSP) — extracting singular value decomposition (SVD) directions from already-trained RL checkpoints with **zero gradient descent** — works on tiny 1.5B–3B models, **where** it breaks down, and **whether** evolutionary search over multi-donor SVD recipes can ship a compact hot-swappable `vLLM` LoRA cartridge (`35.27 MB`, `rank=16`) that stays fast and preserves tool-calling/coding guardrails.

> **Terminology note:** In this repo, LoRA (`adapter_config.json` + `adapter_model.safetensors`) is strictly a **zero-copy shipping container** for pre-computed SVD factors — following the same post-hoc extraction mechanics as Task Arithmetic (`arXiv:2212.04089`) and [`LoRD`](https://github.com/thomasgauthier/LoRD) — so `vLLM` can hot-swap recipes onto a single base model in memory. **Zero fine-tuning or backprop runs anywhere in this repo.**

---

## Plain-English Mental Model

When a model gets RL post-training (like GRPO on math/science), think of the base model's weights as a giant high-dimensional coordinate grid.
- **SVD** rotates that grid to find the small handful of perpendicular directions ("axes") along which the RL update actually moved.
- **`mean_rel_fro`** (`||ΔW||_F / ||W||_F`) measures relative Frobenius weight displacement across the matrix — *not* parameter sparsity (all weights in a matrix can shift slightly).
- **`mean_stable_rank`** (`||ΔW||_F² / ||ΔW||_2²`) measures spectral concentration / effective rank (low = energy concentrated into a few top singular directions; high = broad spectral spread) — *not* a literal count of independent capabilities.
- **`embed_mean_rel_fro` / `lm_head_mean_rel_fro`** measure whether the model's input/output vocabulary interface ("ABI") stayed put or shifted.

---

## 1. 9-Pair Streaming Spectral Census

Computed with streaming per-tensor `safetensors.safe_open` and `float64` symmetric Gram / QR-projected SVD on GPU ([`scripts/wsp_patch.py`](scripts/wsp_patch.py)).

| Checkpoint Pair (Base → Ref) | Post-Training Regime | `mean_rel_fro` | `embed_rel_fro` | `lm_head_rel_fro` | `norm_rel_fro` | `mean_stable_rank` | Top-4 Energy | Top-16 Energy | Top-64 Energy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-1.5B → SimpleRL-Zoo-1.5B` | Pure RL (GRPO) | 0.0495% | 0.0143% | 0.0000% | 0.0017% | **3.71** | 52.90% | 70.25% | 82.14% |
| `Qwen2.5-7B → SimpleRL-Zoo-7B` | Pure RL (GRPO) | 0.0607% | 0.0197% | 0.0289% | 0.0013% | **9.32** | 25.35% | 39.54% | 56.15% |
| `R1-Distill-1.5B → DeepScaleR` | Pure RL (Math) | 0.1229% | 0.0593% | 0.0671% | 0.0085% | **11.02** | 23.29% | 36.16% | 55.75% |
| `Qwen2.5-1.5B → ORZ-1.5B` | Pure RL (Zero) | 0.0520% | 0.0100% | 0.0000% | 0.0001% | **12.52** | 18.28% | 28.19% | 42.16% |
| `R1-Distill-1.5B → DLER` | Pure RL (Concise) | 0.2014% | 0.1054% | 0.1284% | 0.0024% | **16.65** | 16.67% | 26.35% | 42.56% |
| `Qwen2.5-7B → ORZ-7B` | Pure RL (Zero) | 0.1466% | 0.0388% | 0.0629% | 0.0002% | **19.56** | 12.66% | 21.13% | 33.77% |
| `R1-Distill-1.5B → Nemotron` | Pure RL (ProRL) | 0.4542% | 0.4046% | 0.4442% | 0.0095% | **20.90** | 13.11% | 24.23% | 43.80% |
| `Nanbeige4-3B-Thinking-2510 → 2511` | Teacher KD + RL | 9.0397% | 9.8612% | 10.8421% | 0.3637% | **282.90** | 1.61% | 4.88% | 15.48% |
| `Nanbeige4.2-3B → 4.3-3B` (looped) | 33B OPD + 512K pretrain + RL | 40.5389% | 45.0785% | 45.5068% | 1.5762% | **423.21** | 1.05% | 3.31% | 10.60% |

**Takeaway:** Across these 9 pairs, pure RL updates show `<0.5%` relative weight displacement (`||ΔW||_F / ||W||_F` — small distributed shifts across parameters, not sparsity), leave the embedding/`lm_head` interface nearly frozen (`0.00%–0.44%` relative displacement), and exhibit high spectral concentration (`mean_stable_rank = 3.7–20.9`). Teacher distillation + RL / OPD reaches `9.0%–40.5%` relative weight displacement with broad spectral spread (`mean_stable_rank = 282.9–423.2`) and shifts the embedding/`lm_head` interface by `9.9%–45.5%`.

---

## 2. Slice 1 — Spectral Band Localization, Necessity, and Boundary Test

Dataset: [`data/band_sweep_130.jsonl`](data/band_sweep_130.jsonl) (`N=130`: 50 `MATH-500`, 56 `UGPhysics-QM`, 24 `JSON-ToolCall`; MD5 `4668e1aae11408a49a228cb973b0ce27`), `T=0.6`, `top_p=0.95`, `k=4` (`520` verified generations/arm, `0` errors across both tracks). All paired comparisons use 20,000-draw problem-cluster sign-flip permutation tests and 95% bootstrap CIs.

### Track A: Low-Rank Pure RL (`Qwen2.5-1.5B → SimpleRL-Zoo-1.5B`, `mean_stable_rank = 3.71`, `max_tokens = 4096`)

Summary artifact: [`results/slice1_qwen15_simplerl_summary.json`](results/slice1_qwen15_simplerl_summary.json).

*Precision control:* Because `mean_rel_fro = 0.0495%` is far smaller than `bf16` rounding step size (~`0.78%` ULP), merging residuals in `bf16` snaps most of the delta to zero. Unmerged LoRA arms run in `vLLM` `bfloat16` (preserving small magnitudes via independent LoRA tensor exponents), while merged standalone arms (`base_fp32`, `drop_top_16`, `full_simplerl_ref`) run in native `vLLM` `float32`.

| Arm | `avg@4` | `pass@4` | Median Tok | `hit_eos` | `hit_max` | `looping` | `MATH-500` | `UGPhysics-QM` | `JSON-ToolCall` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` (`bf16`) | 2.69% | 10.77% | 4096.0 | 25.96% | 74.04% | 76.54% | 3.50% | 1.79% | 3.12% |
| `base_fp32` (`fp32`) | 3.27% | 13.08% | 4096.0 | 25.19% | 74.81% | 77.12% | 5.00% | 1.79% | 3.12% |
| `randctrl_r16_s3407` | 3.85% | 13.85% | 4096.0 | 25.77% | 74.23% | 75.38% | 5.00% | 3.12% | 3.12% |
| `randctrl_r16_s42` | 3.08% | 12.31% | 4096.0 | 24.42% | 75.58% | 77.88% | 4.50% | 1.34% | 4.17% |
| `randctrl_r16_s1337` | 2.88% | 11.54% | 4096.0 | 25.38% | 74.62% | 77.31% | 3.00% | 2.23% | 4.17% |
| **`band_0_4`** (axes 1–4) | **16.92%** | **42.31%** | 1469.5 | 53.08% | 46.92% | 56.15% | 31.50% | 8.04% | 7.29% |
| `band_4_16` (axes 5–16) | 4.04% | 14.62% | 4096.0 | 29.23% | 70.77% | 73.65% | 6.50% | 2.23% | 3.12% |
| `band_16_32` (axes 17–32) | 3.85% | 14.62% | 4096.0 | 25.19% | 74.81% | 76.35% | 5.50% | 2.68% | 3.12% |
| `band_32_64` (axes 33–64) | 4.23% | 16.15% | 4096.0 | 24.81% | 75.19% | 76.54% | 5.00% | 3.57% | 4.17% |
| **`top_16`** (axes 1–16) | **17.50%** | 38.46% | 1162.5 | 56.35% | 43.65% | 56.35% | 33.00% | 8.93% | 5.21% |
| **`drop_top_16`** (`fp32`) | **5.38%** | 18.46% | 4096.0 | 25.38% | 74.62% | 75.00% | 8.50% | 3.57% | 3.12% |
| `full_simplerl_ref` (`fp32`) | 19.62% | 43.08% | 1097.0 | 59.62% | 40.38% | 51.15% | 32.50% | 12.50% | 9.38% |

What stands out:
1. **Concentration matches `stable_rank = 3.71`:** `band_0_4` alone recovers **84.1%** of the `bf16` RL lift (`+14.23 pp` vs `base`, 95% CI `[+10.58, +17.88] pp`, `p = 5e-5`; `+13.65 pp` vs `randctrl_mean`, `p = 5e-5`), while `band_4_16`, `band_16_32`, and `band_32_64` all stay within `0.58–0.96 pp` of `randctrl_mean` (`p = 0.156–0.392`).
2. **Sharp necessity contrast vs. `wsp-quantum` Phase 8:** Removing `top_16` in exact `fp32` (`drop_top_16`) collapses `avg@4` to **5.38%** — retaining only **12.9%** of the `fp32` RL lift (`(0.0538 − 0.0327) / (0.1962 − 0.0327)`), though it still holds a small residual edge over `base_fp32` (`+2.12 pp`, `p = 0.0037`, McNemar 7 rescues / 0 regressions). In `wsp-quantum` Phase 8 (`DeepSeek-Prover-V1.5`), removing `top_16` retained `69.4%`. Together, the two runs suggest backup redundancy depends on the update's spectral width rather than being an automatic property of RL.
3. **Confounds to keep front and center (`falsification-gate`):** Notice `base` hits `max_tokens=4096` **74.04%** of the time and loops **76.54%** of the time, while `top_16` drops `max_tokens` truncation to **43.65%** (`median_tokens = 1162.5`). Much of the headline accuracy lift on this base model is **termination/looping relief** — `band_0_4` pushes `pass@4` from `10.77%` to `42.31%` largely because generations actually stop inside the token budget. This aligns with independent findings in [*Steering Out of the Loop* (`arXiv:2611.38097`)](https://arxiv.org/abs/2611.38097), where disabling thinking recovered most of a reproduced weight-editing gain.

### Track B: High-Rank KD+RL Boundary (`Nanbeige4-3B-Thinking-2510 → 2511`, `mean_stable_rank = 282.90`, `max_tokens = 6144`)

Summary artifact: [`results/slice1_nanbeige3b_kd_summary.json`](results/slice1_nanbeige3b_kd_summary.json).

| Arm | `avg@4` | `pass@4` | Median Tok | `hit_eos` | `hit_max` | `looping` | `MATH-500` | `UGPhysics-QM` | `JSON-ToolCall` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_2510` | 62.88% | 70.00% | 2751.0 | 68.85% | 31.15% | 2.31% | 75.50% | 35.71% | 100.00% |
| `top_16` | 62.88% | 70.77% | 2906.5 | 68.27% | 31.73% | 2.12% | 73.50% | 37.50% | 100.00% |
| `top_64` | 64.04% | 70.77% | 3097.5 | 68.27% | 31.73% | 2.88% | 75.50% | 38.39% | 100.00% |
| `randctrl_r64_s3407` | 61.15% | 69.23% | 3103.5 | 65.77% | 34.23% | 3.65% | 70.50% | 36.61% | 98.96% |
| `randctrl_r64_s42` | 62.31% | 69.23% | 2812.0 | 68.08% | 31.92% | 1.73% | 77.50% | 33.04% | 98.96% |
| `randctrl_r64_s1337` | 64.81% | 70.00% | 2625.5 | 70.96% | 29.04% | 2.69% | 75.00% | 40.62% | 100.00% |
| `drop_top_64` | **57.69%** | 64.62% | 3463.5 | 59.62% | 40.38% | 2.31% | 67.00% | 31.25% | 100.00% |
| **`full_proj2d`** (2D only, `2510` embeds/norms) | **57.69%** | 65.38% | 4125.0 | 58.65% | 41.35% | 1.73% | 65.50% | 32.59% | 100.00% |
| `full_2511` (full KD+RL checkpoint) | 60.58% | 70.00% | 3417.5 | 61.54% | 38.46% | 2.12% | 73.00% | 32.59% | 100.00% |

What stands out:
1. **Clean failure mode of low-rank grafting on KD+RL:** Neither `top_16` (`0.00 pp`, `p = 1.0` vs `base_2510`; `+0.13 pp`, `p = 0.961` vs `randctrl_mean`) nor `top_64` (`+1.15 pp`, `p = 0.484` vs `base_2510`; `+1.28 pp`, `p = 0.326` vs `randctrl_mean`) beats the 3-seed random controls (`62.76%` mean, with `s1337` reaching `64.81%`).
2. **Causal ABI split (`full_proj2d` vs `full_2511`):** Transplanting **100%** of the 2D projection deltas while keeping `2510`'s embeddings/`lm_head`/norms (`full_proj2d`) significantly *hurts* performance vs. both `base_2510` (`-5.19 pp`, 95% CI `[-8.65, -2.30] pp`, `p = 0.0017`) and `full_2511` (`-2.88 pp`, 95% CI `[-5.77, -0.38] pp`, `p = 0.0467`), pushing median length to `4125.0` tokens (`41.35%` truncated). `drop_top_64` hurts identically (`57.69%`, `-5.19 pp` vs `base_2510`, `p = 0.00205`). Once the embedding/`lm_head` coordinate system shifts by ~10%, even full-rank 2D weight grafting mismatches the interface.
3. **Budget caveat:** On this 6,144-token budget, `full_2511` itself did not beat `base_2510` (`60.58%` vs `62.88%`, `p = 0.137`, tied `pass@4 = 70.00%`) because `2511` is more verbose (`3417.5` vs `2751.0` median tokens; `38.46%` vs `31.15%` truncated). Spot-checking raw generations confirmed normal `<think>...</think>` formatting and zero duplicate-BOS artifacts.

---

## 3. Slice 2 — Multi-Family OpenEvolve Multi-Donor LoRA Cartridge Distillery

Target base: `DeepSeek-R1-Distill-Qwen-1.5B` (28 layers). Three cached top-64 SVD donor bases (`Nemotron`, `DLER`, `DeepScaleR`) are compiled into a single **35.27 MB (`36,981,896` bytes), `rank=16` PEFT LoRA** hot-swap cartridge using [`scripts/wsp_patch.py`](scripts/wsp_patch.py) (`compile-recipe`).

Search loop: 20 iterations across a 3-family mutator ensemble (`gemini-helium-high`, `muse-glimmer-1-5-30b:high`, `qwen4-35b-a3b:low`) on `dev_suite.jsonl` (`N=154`, MD5 `98b05100d113e8c2c456bdc58b870980`).

### Discovered Recipe (`285b4278d66c`, [`oe_distillery/out2/best/best_program.py`](oe_distillery/out2/best/best_program.py))
`oe_champion` (`wsp_tapered_stem_dler_2_6_r8`, `global_alpha = 0.95`) evolved **opposing depth ramps** across the 28 layers:
- **`Nemotron` (`0:2`, `weight=1.30`)** tapers **down** `1.05 → 0.35` across `L8..L25` (`attn=0.75, mlp=1.05`) — keeps deep STEM reasoning early without overriding late output formatting.
- **`DLER` (`0:2@1.0 + 2:6@0.45`, `weight=1.30`)** ramps **up** `0.65 → 1.35` across `L6..L25` (`attn=0.95, mlp=1.05`) — applies conciseness and termination pressure toward the output end.
- **`DeepScaleR` (`0:8@1.0`, `weight=0.45`)** focuses on mid-layer **MLPs** (`L4..L18`, `0.50 → 0.85`, `attn=0.55, mlp=1.20`).

### Two-Stage Dev Rerank Caught Two Greedy Mirages (`dev_suite.jsonl`, `T=0.6, k=4`, `616` gens/arm)
Before touching the locked holdout, Stage 2 re-evaluated the top-3 greedy (`T=0`) candidates with sampling (`T=0.6, k=4`) against `seed_compose_r2` (`5339a48091cd`) and `base`:
- `285b4278d66c` (`oe_champion`): combined **`0.5854`**, `macro_stem=60.23%`, `macro_ood=71.94%`, `294.13s` wall-clock (`-17.4%` vs seed, `-44.5%` vs base).
- `5339a48091cd` (`seed_compose_r2`): combined `0.5485`, `macro_stem=58.46%`, `macro_ood=63.31%`, `355.91s`.
- `ac9e2900704f` (#2 greedy): dropped to `0.5284` (below seed).
- `8f69f16dade7` (#3 greedy): dropped to `0.5162` (below seed, `guardrail_penalty=0.0065`).

### Locked Holdout Tournament (`private_holdout.jsonl`, `N=179`, `0` errors across all 9 arms)

Summary artifact: [`results/phase2_holdout_tournament.json`](results/phase2_holdout_tournament.json). Primary mode: `sampled_T0.6_k4` (`716` generations/arm).

| Arm | `mSTEM` | `μSTEM` | `mOOD` | `μOOD` | `HE` | `IF` | `JSON-Tool` | Solved STEM Med Tok | `medSTEM` Tok | `hit_max` | `looping` | Wall Sec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_r1_distill_1.5b` | 32.17% | 23.23% | 55.56% | 53.85% | 68.75% | 31.25% | 66.67% | 2773.0 | 6144.0 | 39.94% | 10.47% | 692.06s |
| `randctrl_mean` (3-seed QR+SVD) | 31.53% | 22.18% | 55.23% | 53.69% | 63.33% | 37.08% | 65.28% | 2607.5 | — | — | — | — |
| `uniform_nemotron_r16` | 42.38% | 37.40% | 64.17% | 62.50% | 52.50% | **65.00%** | 75.00% | 3721.0 | 4972.5 | 22.63% | 4.61% | 755.24s |
| `wsp_quantum_seed_compose_r2` | **46.14%** | **40.75%** | 57.92% | 58.17% | 70.00% | 47.50% | **56.25%** | 2346.0 | 2486.5 | 2.93% | 7.26% | 407.77s |
| **`oe_champion` (`285b4278d66c`)** | 45.36% | 40.55% | **65.00%** | **63.46%** | **78.75%** | 41.25% | **75.00%** | **2052.5** | **2142.5** | **1.40%** | 5.31% | **352.58s** |
| `oe_pareto_concise` (`5339a48091cd`*) | 45.69% | 40.35% | 55.97% | 55.29% | 62.50% | 45.00% | 60.42% | 2352.0 | 2467.5 | 3.49% | 5.87% | 407.63s |

*\*In Stage 2 rerank, `oe_pareto_concise` defaulted to the seed recipe `5339a48091cd` (evaluated with a fresh sampling pass), which shows the sampling variance around `seed_compose_r2`'s `HumanEval`/`JSON-ToolCall` guardrail cliff.*

*Greedy `T=0` reference (not primary):* `base` `mSTEM=21.23% / mOOD=56.11% / 2374.0 tok`, `uniform_nemotron_r16` `43.70% / 67.78% / 3642.0 tok`, `seed_compose_r2` `50.57% / 57.78% / 2347.0 tok` (`JSON-Tool=58.33%`), `oe_champion` `47.45% / 67.78% / 2202.0 tok` (`HE=80.0%, JSON-Tool=83.33%`).

### Honest 4-Gate Ruling (`oe_champion` vs. Every Baseline)

- **vs. `base_r1_distill_1.5b`:** `+17.32 pp` micro-STEM (95% CI `[+11.61, +23.23] pp`, `p = 5e-5`), `+9.62 pp` micro-OOD (`p = 0.0233`), **`-33.8%` paired mean solved-STEM tokens** (`p = 5e-5`), **`-49.1%` wall-clock GPU time** (`352.58s` vs `692.06s`).
- **vs. 3-seed spectrum-matched `randctrl_mean`:** `+18.37 pp` micro-STEM (95% CI `[+12.73, +24.08] pp`, `p = 5e-5`), `+9.78 pp` micro-OOD (`p = 0.0037`).
- **vs. `uniform_nemotron_r16`:** `+3.15 pp` micro-STEM (95% CI `[-0.79, +7.09] pp`, `p = 0.140`), **`-44.8%` median / `-48.0%` paired mean solved-STEM tokens** (`2052.5` vs `3721.0`, `p = 5e-5`), **`-53.3%` wall-clock GPU time** (`352.58s` vs `755.24s`), `+26.25 pp` on `HumanEval` (`p = 0.00135`), **offset by `-23.75 pp` on `IFEval` (`p = 0.0043`)**; overall micro-OOD was flat (`+0.96 pp`, `p = 0.925`).
- **vs. hand-tuned `wsp_quantum_seed_compose_r2`:** **STEM tied** (`-0.20 pp` micro-STEM, 95% CI `[-3.74, +3.15] pp`, `p = 1.0`; `-0.78 pp` macro-STEM). `oe_champion` trimmed another **`-12.5%` median / `-12.7%` paired mean solved-STEM tokens** (`p = 5e-5`, `-13.5%` wall-clock), and **rescued OOD guardrails** (`65.00%` vs `57.92%` macro-OOD; `JSON-ToolCall` `75.00%` vs `56.25%`, `p = 0.079`; passing **all 6/6 Gate-4 checks** while `seed_compose_r2` dropped `-10.42 pp` below `base` on `JSON-ToolCall`).
- **Hardcoded gate script vs. pre-registered `STATE.json` criteria:** In `holdout_tournament.py`, `gate1_beats_base_and_ge_seed` used a strict point-estimate check `micro_stem >= seed`, so it returned **`False`** (off by `-0.0020`, `all_4_gates_passed: false`). Under `STATE.json`'s pre-registered Gate 3, note that the `oe_champion − seed` micro-STEM CI lower bound (`-0.0374`) is slightly wider than `-0.03`, and `oe_champion − uniform` micro-OOD (`+0.0096`) is not significant (`p = 0.925`). Both formulations are reported verbatim in [`STATE.json`](STATE.json) and [`phase2_holdout_tournament.json`](results/phase2_holdout_tournament.json) — `oe_champion` is a genuine Pareto improvement on **speed + OOD safety**, not a higher-STEM-accuracy winner over the hand-tuned seed (`0:2` per donor, `r=4` combined, `8.85 MB`).

---

## 4. Six Pre-Launch Bugs Caught by Adversarial Review

Before spending GPU hours, an adversarial review (`Gemini Neon XHigh`) caught 6 methodological/systems bugs that were fixed in code and locked by 32 unit tests:
1. **`bf16` ULP snapping erased `SimpleRL-Zoo-1.5B` residuals:** `0.0495%` deltas vanish when merged into `bf16` weights (`~0.78%` ULP). Fixed by running unmerged LoRAs (independent exponent) and native `vLLM` `float32` for standalone merged arms (`base_fp32`, `drop_top_16`, `full_simplerl_ref`).
2. **Duplicate BOS token on Nanbeige-3B:** String prompts in `vLLM` prepended a second BOS (`[166100, 166100, ...]`). Fixed via pre-tokenized `prompt_token_ids` with `add_special_tokens=False`.
3. **`gpqa_071` context overflow:** `2802 + 6144 = 8946 > 8192`. Fixed by raising `--max-model-len 12288` and forbidding caching of `"error:"` rows.
4. **IFEval `number_paragraphs` ground-truth inversion:** Fixed to split on Google IFEval's `***` delimiter and added LaTeX normalization (`\left`, `\right`, `\tfrac`, `\pm`).
5. **Token-saving Goodharting:** Changed `tok_saving` to measure *solved* STEM items only, gated on accuracy non-regression, with `2.5x` guardrail cliffs and macro-averaged STEM/OOD.
6. **Weak random controls & overlapping bands:** Upgraded random controls to QR+SVD spectrum-matched LoRAs across 3 seeds and enforced non-overlapping `band_weights` validation.

---

## 5. Quickstart & Demo

```bash
# Run all 32 unit tests (wsp_patch + scorers)
python3 -m unittest discover -s phase9/tests -v

# Run the hot-swap LoRA cartridge demo offline (replays verified dev outputs + holdout stats)
python3 phase9/scripts/demo_hot_swap.py --dry-run

# Run live against a vLLM server hosting DeepSeek-R1-Distill-Qwen-1.5B with --enable-lora
python3 phase9/scripts/demo_hot_swap.py --vllm-url http://localhost:8000
```
