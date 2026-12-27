# wsp-evolve — Agent Operating Contract

## 1. North Star (Do Not Drift)
Enable multi-turn reasoning and agentic tool reliability on **tiny compute** (3B–7B models running on a single consumer GPU or MIG slice) using **verified, zero-training weight-space LoRA cartridges** and **multi-family evolutionary search (OpenEvolve)**.

Every run must answer a concrete engineering or scientific question tied to this North Star:
1. Does complementary subspace sufficiency (`top-k` vs `drop-top-k`) and disjoint band structure hold on an independent **3B Looped Transformer** (`Nanbeige4.2-3B -> Nanbeige4.3-3B`) and **3B Dense Reasoning** (`Nanbeige4-3B-Thinking-2510 -> 2511`) model?
2. Can family-diverse OpenEvolve (`Carbon/Helium` + `muse-glimmer-1-5-30b` + `qwen4-35b-a3b` at `low` effort) evolve a **non-uniform layer/module/band LoRA cartridge** from pre-cached SVD bases that beats uniform `graft_all_r16` on **(multi-turn / verifier competence + JSON/code guardrail + generated token efficiency)** on a locked holdout?

## 2. Hard Infrastructure & Routing Invariants
- **Local Inference Gateway:** Use Envoy AI Gateway (`http://localhost:8000/v1` or `http://localhost:8000/v1`), **no auth** (`api_key="none"` for SDKs requiring a non-empty string).
  - Served models:
    - `muse-glimmer-1-5-30b` — pass `reasoning_effort: "high"` for agentic/mutator tasks (`low` has template artifacts).
    - `qwen4-35b-a3b` — pass `reasoning_effort: "low"` (or `"none"`) for mutations/plumbing. **NEVER** run `qwen4-35b-a3b` at default `xhigh` in automated mutation loops (exhausts 24K thinking budgets).
    - `qwen-3-embed` — embeddings.
- **BANNED Endpoints & Providers:**
  - **NEVER** use Anthropic or OpenRouter anywhere (hard values & governance ban).
- **GPU host GPU Governance (`Kubernetes`):**
  - **NEVER** touch `gpu-0` or any pod in the `llm` namespace (`qwen4-35b-a3b`, `muse-glimmer-1-5-30b`, `qwen-3-embed`).
  - Run experiment jobs in namespace `wsp-experiments` with:
    - `nodeSelector: {kubernetes.io/hostname: <gpu-node>}`
    - `tolerations: [{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]`
    - Explicit DRA claim (`wsp-mig-1g24gb` or `wsp-mig-2g48gb`). Check `kubectl get resourceclaims -A` before launching.
  - Long GPU evaluations MUST append incrementally to `.jsonl` per item/shard so restarts never lose progress.
- **Frozen Archive:** `.` is **CLOSED & FROZEN**. Read from it or `/work` (`wsp-work`) safely; write all new project outputs under `./phase9` and `/work/wsp_evolve/`.

## 3. Epistemic & Falsification Standards (Zero Academic Cosplay)
- **Banned Prose Inflation:** Do not call empirical patterns across a few checkpoint pairs a "law", "fundamental breakthrough", or "synergistic" without formal interaction tests. Report exact counts (`X/N`), absolute/relative effect sizes, paired p-values, and 95% confidence intervals.
- **Mandatory Confound Gates Before Claiming Results:**
  1. **Parity Gate:** Check tensor key/shape parity, `config.json` (`rope_theta`, `num_loops`, `bos/eos_token_id`, `vocab_size`), and `tokenizer_config.json` (`chat_template`) via `scripts/wsp_patch.py census` *before* running evaluations. Never silently skip mismatched tensors.
  2. **Truncation & EOS Gate:** Report `hit_max_tokens`, `hit_eos`, looping rate, and median/p90 generated tokens on every arm. Never mistake truncation relief for reasoning superiority.
  3. **Sampling Gate:** Greedy (`T=0`) wins can vanish under sampling. Confirm key findings under `T=0.6`, `k >= 4` (or `k=8` at 3B scale) accounting for within-problem sample dependence (paired cluster/problem-level permutation tests).
  4. **Controls Gate:** Every candidate spectral intervention must be tested against:
     - Base/SFT reference and Full RL/post-trained reference.
     - Multi-seed (`>= 3` seeds) rank-matched AND Frobenius-norm-matched random orthogonal controls.
     - **Complementary subspace ablation (`--complement`)**: test what remains when the extracted subspace is *removed* from `ΔW`.
     - OOD / format guardrail (`JSON-ToolCall` + code/tool recovery) so reasoning gains do not silently break structured agentic output.
- **Private Held-Out Discipline (OpenEvolve #514):** Mutators only ever see `dev` split aggregate diagnostics. Final survival is judged once on a locked, untouched `holdout` split with MD5-pinned data files recorded in `STATE.json`.

## 4. State Persistence (Replaces Semantic Memory)
All live state lives in `STATE.json` and `results/*.json` inside this repository. Update `STATE.json` atomically whenever a stage, digest, or checkpoint receipt completes.
