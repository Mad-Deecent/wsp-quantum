---
name: weight-space-programming
description: "Use when running WSP probes, diffs, or model weight edits."
version: 1.0.0
author: Nyx
license: MIT
metadata:
  hermes:
    tags: [wsp, weight-space, mech-interp, evaluation, mig, offline-staging]
    category: mlops
    related_skills: [llm-experiment-harnesses, homelab-gpu-scheduling, openevolve-gpu-arcs]
---

# Weight-Space Programming (WSP) — Executable Homelab Workflow

## When to Use
Use when designing, staging, or executing Weight-Space Programming probes, failure-regime diagnostics, matched-pair `ΔW` censuses, or kernel-assisted model weight edits on homelab MIG slices — especially when handing mechanical execution to local `qwen4-35b-a3b` agents.

Run disciplined, reproducible Weight-Space Programming experiments on homelab MIG slices — from failure-regime diagnosis and offline model staging to matched-pair `ΔW` censuses and kernel-assisted Exp-8 edit loops.

## Core Invariants (non-negotiable)

1. **Diagnose the failure regime before editing weights.** WSP removes localized obstacles hiding latent capability (thinking loops, sycophancy heads, format breaks) or transfers sparse circuits; it does not synthesize missing knowledge. Always run a small full-text diagnostic first (`gen_tokens`, `hit_eos`, `hit_max_tokens`, `is_looping`):
   - *Verbatim thinking loops hiding real reasoning* → proceed with WSP obstacle removal.
   - *Coherent reasoning hitting `max_new_tokens` without EOS* → data/length-truncation training problem, not WSP.
   - *Prompt-echo loops on a base model* → check whether `chat_template.jinja` emits the assistant generation header on `add_generation_prompt=True` before blaming weights.
2. **Never touch production serving weights or live endpoints.** Run all WSP jobs in an isolated experiment namespace (e.g. `<research-namespace>`) on capability-based DRA MIG claims (`profile == "1g.24gb"` for 0.5B–4B BF16 models; `profile == "2g.48gb"` for larger targets). Never pin GPU UUIDs.
3. **Private held-out discipline.** Split benchmarks deterministically (`seed=3407`, record md5) into `practice.jsonl` (visible to the WSP editor during bounded forward passes) and `heldout.jsonl` (strictly evaluator-private, scored only after editing stops).
4. **Minimality ≠ behavioral equivalence.** Always report three axes separately: held-out score delta, paired regressions vs rescues, and edited weight fraction (plus dense/Monte-Carlo census on toy nets).
5. **Test scorers offline before spending GPU time.** Run unit tests verifying left-padding slicing, last balanced `\boxed{}`, operator spacing, missing-vs-wrong separation, and loop detection before submitting any Job.
6. **Follow the skill; do not invent blocks or improvise variants.** The skill and repo encode the complete methodology (offline staging, ΔW census, SVD graft, matched random controls, held-out ruler, scorer tests, k8s deploy). When a step appears blocked, re-read the skill and the repo's existing stage workers/manifests before escalating or substituting a different mechanism — improvisation risks the reproducibility of the frozen methodology. For a new model family, retain the held-out ruler for cross-family comparability; if the family's trained capability differs from STEM MCQ (e.g. Lean-4 theorem provers), check HF datasets for an existing bench (miniF2F-lean4, ProofNet, DeepSeek-ProverBench; the first two are already curated in hf-archive) before building anything, and report the measured result honestly rather than treating ruler choice as a blocker.

## Mechanical Workflow

### Step 1 — Pre-stage models offline (gateway → NFS PVC)

Experiment namespaces block external DNS/internet egress via NetworkPolicy. Sync checkpoints from the gateway onto the shared NFS PVC before launching GPU pods:

```bash
/usr/bin/python3 scripts/sync_hf_model_offline.py \
  --dest <home>/projects/<proj>/work/models \
  --repo <org/model-a> <local-name-a> \
  --repo <org/model-b> <local-name-b>
```

Why: verifies exact byte size against the HF tree API and writes atomically via `.part` files; zero `huggingface_hub` dependency required on the gateway. This gateway sync IS the standard staging path for experiment weights (it is what the established stage runs used); it is distinct from the governed `hf-archive` pull-Jobs, which populate the curated `/mnt/bulk/hf-archive` archive rather than the experiment PVC. Do not substitute a pull-Job for experiment staging, and do not treat ungated-model availability as a blocker.

### Step 2 — Run Stage 1 baseline + matched-pair `ΔW` census

1. Load models inside the pod with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and **`use_kernels=False`** in `AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16, device_map="cuda", use_kernels=False)` (omitting `use_kernels=False` causes `transformers` 5.x to crash trying to fetch Hub kernels offline).
2. Use `scripts/eval_scorers.py` inside the worker:
   - Explicitly set `tokenizer.padding_side = "left"`.
   - Slice generated tokens at `prompt_len = enc["input_ids"].shape[1]` (`out[j, prompt_len:]`), NEVER `enc["attention_mask"].sum(dim=1)` (which leaks system-prompt `\boxed{}` under left-padding).
   - Extract the **last** balanced non-empty `\boxed{...}` (never first `re.search`); normalize `\frac`/`\dfrac` before stripping `{}`; normalize whitespace around algebraic operators; return `"missing"` when no answer exists (never fall back to `text[-200:]`).
   - Persist per-item `verdict`, `gen_tokens`, `hit_eos`, `hit_max_tokens`, `is_looping`, and `full_text` incrementally (`fsync` per batch).
3. For matched-architecture pairs (`W_ref` and `W_base` with identical tensor shapes), compute layer-by-layer `ΔW = W_ref − W_base`: per-tensor relative Frobenius norm, SVD top-1/top-8/top-32 energy concentration, and MLP `down_proj` output-column norms. Save to `/work/analysis/weight_diff_census.json`.

### Step 3 — Deploy & verify the Kubernetes Job

Use `templates/mig-job.yaml` as the base manifest (includes `nvidia.com/gpu` taint toleration, `restricted` PSA securityContext, explicit `ephemeral-storage` bounds, and capability-based DRA claim).

Before creating:
- Snapshot namespace quota & active claims (`kubectl -n <ns> get resourcequota,resourceclaims,pods`).
- Mount `HF_HOME=/work/hf` and `TMPDIR=/work/tmp` on the NFS PVC so ephemeral storage stays minimal.
- **Parallelizing across multiple MIG slices on the same node:** Multiple pods on `<gpu-node>` can mount the same `ReadWriteOnce` NFS PVC simultaneously when partitioned via an `ARM_SET` env var writing disjoint output filenames (e.g. `heldout_<arm>.jsonl` + `stage2b_<arm_set>_summary.json`) — doubles sweep throughput across both `1g.24gb` slices with zero write collisions.
- After `kubectl apply`, verify pod reaches `1/1 Running`, claim shows `allocated,reserved`, and logs clear model load without offline kernel errors before detaching a `notify=true` completion watcher.

### Step 4 — Stage 2 Low-Rank SVD Grafting, Decomposition & Exp-8 Kernel Edits

1. **Mandatory norm- and spectrum-matched random controls:** Never trust a positive edit without a matched random control. Single-layer residual-diff ablations easily produce noisy `+1` fluctuations identical to an orthogonal random direction. For rank-`r` SVD edits (`U[:,:r] * S[:r] @ Vh[:r,:]`), test a **singular-value-spectrum-matched random rank-`r` control** (`rU, _ = qr(randn); rV, _ = qr(randn); (rU * S[:r]) @ rV.T`) and require real edits to clear the random control cleanly. When a deadline-killed multi-arm sweep has banked a positive candidate but lost its matched control arm, complete it with a targeted control-only follow-up job — reuse the same harness, read the baseline per-item records and ΔW census from the output dir instead of re-running them, run only the matched control arm(s), and append results incrementally with per-arm fsync — because a full re-run burns the entire sweep's GPU and leaving the candidate unconfirmed stalls the result.
2. **Rank-compression, scaling & module-decomposition sweep (matched-architecture pairs):** Before running an open-ended search, sweep truncated SVD ranks of `ΔW = W_ref − W_base` (`r ∈ {1, 2, 4, 8}`), moderate scaling factors (`α ∈ {1.0, 1.5}`), and module decomposition (`attn-only` vs `mlp-only` vs `all`), then validate winners at full benchmark N with exact McNemar p-values. Low-rank truncation + moderate scaling (e.g. rank 2 × `α=1.5`, ~0.13% effective params) denoises RL tail variance and can outperform the full reference checkpoint while cleanly separating MLP reasoning lift from Attention regression/loop stabilization.
3. **Agentic Exp-8 kernel edit loop (zero-reference obstacle removal):** Give the WSP editor a sandboxed Python kernel over the local NFS weights (load the `llm-experiment-harnesses` skill for the audit-hook/rlimit sandbox recipe) + a bounded forward-pass RPC against `practice.jsonl` ONLY (zero gradients, hard pass cap, e.g. 20–50 passes). Route open-ended ad-hoc PyTorch circuit discovery to a frontier editor (e.g. `gemini-helium`); reserve local `qwen4-35b-a3b` for structured execution of templated scripts and checklists, as freeform weight-editing loops trigger tensor-index and parameter-key errors on smaller local models. Require single-layer isolation, dose-response sweep, and a matched random control before accepting an edit.
4. Score the saved edited checkpoint once on `heldout.jsonl`, record paired rescues vs regressions, edited weight fraction, and latency/token shift, then write a flat-file verdict.

## Verification Checklist (must pass before reporting done)

- [ ] Scorer unit tests passed locally (left-padding slice, nested/last `\boxed{}`, operator spacing, truncation→`missing`, loop detector).
- [ ] Model safetensors verified on NFS with exact byte counts matching HF API.
- [ ] Pod ran offline (`HF_HUB_OFFLINE=1`, `use_kernels=False`) with `1/1 Running` and clean `Complete` status.
- [ ] Per-item JSONL + summary JSON written to NFS with complete item counts (`practice` and `heldout` disjoint, md5-recorded).
- [ ] Paired rescues vs regressions and exact edited weight count reported (no hand-waved aggregates).
- [ ] Multi-arm GPU sweep sized against its `activeDeadlineSeconds`: project finish = baseline wall + census wall + (n_arms × per-arm wall taken from the FIRST arm's observed items/min, not a burst estimate), and confirm margin before the sweep gets deep. Verify incremental per-batch persistence is present (per-batch `fsync` + append-to-results on arm completion) so a deadline-kill or crash is bounded to ≤1 in-flight arm, never the whole sweep — a partial sweep then remains a valid result.
- [ ] **Flat-file verdict is durable and format-classified.** Record any post-hoc invalidation IN the verdict artifact itself (a `status`/`caveat` field), not only in chat/hindsight — a stale verdict left on disk gets cited by future readers and the paper compiler. And classify an accuracy collapse via the missing-rate / `hit_max` / looping counts before reporting it: a collapse that tracks a missing-rate spike is a generation-format/stop-token artifact, NOT evidence of reasoning-transfer failure.

## Post-Compression Anchor — Lean 4 / `miniF2F` & `<research-namespace>` Quota

- **Toolchain pin (`DeepSeek-Prover-V1.5`):** `leanprover/lean4:v4.9.0` + `mathlib4 @ v4.9.0` (upstream targets `v4.9.0-rc1`; precompiled cache lives at `<home>/projects/wsp-quantum/work/lean_minif2f`, 4,732/4,732 `.olean`s). Do **not** re-investigate or swap Mathlib versions.
- **Header & `π` disambiguation:** Legacy `miniF2F-lean4` headers import `Mathlib.Algebra.BigOperators.Basic`, which does not exist in Mathlib `v4.9.0`. Use `import Mathlib`, `import Aesop`, `open BigOperators Real Nat Topology Rat`, and disambiguate bare `π` → `Real.pi` (verified 244/244 `miniF2F-valid` statements compile cleanly with 0 errors). Keep the canonical V1.5 prompt header (incl. `set_option maxHeartbeats 0`) on the **generation** side only.
- **Verifier soundness (`scripts/minif2f_verifier.py` + `scripts/verify_stage7_v15.py`):** Verify on CPU with a **finite** `maxHeartbeats` budget (`200000`) and process-group kill timeout (`start_new_session=True` + `os.killpg` so `lake` cannot orphan `lean`). Reject `sorry`/`admit`/custom axioms via `#print axioms` (reject `sorryAx` explicitly; allow only `{propext, Classical.choice, Quot.sound}`). Handle optional leading ```` ```lean4 ```` fences before closing-fence truncation.
- **Verifier API & remote fanout contract:** `verify_proof` takes `(item_dict, extract_proof_body(completion, id), lean_dir=...)` — never swallow exceptions with bare `continue` (log errors loudly). On `lean4-minif2f-v1` Substrate fanout, `ok=False` is used for ordinary `compile_error` verdicts (transport errors lack `'valid'`), **and payload `id` MUST equal the exact Lean theorem name** (the actor appends `#print axioms <id>`, so suffixed IDs like `<id>__s0` silently fail every proof with `error: unknown constant`). Chunk large fanout runs (~100 rows) to avoid connection drops, and confirm ≥10-row parity (incl. known-valid proofs) against local `minif2f_verifier.py` before trusting any new caller.
- **Split & comparison discipline:** Sanity-check format/EOS/verifier on `miniF2F-valid` first; keep `miniF2F-test` (`N=244`) blind until evaluation. Never set single-pass greedy (`pass@1`) numbers beside `RMaxTS` (`63.5%`) without stating search budget.
- **Worker guards (`scripts/stage7_v15_worker.py`):** Reject `rank > MAX_SVD_RANK` and `S_c.numel() < rank` loudly (no silent rank truncation). Clamp `eff_max_new = min(MAX_NEW_TOK, 4096 - prompt_len)` and raise if headroom `< 64` (no floor-of-64 overflow past `max_position_embeddings=4096`).
- **Quota & PVC mount check:** `<research-namespace>` quota `trial` caps `limits.memory=96Gi` (a concurrent 1.5B job at `48Gi` blocks a 7B dual-checkpoint SVD job at `64Gi` — check `kubectl -n <research-namespace> get resourcequota` before applying). Add `fsGroupChangePolicy: OnRootMismatch` to pod `securityContext` so NFS ownership scans don't stall startup over the Mathlib `.olean` tree.
