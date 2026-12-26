# wsp-quantum

Weight-space dissection of reinforcement-learning fine-tuning in compact reasoning
models: how much of an RLVR delta is functionally load-bearing, and whether low-rank
spectral subspaces of that delta can stand in for the full checkpoint.

> ## Status: ONGOING EXPERIMENT — ACTIVELY UPDATED
>
> This repository is a **living research record, not a frozen artifact**. It is updated
> as experiment stages complete. Every number that lands here is audited against the
> archived per-item result records and dataset digests (MD5/SHA256, listed in the
> paper's Appendix A) *before* it is committed — see "How updates land" below.
>
> Negative results and boundary experiments carry the same weight as positive ones:
> spectrum-matched random controls, the QUASAR basis-rotation collapse, and the
> out-of-domain degradation caused by aggressive spectral amplification are all part
> of the record, not footnotes. The preprint is **not peer-reviewed**; all results are
> single-lab, homelab-hardware results; and the Limitations section (paper §8) is
> explicit about which findings build on published prior art, what is new here, and
> where improving one capability via weight-space editing can degrade others.
>
> _Last updated: 2026-12-25. Track changes via the commit history and the `results/`
> directory; the paper (`paper/preprint.md`, `paper/main.tex`) is updated in lockstep._

## Timeline & regime

- **Origin:** WSP identification probes (kernel-assisted weight-edit feasibility), mid-December 2026 (~Dec 15–16).
- **Current regime:** began **December 23, 2026**, on homelab serving/training infrastructure finalized that day: model catalogue, capability-based DRA GPU profiles, Dynamo/vLLM serving behind Agent Router. Every stage and result reported here was produced on that stack from that date forward.
- **Comparability** comes from the frozen ruler and per-run regime records (`STATUS.md` / `NOW.md`), not elapsed time.

## What's here

| Path | Contents |
|---|---|
| `paper/` | Preprint (`preprint.md`; LaTeX `main.tex`) + `references.bib` |
| `data/` | Frozen benchmark splits — MD5-pinned in paper Appendix A |
| `results/` | Verified per-stage JSON summaries: the source of every paper number |
| `scripts/` | Deterministic, offline experiment workers (eval, SVD, graft, stats) |
| `k8s/` | Experiment-cluster job manifests (scrubbed of internal identifiers) |
| `LICENSE` | MITNC-1.0 — see License below |

## Completed (Stages 1 → 6B)

- **Spectral compression law (Stages 1–2).** On Qwen2-1.5B RLVR pairs, Rank-1/2
  singular subspaces of ΔW (0.07–0.14% of parameters) carry essentially all of the
  cross-benchmark STEM gain. Rank-2 at α=2.0 outperforms the full 100% RL checkpoint
  (37.2% vs 31.9% on a disjoint N=304 suite; two-sided McNemar p=0.0402). MLP
  subspaces carry the GPQA-Diamond gain; attention projections suppress regressions.
- **Replication and zero-retraining composition (Stages 3–5).** Independent replication
  on DLER-R1 (Rank-2, α=1.5 matches full DLER while halving median trace length);
  additive composition of two spectral patches surpasses both full parent checkpoints
  across all 198 GPQA-Diamond questions (37.4%, p=0.00267). Controlled zero-reference
  agentic WSP trials separate loop suppression from reasoning acquisition.
- **Boundary law and OOD audit (Stages 4B, 6A, 6B).** Heavy SFT+RL (QUASAR Qwen3-4B,
  7.15% relative weight shift) rotates internal bases — low-rank grafts collapse even
  at Rank-64. Aggressive single-parent amplification degrades practical out-of-domain
  behavior (overall OOD suite +8/-31 vs. base, p=0.00029; JSON adherence 54.2% = 13/24 vs. 20/24, p=0.0654; HumanEval Pass@1 30.0% vs. base 60.0%
  at the standard 4096-token cap, p=0.0018 — the 2.5% figure was the 2048-token
  audit cap, where 39/40 items truncated); spectral composition removes the
  JSON/IFEval regressions, and its 2048-cap HumanEval deficit proves to be
  truncation (Rank-2 composition 4/40 → 25/40 at 4096; indistinguishable from
  base, N=40 underpowered — no equivalence claim). Both are reported in
  full rather than curated away.

## In progress / next

- **Stage 7 — Lean 4 formal reasoning (`DeepSeek-Prover-V1.5-SFT` → `V1.5-RL`, COMPLETE & PUBLISHED):**
  - *Blind `miniF2F-test` (`N=244`, single-pass greedy `pass@1`, `max_new_tok=1024`, Lean `v4.9.0`, `maxHeartbeats=200000`, `#print axioms` clean, `BAD_AXIOMS=0` — not comparable to `RMaxTS` 63.5%):* `sft_ref` **78/244 (31.97%)**, `randctrl_all30_r8` **80/244 (32.79%, +3/−1 vs SFT, p=0.6250)**, all **9/9** real SVD grafts **83–89/244 (29.4%–64.7% of RL's +17 gain; `r1` 86/244 +10/−2 p=0.0386 nominal, `r16` 89/244 +19/−8 p=0.0522, `r8_attn` 85/244 +9/−2, `r8_mlp` 84/244 +14/−8)**, `rl_ref` **95/244 (38.93%, +21/−4 vs SFT p=0.00091, +19/−4 vs randctrl p=0.00260)**. No graft overshoots `rl_ref`, no single graft survives multiple-comparison correction or clears `randctrl_r8` individually at p<0.05. See `results/stage7_v15_verified_summary_test.json` and `results/stage7_v15_delta_w_census.json`.
  - *Invalidated / boundary data:* `DeepSeek-Prover-V1.5-Base` ↔ `DeepSeek-Prover-V2-7B`
    on the matched GPQA+UGPhysics MCQ ruler is **boundary data only** (not a reasoning-transfer
    result): baseline `hit_eos=0/64` (`missing=33/64`), graft arms collapsed on format/stop-token
    artifacts (`missing=51–59/64`), and the pair mixes 4K→64K YaRN RoPE extension + 671B-distill
    SFT + RL. See `results/stage7_verdict_invalidated.json`.
  - *Revision v2 framing:* Reframed paper around the two-axis **Pareto frontier (accuracy-vs-token-budget efficiency) + low-rank compressibility** thesis, separating in-sample GPQA-198 selection from out-of-sample `xbench` (`N=106`, `r2_a2.0` vs ProRL `+8/−3, p=0.2266`, n.s.).
  - *Revision v2.1 follow-ups:* `DeepScaleR` α/rank probe on `xbench` (`N=106`, `results/deepscaler_probe_summary.json`): `r2_a2.0` 44/106, `r2_a5.5` collapses to 2/106 (104/106 truncated/looping — falsifies naive inverse-norm α scaling), `r8_a1.5` ties full `DeepScaleR` 46/106 (+4/−4, p=1.0). 3-seed spectrum-matched random controls on `heldout` (`N=64`, `results/multiseed_randctrl_summary.json`): mean 13.02% ± 5.02% (3407: 7/64, 42: 12/64, 1337: 6/64); pooled `graft_r2` vs seed 42 is +12/−6 (p=0.2379, n.s., QM-24 jumped to 8/24), while GPQA-40 stays flat 7.5%–10.0% (`graft_r2` beats all three seeds at p<=0.0117).
  - *Deferred:* Llama-3.1-8B ↔ DeepSeek-R1-Distill-Llama-8B (*distillation* delta, not RLVR)
    and optional Apache-2.0 Goedel-Prover-V2-8B replication.
- **LoRA-space spectral denoising diagnostics** (26B MoE QLoRA adapter, 40-item
  diagnostic slice) — complete, all three arms banked: Rank-2 + α=1.5 nets +8/−0
  (acc 0.40), full-rank + α=1.35 nets +3/−0 (0.275), and Rank-4 + α=1.5 is a wash
  (+2/−2, the diagnostic's first regressions; acc 0.20 = base level). The rank
  response is non-monotonic with an optimum near rank 2 — directionally consistent
  with the full-model boundary law, but α×rank is uncrossed and n=40 is a diagnostic
  slice. Per-arm records ship as `results/spectral_diag40_summary.json`.
- **Tradeoff mapping:** bounding cross-domain degradation (rank × α × module scope)
  and testing whether gradient-based repair (domain-targeted LoRA) can recover
  degraded capabilities without undoing the spectral gain.

## How updates land (mechanical loop)

1. An experiment stage completes → per-item JSONL/JSON records land on durable
   storage (never stdout-only).
2. `scripts/audit_paper_numbers.py` verifies every paper number against those records
   and the dataset digests; `PAPER_AUDIT_OK` is required before anything ships.
3. The paper (`preprint.md` + `main.tex`) is updated in lockstep, and the
   AI-assistance provenance disclosure is kept accurate against the session ledger.
4. `scripts/publish_research_repo.py` stages onto a clean clone of this remote,
   scrubs all internal identifiers, enforces a zero-hit PII gate, pushes, and verifies
   the remote HEAD.

## Reproducibility

All experiments ran offline on hardware-isolated MIG slices under fixed seeds with
deterministic scorers; frozen splits and exported spectral patches carry MD5/SHA256
digests in the paper's Appendix A (reproducibility appendix). Exact commands and
environment details are in the scripts' headers and the paper.

## License

`LICENSE` — **MITNC-1.0 ("MIT + NO CLAUDE")**: an MIT-based grant with an express
exclusion for defined Excluded Parties (Section 2), including a machine-readable and
contractual text-and-data-mining opt-out. Any redistribution, sublicense, or
derivative work (including trained weights, datasets, or benchmarks derived from this
Work) must remain subject to the exclusion. Copyright (c) 2026 Brandon Williams.