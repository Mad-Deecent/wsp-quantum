# wsp-quantum

I'm a systems architect who's deeply curious and always looking for ways to do more with less — especially when it comes to accessibility, enabling others, and being maybe a little militant about freedom, equality, sovereignty, and the spirit of a free and open internet with commoditized intelligence.

This is a personal experiment riding on the shoulders of **actual** researchers and academics — all cited in the [paper's References section](paper/preprint.md#references). I'm not claiming to invent anything here. I'm taking established methodologies, prior art across a few domains, and open-source projects to see how cheaply and effectively we can tune and dissect compact reasoning models on homelab hardware.

It's also a bit of a meta-experiment: giving my local AIs an objective and infrastructure to pursue it, and honestly measuring how effective they can be. What doesn't show up in this repo are the weeks *before* it existed, which were mostly spent clearing infrastructure toil out of the agents' way so they could actually spend their turns on the research instead of fighting Kubernetes. For the unvarnished field notes on where the agents drifted into pretentious academic cosplay, left zombie claims behind, or tripped over our own harness bugs, see **[META_NOTES.md](META_NOTES.md)**.

*(And yeah — every result here, including the ones that flopped, turned out to be truncation artifacts, or got retracted when we pushed on them, stays in the repo right next to the ones that held up.)*

> ## Status: ONGOING EXPERIMENT — ACTIVELY UPDATED
>
> This is a **living lab notebook, not a peer-reviewed paper**. Every number that lands
> here is checked against the archived per-item records in `results/` and the dataset
> digests (MD5/SHA256, Appendix A) before it gets committed — see "How updates land" below.
>
> _Last updated: 2026-12-26. Track changes via git history and `results/`; `paper/preprint.md`
> and `paper/main.tex` are kept in lockstep._

## Timeline & regime

- **Origin:** WSP identification probes (kernel-assisted weight-edit feasibility), mid-December 2026 (~Dec 15–16).
- **Current regime:** began **December 23, 2026**, on homelab serving/training infrastructure finalized that day: model catalogue, capability-based DRA GPU profiles, Dynamo/vLLM serving behind Agent Router. Every stage and result reported here was produced on that stack from that date forward.
- **Comparability** comes from the frozen ruler and per-run regime records, not elapsed time.

## What's here

| Path | Contents |
|---|---|
| `paper/` | Preprint (`preprint.md`; LaTeX `main.tex`) + `references.bib` |
| `META_NOTES.md` | Unvarnished human field notes from the meta-experiment |
| `skills/` | Anonymized agent skills used in this campaign (incl. the upstream paper-writing skill — see [skills/README.md](skills/README.md)) |
| `data/` | Frozen benchmark splits — MD5-pinned in paper Appendix A |
| `results/` | Verified per-stage JSON summaries: the source of every paper number |
| `scripts/` | Deterministic, offline experiment workers (eval, SVD, graft, stats) |
| `k8s/` | Experiment-cluster job manifests (scrubbed of internal identifiers) |
| `LICENSE` | MITNC-1.0 — see License below |

## What actually held up (and what didn't)

- **Low-rank RLVR updates aren't fake, just narrower than we first claimed (Stages 1–2, 3, 7).**
  On `Qwen2-1.5B` (`ProRL`, `DLER`), Rank-1/2 slices of `ΔW` (`0.07–0.14%` of params) beat
  spectrum-matched random noise and keep pace with the full checkpoints (`dler_r2_a1.5`:
  `55.7%` vs `56.6%` full on `xbench`, `+24/−0` vs base, median trace cut nearly in half).
  On `Llama-7B` Lean 4 (`DeepSeek-Prover-V1.5-SFT` → `RL`, blind `miniF2F-test`, `N=244`),
  all 9/9 real grafts sit above SFT (`78`) and random control (`80`) at `83–89/244`,
  recovering `29.4–64.7%` of full RL's `+17` gain — zero truncation confound, no overshoot,
  and no individual arm clears random control at `p<0.05`. Also, the MLP/attention split
  wasn't universal: `Qwen2-1.5B` ProRL was MLP-heavy, while `Llama-7B` Lean 4 split evenly
  (`r8_attn` `85/244` vs `r8_mlp` `84/244`).
- **Our "+11.6 pp over full ProRL" headline was mostly a token-budget story.**
  At `4096` tokens, Rank-2 additive composition (`37.4%`) beat full ProRL (`25.8%`, `p=0.00267`)
  because ProRL kept truncating. Raise the cap to `8192` and they tie (`38.4%` vs `37.4%`,
  `p=0.8830`) — composition just finishes in roughly half the tokens (`2,417` vs `4,982`
  median). Same story for single-parent `graft_r2_a2.0`: nominal in-sample `p=0.0402` on
  `N=304` (`37.2%` vs `31.9%`), but n.s. out-of-sample on `xbench` (`+8/−3`, `p=0.2266`)
  and n.s. at `8192` tokens (`+29/−19`, `p=0.1934`).
- **No, we didn't discover a "law."**
  Five matched pairs (three sharing one base checkpoint) plus one face-plant (`QUASAR-4B`
  at `7.15%` shift → `0%` valid QASM vs `20.3%` random control, even with restored
  embeddings/norms) isn't a law — it's an observed pattern with a giant unmeasured gap
  between `0.43%` and `7.15%`.
- **Our clever `α ∝ 1/‖ΔW‖` hypothesis got wrecked (Follow-up #1).**
  On `DeepScaleR-1.5B` (`xbench`, `N=106`, `results/deepscaler_probe_summary.json`),
  pushing `α` past `2.0` degraded monotonically (`r2_a2.0`: `44/106`, `r2_a3.0`: `34/106`,
  `r2_a4.0`: `20/106`) and collapsed to `2/106` at `α=5.5` (`104/106` truncated/looping).
  Expanding rank instead recovered parity: `r4_a1.5` hit `45/106`, and `r8_a1.5` tied full
  `DeepScaleR` at `46/106` (`+4/−4`, `p=1.0`).
- **Aggressive grafting breaks stuff you weren't looking at (Stage 6B).**
  Single-parent `graft_r2_a2.0` hurts out-of-domain checks (overall `+8/−31`, `p=0.00029`;
  JSON adherence `54.2%` vs `83.3%`, `p=0.0654`; HumanEval `30.0%` vs `60.0%` at `4096`
  tokens, `p=0.0018`). Composition recovers JSON/IFEval — and its scary `4/40` HumanEval
  score turned out to be the `2048`-token audit cap (`25/40` at `4096`; `N=40` underpowered,
  no equivalence claim).
- **3-seed random controls keep us honest (Follow-up #2).**
  Across seeds `3407/42/1337` on `heldout` (`N=64`, `results/multiseed_randctrl_summary.json`),
  random rank-8 hits `13.02% ± 5.02%` (`3407`: `7/64`, `42`: `12/64`, `1337`: `6/64`, mean
  net `+1.33`). Pooled `graft_r2` vs `seed=42` is n.s. (`+12/−6`, `p=0.2379`) because
  `UGPhysics-QM` jumped to `8/24` on `seed=42`; on `GPQA-40` alone, all three seeds sit
  flat at `7.5–10.0%` and `graft_r2` clears every one of them (`p≤0.0117`).
- **Agentic WSP without an RL reference (Stage 5).**
  Giving local `qwen4-35b-a3b` clean sandbox helpers closed the gap with bare
  `gemini-helium` on loop mitigation (net `+2` vs `+1`, a 1-item difference on `N=64`),
  but breaking loops without RL signal mostly turns `missing` into `wrong`.

## In progress / next

- **Stage 7 — Lean 4 formal reasoning (`DeepSeek-Prover-V1.5-SFT` → `V1.5-RL`, COMPLETE & PUBLISHED):**
  - *Blind `miniF2F-test` (`N=244`, single-pass greedy `pass@1`, `max_new_tok=1024`, Lean `v4.9.0`, `maxHeartbeats=200000`, `#print axioms` clean, `BAD_AXIOMS=0` — not comparable to `RMaxTS` 63.5%):* `sft_ref` **78/244 (31.97%)**, `randctrl_all30_r8` **80/244 (32.79%, +3/−1 vs SFT, p=0.6250)**, all **9/9** real SVD grafts **83–89/244 (29.4%–64.7% of RL's +17 gain; `r1` 86/244 +10/−2 p=0.0386 nominal, `r16` 89/244 +19/−8 p=0.0522, `r8_attn` 85/244 +9/−2, `r8_mlp` 84/244 +14/−8)**, `rl_ref` **95/244 (38.93%, +21/−4 vs SFT p=0.00091, +19/−4 vs randctrl p=0.00260)**. No graft overshoots `rl_ref`, no single graft survives multiple-comparison correction or clears `randctrl_r8` individually at p<0.05. See `results/stage7_v15_verified_summary_test.json` and `results/stage7_v15_delta_w_census.json`.
  - *Sampled `T=0.6`, `k=4` check (`4,880` proofs, uniform local Lean `v4.9.0`, `BAD_AXIOMS=0`, `results/stage7_v15_verified_summary_sampled_test.json`):* our greedy `Rank-1` edge **evaporated** under sampling (`avg@4` `331/976` = `33.9%` vs SFT `330/976` = `33.8%`, `p_perm=1.000`; vs `randctrl_r8` `333/976` = `34.1%`, `p_perm=0.919`), while **`Rank-16` (`0.542%` eff. params) held up**: `avg@4` `360/976` (**`36.9%`**, `+30` vs SFT `p_perm=0.0117`, `+27` vs `randctrl_r8` `p_perm=0.0160`, `83.3%` of full RL's `366/976` = `37.5%` lift; `r16` vs RL `p_perm=0.6408`). Binary `pass@4` compressed across all five arms (`105–112/244`, all `p≥0.0923`) — RLVR here mainly sharpens mass onto already-reachable proofs (`4/4` solved: `53 → 63 → 66`). Note: `randctrl_r8` is half the rank of `r16`.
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
  response is non-monotonic near rank 2, purely descriptive since α×rank is uncrossed and n=40 is a diagnostic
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