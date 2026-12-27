# wsp-quantum

I'm a systems architect who's deeply curious and always looking for ways to do more with less — especially when it comes to accessibility, enabling others, and being maybe a little militant about freedom, equality, sovereignty, and the spirit of a free and open internet with commoditized intelligence.

This is a personal experiment riding on the shoulders of **actual** researchers and academics — all cited in the [paper's References section](paper/preprint.md#references). I'm not claiming to invent anything here. I'm taking established methodologies, prior art across a few domains, and open-source projects to see how cheaply and effectively we can tune and dissect compact reasoning models on homelab hardware.

It's also a bit of a meta-experiment: giving my local AIs an objective and infrastructure to pursue it, and honestly measuring how effective they can be. For the unvarnished field notes on where the agents drifted into pretentious academic cosplay, left zombie claims behind, tripped over our own harness bugs, or quietly steered us onto single-turn benchmarks when my original curiosity was multi-turn fanouts, see **[META_NOTES.md](META_NOTES.md)**.

> ## Status: CLOSED & FROZEN (2026-12-27 — incl. Phase 9 Final Room Sweep)
>
> This lab notebook is **frozen as an archived experiment** (no further GPU runs planned here). Every number below is verified against the raw JSON summaries in `results/` (and `phase9/results/` for the final sweep) and dataset digests in paper Appendix A. After an anonymous cold external review of the frozen Phase 1–8 repo, one final controlled room-clearing pass was added in [`phase9/`](phase9/README.md) to close the open questions on spectral width, distillation boundaries, and multi-donor LoRA cartridge composition. We're keeping all receipts, scripts, and negative results public.

---

## Plain-English Summary (What Actually Happened)

*(High-level version in my own words. The deeper math, p-values, and tables further down and in `paper/` are **agent-assisted analysis** audited against raw JSONs by script — I'm sharing the receipts transparently, not pretending to have derived SVD proofs myself.)*

1. **The flashy headline didn't hold up once we gave models room to finish.**
   Our early `+11.6 pp` win over full ProRL mostly turned into a tie when we bumped the token cap from `4K` to `8K`. A lot of what looked like "smarter reasoning" was really just stopping loops and finishing in roughly half the tokens.
2. **Simple tests fooled us; harder tests kept us honest.**
   On Lean 4 math proofs, a tiny `Rank-1` patch looked great under greedy decoding — then vanished completely under normal sampling (`T=0.6`, 4 tries). Only a wider patch (`Rank-16`) kept real signal above random noise.
3. **And even that `Rank-16` result wasn't "one secret subspace."**
   When we kept *only* the top 16 SVD patterns, we got ~83% of the RL gain back. When we **threw those 16 patterns away** and kept the rest of the diff, the model *still* kept ~69% of the gain. Plain English: the RL improvement is **redundantly spread out**, not locked in one magic sliver. It also mostly made already-solvable problems pass more reliably rather than solving brand-new ones.
4. **Noise, trade-offs, and limits bit us.**
   Random-patch controls swung hard on small test sets, aggressive edits broke coding scores, and heavily retrained or mismatched checkpoints collapsed outright.
5. **What we *didn't* test (big caveat):**
   - **Every experiment here was single-turn** (one prompt in, one answer out — no tools, no feedback loops, no multi-step retries).
   - **Our largest token budget was `8,192` tokens** on GPQA-198 (`16K–32K+` untested; `DeepSeek-Prover-V1.5` hard-caps at `4,096`).
   - We didn't train the RL checkpoints ourselves — we dissected public checkpoints.
   - My original curiosity was **complex multi-turn research fanouts**. Because single-turn public benchmarks were faster and easier to grade, the project quietly drifted there (logged in [META_NOTES.md §8](META_NOTES.md)).
6. **Why we stopped Phases 1–8 here:**
   We got an honest, narrower answer than the hype, banked a small reusable CLI (`scripts/wsp_patch.py`, unit-tested inside a container), and cancelled the slow CPU-only `Qwen2.5-7B` census job mid-flight rather than sinking more time into diminishing returns.
7. **One final room-clearing pass (`phase9/`, 2026-12-27) closed the open threads.**
   Prompted by a cold external review, we ran a 9-pair GPU streaming SVD census (`<15s`/pair, finishing the cancelled `Qwen2.5-7B` census), tested why Phase 8 showed backup redundancy, mapped the exact distillation failure boundary, and ran a 3-family OpenEvolve search for a hot-swappable `vLLM` LoRA cartridge (`35.27 MB`, `r=16`, zero gradient training):
   - **Pure RL vs. distillation split:** Across 7 pure-RL pairs, updates showed `<0.5%` relative weight displacement (`||ΔW||_F / ||W||_F` — small distributed shifts across parameters, not sparsity), kept embeddings/`lm_head` nearly frozen (`0.00%–0.44%` displacement), and exhibited high spectral concentration (`mean_stable_rank = 3.7–20.9`, measuring concentration rather than literal capability count). Teacher distillation + RL / OPD (`Nanbeige-3B`) reached `9.0%–40.5%` relative weight displacement with broad spectral spread (`mean_stable_rank = 282.9–423.2`) and shifted embeddings/`lm_head` by `9.9%–45.5%`.
   - **Why Phase 8 had redundancy (and when it disappears):** On `Qwen2.5-1.5B → SimpleRL-Zoo-1.5B` (`stable_rank = 3.71`, `N=130`, `T=0.6, k=4`), axes `1–4` alone (`band_0_4`) recovered `84.1%` of the `bf16` RL lift (`16.92%` vs `2.69%` base, `p=5e-5`), while dropping `top_16` in exact `fp32` collapsed `avg@4` to `5.38%` (keeping only `12.9%` of the `fp32` lift). Redundancy tracks spectral width rather than holding across all RL updates — and much of the headline gain on base `Qwen2.5-1.5B` is termination/looping relief (`74.0%` → `43.7%` max-token truncation).
   - **Exact distillation failure boundary:** On `Nanbeige4-3B-Thinking-2510 → 2511` (`stable_rank = 282.9`), `top_16` (`62.88%`) and `top_64` (`64.04%`) did not separate from 3-seed random controls (`62.76%` mean), and transplanting 100% of 2D projection deltas without the ~10% shifted embeddings/norms (`full_proj2d`) *dropped* accuracy to `57.69%` (`-5.19 pp` vs `base_2510`, `p=0.0017`; `-2.88 pp` vs `full_2511`, `p=0.0467`).
   - **Zero-training multi-donor cartridge (`R1-Distill-Qwen-1.5B`, locked `N=179` holdout, `0` errors):** Combining cached SVD bases from `Nemotron`, `DLER`, and `DeepScaleR`, OpenEvolve discovered opposing layer-depth ramps (tapering `Nemotron` down `1.05 → 0.35` in late layers while ramping `DLER` up `0.65 → 1.35`). After a `T=0.6, k=4` dev rerank filtered out two greedy (`T=0`) mirages, `oe_champion` (`35.27 MB`, `r=16`) beat `base` (`+17.32 pp` micro-STEM, `p=5e-5`; `-49.1%` GPU wall-clock `352.6s` vs `692.1s`) and cut solved-STEM median tokens `-44.8%` vs uniform `r=16` (`2,052.5` vs `3,721.0`). Honestly reported: it **tied** our hand-tuned 2-donor seed (`8.85 MB`, `r=4` combined) on STEM (`40.55%` vs `40.75%`, `p=1.0`), while shaving another `-12.5%` off solved tokens and rescuing OOD guardrails (`JSON-ToolCall` `75.00%` vs `56.25%`; `6/6` Gate-4 checks passed).

---

## Agent-Assisted Detailed Results & Receipts

*(Generated, cross-checked, and audited with AI agents against `results/*.json`; full paper draft in [`paper/preprint.md`](paper/preprint.md) and [`paper/main.tex`](paper/main.tex).)*

### Final Stage 7 Track A.1 — Lean 4 `miniF2F-test` (`N=244`, `T=0.6`, `k=4`, `10,736` verified proofs)
Checkpoint pair: `DeepSeek-Prover-V1.5-SFT` → `DeepSeek-Prover-V1.5-RL` (uniform local Lean `v4.9.0`, Mathlib `v4.9.0`, `maxHeartbeats=200000`, `timeout_s=60`, `#print axioms` clean, `BAD_AXIOMS=0` across all 11 arms). Source: [`results/stage7_v15_verified_summary_phase8_a1.json`](results/stage7_v15_verified_summary_phase8_a1.json).

| Arm | `avg@4` | `pass@4` | `0..4` solved dist | vs `sft_ref` (`avg@4`, 20k perm *p*) | vs `rl_ref` (`avg@4`, 20k perm *p*) |
|---|---:|---:|---|---|---|
| `sft_ref` (base SFT) | `330/976 (33.81%)` | `106/244 (43.44%)` | `[138, 16, 9, 28, 53]` | — | `−36` (*p*=`0.0115`) |
| `randctrl_all30_r8` | `333/976 (34.12%)` | `105/244 (43.03%)` | `[139, 15, 10, 22, 58]` | `+3` (*p*=`0.8449`) | `−33` (*p*=`0.0092`) |
| `randctrl_all30_r16_s3407` | `336/976 (34.43%)` | `110/244 (45.08%)` | `[134, 17, 13, 27, 53]` | `+6` (*p*=`0.6121`) | `−30` (*p*=`0.0232`) |
| `randctrl_all30_r16_s42` | `336/976 (34.43%)` | `109/244 (44.67%)` | `[135, 14, 15, 28, 52]` | `+6` (*p*=`0.6551`) | `−30` (*p*=`0.0129`) |
| `randctrl_all30_r16_s1337` | `337/976 (34.53%)` | `104/244 (42.62%)` | `[140, 13, 10, 20, 61]` | `+7` (*p*=`0.5833`) | `−29` (*p*=`0.0463`) |
| `graft_all30_r1` | `331/976 (33.91%)` | `109/244 (44.67%)` | `[135, 16, 20, 17, 56]` | `+1` (*p*=`1.0000`) | `−35` (*p*=`0.0132`) |
| `graft_all30_r4` | `328/976 (33.61%)` | `108/244 (44.26%)` | `[136, 20, 10, 24, 54]` | `−2` (*p*=`0.9289`) | `−38` (*p*=`0.0029`) |
| `graft_all30_r8` | `341/976 (34.94%)` | `108/244 (44.26%)` | `[136, 13, 15, 22, 58]` | `+11` (*p*=`0.4477`) | `−25` (*p*=`0.0556`) |
| `graft_all30_r16` (top 16 only) | `360/976 (36.89%)` | `112/244 (45.90%)` | `[132, 12, 15, 22, 63]` | **`+30` (*p*=`0.0135`)** | `−6` (*p*=`0.6342`) |
| `residual_drop_r16` (everything *except* top 16) | `355/976 (36.37%)` | `107/244 (43.85%)` | `[137, 10, 13, 17, 67]` | **`+25` (*p*=`0.0317`)** | `−11` (*p*=`0.3702`) |
| `rl_ref` (full GRPO RL) | `366/976 (37.50%)` | `110/244 (45.08%)` | `[134, 10, 10, 24, 66]` | `+36` (*p*=`0.0115`) | — |

Key paired checks:
- **3-seed rank-matched `randctrl_r16`:** `[336, 336, 337]`, mean `336.33/976 (34.46%)`, SD `0.58 (0.06%)`.
- **`graft_all30_r16` vs. each `randctrl_r16` seed:** `+24` (*p*=`0.0294` vs `3407`), `+24` (*p*=`0.0174` vs `42`), `+23` (*p*=`0.0563` vs `1337` — borderline on that seed).
- **Necessity test (`residual_drop_r16` vs `graft_all30_r16`):** `−5/976` (`+24/−24` items, `sign_p=1.0`, `perm_p=0.7250`). **Top-16 is sufficient (`83%` of RL lift), NOT necessary (`69%` remains without it).**

### Earlier Key Findings (Archived in `results/`)
- **GPQA-Diamond 8K Pareto (`results/gaqa_pareto_8192_summary.json`):** At `4096` tokens, Rank-2 additive composition (`37.4%`) beat full ProRL (`25.8%`, `p=0.00267`) due to ProRL truncation. At `8192` tokens they tie (`38.4%` vs `37.4%`, `p=0.8830`), with composition using ~52% fewer median tokens (`2,417` vs `4,982`).
- **OOD collateral damage (Stage 6B, `results/stage6b_humaneval_4096_humaneval_4096_summary.json`, `results/stage6b_ood_compose_r2_summary.json`):** Single-parent `graft_r2_a2.0` hurt HumanEval (`30.0%` vs `60.0%` at `4096`, `p=0.0018`) and JSON tool-calling (`54.2%` vs `83.3%`, `p=0.0654`). Composition recovered JSON/IFEval; its earlier `4/40` HumanEval drop was a `2048`-token cap artifact (`25/40` at `4096`).
- **`DeepScaleR` α/rank probe (`results/deepscaler_probe_summary.json`):** Falsified naive inverse-norm α scaling (`r2_a5.5` collapsed to `2/106`, `104/106` looping). Expanding rank (`r8_a1.5`) tied full `DeepScaleR` at `46/106` (`+4/−4`, `p=1.0`).
- **3-seed random controls on `heldout` `N=64` (`results/multiseed_randctrl_summary.json`):** Mean `13.02% ± 5.02%` (`3407`: `7/64`, `42`: `12/64`, `1337`: `6/64`); pooled `graft_r2` vs `seed=42` is n.s. (`p=0.2379`).
- **Negative boundaries:** `QUASAR-4B` (`7.15%` shift → `0%` valid QASM vs `20.3%` random control); `DeepSeek-Prover-V1.5-Base` ↔ `V2-7B` invalidated (`hit_eos=0/64`, RoPE/template confounds, `results/stage7_verdict_invalidated.json`).
- **Greedy Stage 7 (`results/stage7_v15_verified_summary_test.json`):** `sft_ref` `78/244`, `randctrl_r8` `80/244`, 9/9 grafts `83–89/244`, `rl_ref` `95/244`.
- **Track B.1 & Track D:** `scripts/wsp_patch.py` passed all synthetic `torch` CLI unit tests inside the offline container (after catching a non-contiguous `safetensors` slice bug). The CPU-only `Qwen2.5-7B → {Open-Reasoner-Zero-7B, SimpleRL-Zoo}` SVD census was cancelled mid-run (`58m` in Pair 1) when we chose to freeze Phases 1–8 — then completed on GPU in Phase 9 below.

### Phase 9 — Final Room Sweep (`phase9/`, 2026-12-27)
Full tables, paired 20,000-draw permutation tests, 95% bootstrap CIs, and pre-launch bug catches are in [`phase9/README.md`](phase9/README.md). Verified JSON artifacts:
- **9-pair GPU spectral census:** `phase9/results/census_*.json` (`Qwen2.5-1.5B/7B → {SimpleRL-Zoo, ORZ}`, `R1-Distill-1.5B → {DeepScaleR, DLER, Nemotron}`, `Nanbeige4-3B-Thinking-2510 → 2511`, `Nanbeige4.2-3B → 4.3-3B`).
- **Slice 1A (`Qwen2.5-1.5B → SimpleRL-Zoo-1.5B`, 12 arms, `N=130`, `T=0.6, k=4`):** [`phase9/results/slice1_qwen15_simplerl_summary.json`](phase9/results/slice1_qwen15_simplerl_summary.json) — `band_0_4` `16.92%` vs `base` `2.69%` (`p=5e-5`), `top_16` `17.50%`, `fp32` `drop_top_16` `5.38%` (`12.9%` of `fp32` RL lift retained), `full_simplerl_ref` `19.62%`.
- **Slice 1B (`Nanbeige4-3B-Thinking-2510 → 2511`, 9 arms, `N=130`, `T=0.6, k=4`):** [`phase9/results/slice1_nanbeige3b_kd_summary.json`](phase9/results/slice1_nanbeige3b_kd_summary.json) — `base_2510` `62.88%`, `top_16` `62.88%`, `top_64` `64.04%`, `randctrl_r64` mean `62.76%`, `drop_top_64` `57.69%`, `full_proj2d` `57.69%` (`-5.19 pp` vs `base_2510`, `p=0.0017`), `full_2511` `60.58%`.
- **Slice 2 (3-family OpenEvolve LoRA distillery, locked `N=179` holdout, `0` errors):** [`phase9/results/phase2_holdout_tournament.json`](phase9/results/phase2_holdout_tournament.json) — `oe_champion` (`285b4278d66c`, `35.27 MB`, `r=16`) achieved `45.36%` macro-STEM / `40.55%` micro-STEM, `65.00%` macro-OOD (`HumanEval` `78.75%`, `IFEval` `41.25%`, `JSON-ToolCall` `75.00%`), `2,052.5` solved-STEM median tokens, and `352.58s` wall-clock GPU time.

---

## What's here

| Path | Contents |
|---|---|
| `paper/` | Preprint (`preprint.md`; LaTeX `main.tex`) + `references.bib` |
| `META_NOTES.md` | Unvarnished human field notes from the meta-experiment |
| `skills/` | Anonymized agent skills used in this campaign (incl. the upstream paper-writing skill — see [skills/README.md](skills/README.md)) |
| `data/` | Frozen benchmark splits — MD5-pinned in paper Appendix A |
| `results/` | Verified per-stage JSON summaries: the source of every reported number |
| `scripts/` | Deterministic, offline experiment workers (incl. `wsp_patch.py`) |
| `k8s/` | Experiment-cluster job manifests (scrubbed of internal identifiers) |
| `phase9/` | Self-contained Phase 9 final sweep: 9-pair GPU census, band/ABI sweeps, OpenEvolve LoRA distillery, and 32 unit tests |
| `LICENSE` | MITNC-1.0 — see License below |

## Timeline & Reproducibility

- **Origin:** WSP identification probes, mid-December 2026.
- **Experiment regime:** December 23–27, 2026, offline on hardware-isolated MIG slices under fixed seeds with deterministic scorers; frozen splits carry MD5/SHA256 digests in paper Appendix A (Phases 1–8) and `phase9/STATE.json` (Phase 9).
- **Closing gate:** `scripts/audit_paper_numbers.py` verifies `results/*.json` + `data/*.jsonl` digests, and `scripts/publish_research_repo.py` scrubs internal identifiers into a clean clone with a zero-hit PII gate.

## License

`LICENSE` — **MITNC-1.0 ("MIT + NO CLAUDE")**: an MIT-based grant with an express exclusion for defined Excluded Parties (Section 2), including a machine-readable and contractual text-and-data-mining opt-out. Any redistribution, sublicense, or derivative work (including trained weights, datasets, or benchmarks derived from this Work) must remain subject to the exclusion. Copyright (c) 2026 Brandon Williams.
