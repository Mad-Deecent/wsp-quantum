# wsp-quantum

I'm a systems architect who's deeply curious and always looking for ways to do more with less — especially when it comes to accessibility, enabling others, and being maybe a little militant about freedom, equality, sovereignty, and the spirit of a free and open internet with commoditized intelligence.

This is a personal experiment riding on the shoulders of **actual** researchers and academics — all cited in the [paper's References section](paper/preprint.md#references). I'm not claiming to invent anything here. I'm taking established methodologies, prior art across a few domains, and open-source projects to see how cheaply and effectively we can tune and dissect compact reasoning models on homelab hardware.

It's also a bit of a meta-experiment: giving my local AIs an objective and infrastructure to pursue it, and honestly measuring how effective they can be. For the unvarnished field notes on where the agents drifted into pretentious academic cosplay, left zombie claims behind, tripped over our own harness bugs, or quietly steered us onto single-turn benchmarks when my original curiosity was multi-turn fanouts, see **[META_NOTES.md](META_NOTES.md)**.

> ## Status: CLOSED & FROZEN (2026-12-26)
>
> This lab notebook is **frozen as an archived experiment** (no further GPU runs planned here). Every number below is verified against the raw JSON summaries in `results/` and dataset digests in paper Appendix A. We're keeping all receipts, scripts, and negative results public — and moving the verification, provenance, and multi-turn lessons learned here into a fresh repository built around proven multi-turn agentic tooling.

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
6. **Why we're stopping here:**
   We got an honest, narrower answer than the hype, banked a small reusable CLI (`scripts/wsp_patch.py`, unit-tested inside a container), and cancelled the slow CPU-only `Qwen2.5-7B` census job mid-flight rather than sinking more time into diminishing returns.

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
- **Track B.1 & Track D:** `scripts/wsp_patch.py` passed all synthetic `torch` CLI unit tests inside the offline container (after catching a non-contiguous `safetensors` slice bug). The CPU-only `Qwen2.5-7B → {Open-Reasoner-Zero-7B, SimpleRL-Zoo}` SVD census was cancelled mid-run (`58m` in Pair 1) when we chose to freeze this notebook.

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
| `LICENSE` | MITNC-1.0 — see License below |

## Timeline & Reproducibility

- **Origin:** WSP identification probes, mid-December 2026.
- **Experiment regime:** December 23–26, 2026, offline on hardware-isolated MIG slices under fixed seeds with deterministic scorers; frozen splits carry MD5/SHA256 digests in paper Appendix A.
- **Closing gate:** `scripts/audit_paper_numbers.py` verifies `results/*.json` + `data/*.jsonl` digests, and `scripts/publish_research_repo.py` scrubs internal identifiers into a clean clone with a zero-hit PII gate.

## License

`LICENSE` — **MITNC-1.0 ("MIT + NO CLAUDE")**: an MIT-based grant with an express exclusion for defined Excluded Parties (Section 2), including a machine-readable and contractual text-and-data-mining opt-out. Any redistribution, sublicense, or derivative work (including trained weights, datasets, or benchmarks derived from this Work) must remain subject to the exclusion. Copyright (c) 2026 Brandon Williams.
