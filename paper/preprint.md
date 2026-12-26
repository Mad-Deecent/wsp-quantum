# Low-Rank Spectral Dissection, Amplification, and Zero-Retraining Composition of Reinforcement Learning Updates in Reasoning Language Models

**Brandon Williams**  
*Independent Systems Research — Preprint Draft (December 24, 2026)*  
*(LaTeX arXiv source + BibTeX: `paper/main.tex`, `paper/references.bib`)*

*Regime: the experiments reported here began December 23, 2026, on homelab serving and training infrastructure finalized that day (model catalogue, capability-based DRA profiles, Dynamo/vLLM serving behind Agent Router); the program's conceptual origin (WSP identification probes) dates to mid-December 2026. Per-run regime and ruler records are archived alongside each stage.*

---

## Abstract

Reinforcement learning with verifiable rewards (RLVR) yields large reasoning gains in compact language models, yet full-parameter training obscures what fraction of the parameter shift is functionally load-bearing and frequently induces verbosity/truncation tradeoffs. We conduct a controlled weight-space study across five matched base–RL pairs spanning three dense Transformer architectures (`Qwen2-1.5B`, `Qwen3-4B`, and `Llama-7B`) and eight deterministic evaluations spanning natural-language STEM (GPQA-Diamond, $N=198$; UGPhysics-QM, $N=56$; MATH-500, $N=50$), quantum circuit synthesis (OpenQASM 3.0, $N=64$), formal theorem proving in Lean 4 (`miniF2F-test`, $N=244$), and a practical out-of-domain (OOD) audit (HumanEval, $40$; IFEval, $39$; JSON tool-calling, $24$). Our central finding is governed by two axes: *low-rank compressibility* and the *accuracy-versus-token-budget Pareto frontier*.

First, on `DeepSeek-R1-Distill-Qwen-1.5B` $\to$ `Nemotron-ProRL-1.5B`, retaining only Rank-2 singular components ($0.133\%$ effective parameters, $750\times$ compression) with $\alpha=2.0$ achieves **$37.2\%$ ($113/304$)** on the $N=304$ suite vs. $31.9\%$ ($97/304$) for full ProRL at $4096$ tokens (in-sample selected over GPQA-198; pooled $p=0.0402$; out-of-sample `xbench` $N=106$: $51/106$ vs. base $+16/-0$, $p=3.1\times 10^{-5}$, and vs. full ProRL $+8/-3$, $p=0.2266$, n.s.), while a spectrum-matched random control yields net $0$. Additive composition of two $4.78\text{ MB}$ Rank-2 patches (`ProRL` $\alpha=1.5$ + `DLER` $\alpha=1.0$; $0.266\%$ parameters) reaches **$37.4\%$ ($74/198$)** on GPQA-198 at $4096$ tokens ($+11.6\text{ pp}$ vs. full ProRL, $p=0.00267$; truncations $136 \to 13$; median tokens $-40\%$). Crucially, raising the cap to $8192$ tokens clarifies that this headline gap is primarily a *token-budget / termination shift* rather than a higher reasoning ceiling: Rank-2 composition scores **$38.4\%$ ($76/198$)** vs. full ProRL **$37.4\%$ ($74/198$, $p=0.8830$)** using ${\sim}52\%$ fewer median tokens ($2417$ vs. $4982$, $1$ vs. $13$ truncations), and `nem_r2_a2.0` reaches $42.4\%$ ($84/198$) vs. $37.4\%$ ($p=0.1934$, n.s.).

Second, testing a third architecture with a loop-free, formally verified target—matched `DeepSeek-Prover-V1.5-SFT` $\to$ `RL` (`Llama-7B`, mean relative shift $0.004323$, $30\times$ smaller than `Base`$\to$`SFT`) on blind `miniF2F-test` ($N=244$, single-pass greedy `pass@1`, Lean `v4.9.0`, `#print axioms` clean)—confirms directional low-rank transfer without truncation confounds: full RL improves $78 \to 95/244$ ($+21/-4$, $p=0.00091$), spectrum-matched random control sits at $80/244$ ($+3/-1$, $p=0.6250$), and all $9/9$ real SVD grafts (`r1`–`r16`, `r2_a1.5/2.0`, `r8_attn/mlp`) land at $83\text{–}89/244$ ($29.4\%\text{–}64.7\%$ of RL's $+17$ gain) with no overshoot above full RL and comparable attention/MLP contributions (individual-arm $p$-values are nominal across the greedy sweep and do not clear random control individually at $p<0.05$). Under $T=0.6$ sampling ($k=4$, $4{,}880$ verified proofs), binary `pass@4` compresses tightly ($105\text{–}112/244$, all $p \ge 0.0923$) and the greedy Rank-1 edge disappears (`avg@4`: $33.9\%$ vs. SFT $33.8\%$, $p_{\text{perm}}=1.000$), whereas Rank-16 ($0.542\%$ eff. params) captures $83.3\%$ ($30/36$) of full RL's `avg@4` lift ($36.9\%$ vs. SFT $33.8\%$, $p_{\text{perm}}=0.0117$; vs. `randctrl_r8` $34.1\%$, $p_{\text{perm}}=0.0160$).

Third, our $N=103$ OOD audit shows aggressive single-parent amplification (`r2_a2.0`) degrades overall OOD ($+8/-31$ vs. base, $p=0.00029$) and HumanEval at $4096$ tokens ($30.0\%$ vs. $60.0\%$, $p=0.0018$), while composition mitigates JSON/IFEval drops and recovers HumanEval from $4/40$ ($2048$ cap) to $25/40$ ($4096$ cap). Finally, `QUASAR` (`Qwen3-4B`, $7.15\%$ shift) establishes a basis-rotation failure boundary ($0\%$ validity even with restored embeddings/norms vs. $20.3\%$ random control), and zero-reference agentic WSP confirms structured tooling closes the local-vs-frontier loop-removal gap without substituting for RL reasoning signal.

---

## 1. Introduction

Much of the current frontier in automated reasoning assumes datacenter-scale compute budgets, proprietary training pipelines, and closed-weight endpoints. A growing body of open work—including autonomous single-GPU experimentation (`autoresearch` [15]), open-ended self-modifying agent architectures [16], and gradient-free weight-space programming [6]—raises a complementary question: *which components of post-training updates are low-dimensional and editable on modest local hardware?* We study this question systematically across natural-language STEM reasoning, quantum circuit synthesis, and formal proof authoring in Lean 4 [17].

Post-training via reinforcement learning with verifiable rewards (RLVR) has become a primary driver of reasoning gains in compact open-weight language models [1][2][3]. In $1.5\text{B}\text{–}4\text{B}$ models, RLVR routinely yields substantial accuracy jumps on graduate-level STEM evaluations alongside sharp reductions in degenerate repetition loops and runaway chain-of-thought (CoT) traces. Yet full-parameter RLVR updates billions of weights densely, making local iterative experimentation expensive and leaving three core questions unresolved:

1. **Effective dimensionality and localization:** What fraction of an RLVR update $\Delta W = W_{\mathrm{RL}} - W_0$ is causally responsible for reasoning improvements, and how is that signal partitioned between attention and feed-forward (MLP) sublayers?
2. **Denoising, amplification, and composition:** Can post-hoc low-rank spectral truncation and scaling ($\alpha > 1$) remove optimization noise from RLVR checkpoints, and can ultra-compact spectral patches from distinct RL objectives (e.g., prolonged STEM reasoning and length compression) be composed additively without retraining?
3. **Boundaries of weight-space editing:** Under what spectral regimes does low-rank grafting fail, and how does post-hoc RL subspace editing compare empirically to zero-reference agentic weight-space programming (WSP) [6]?

We investigate these questions through a controlled experimental study across five matched base–RL pairs spanning three dense architectures (`Qwen2-1.5B`, `Qwen3-4B`, and `Llama-7B`) and eight deterministic evaluations (STEM: GPQA-Diamond [12], UGPhysics Quantum Mechanics [13], MATH-500 [14]; OpenQASM 3.0 [5]; Lean 4 `miniF2F-test` [18]; and the $N=103$ OOD audit). All evaluations enforce strict left-padding token slicing, balanced final-`\boxed{}` extraction, and exact two-sided McNemar tests on strictly disjoint item sets.

---

## 2. Methodology and Experimental Protocol

### 2.1 Spectral Truncation, Amplification, and Composition

Let $W_\ell^{(0)} \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$ denote a 2D projection weight matrix at layer $\ell$ of a base Transformer and $W_\ell^{\mathrm{RL}}$ the corresponding matrix after reinforcement learning. Define the parameter update $\Delta W_\ell = W_\ell^{\mathrm{RL}} - W_\ell^{(0)}$ with compact SVD $\Delta W_\ell = U_\ell \Sigma_\ell V_\ell^\top$, where $\sigma_{\ell,1} \ge \dots \ge \sigma_{\ell,k} \ge 0$. For target rank $r \ll \min(d_{\mathrm{out}}, d_{\mathrm{in}})$ and scalar amplification factor $\alpha > 0$, we construct the denoised spectral graft:

$$\widehat{\Delta W}_\ell^{(r, \alpha)} = \alpha \sum_{i=1}^{r} \sigma_{\ell, i}\, u_{\ell, i} v_{\ell, i}^\top, \qquad W_\ell^{\mathrm{edit}} = W_\ell^{(0)} + \widehat{\Delta W}_\ell^{(r, \alpha)}$$

For 1D bias parameters present in `Qwen2` attention projections, $\widehat{\Delta b}_\ell^{(\alpha)} = \alpha (b_\ell^{\mathrm{RL}} - b_\ell^{(0)})$. The effective parameter count for a rank-$r$ 2D factor is $r(d_{\mathrm{out}} + d_{\mathrm{in}})$, serialized compactly in `bfloat16` as $A_\ell = U_{\ell, :r}\Sigma_{\ell, :r}^{1/2}$ and $B_\ell = \Sigma_{\ell, :r}^{1/2} V_{\ell, :r}^\top$.

Given $M$ distinct RL checkpoints $\{W^{\mathrm{RL}, m}\}_{m=1}^M$ sharing the exact same base $W^{(0)}$, zero-retraining spectral composition adds their compact low-rank factors directly in weight space:

$$W_\ell^{\mathrm{comp}} = W_\ell^{(0)} + \sum_{m=1}^{M} \alpha_m\, \widehat{\Delta W}_{\ell, m}^{(r_m, 1)}$$

### 2.2 Spectrum-Matched Random Controls

To separate genuine mechanistic structure from generic weight perturbation or regularization effects, we construct *singular-value-spectrum-matched random controls*. For each matrix $\Delta W_\ell$, we draw independent Gaussian matrices $G_U \in \mathbb{R}^{d_{\mathrm{out}} \times r}$ and $G_V \in \mathbb{R}^{d_{\mathrm{in}} \times r}$, compute thin QR factorizations $\tilde{U}_\ell = \mathrm{QR}(G_U)$ and $\tilde{V}_\ell = \mathrm{QR}(G_V)$, and apply $\Delta W_\ell^{\mathrm{rand}} = \alpha \tilde{U}_\ell \Sigma_{\ell, :r} \tilde{V}_\ell^\top$. This control preserves the exact layer-wise Frobenius norm and singular value spectrum $\Sigma_{\ell, :r}$ while randomizing left and right singular subspaces. For single-layer residual ablation experiments (Section 6), random directions are additionally Gram–Schmidt orthogonalized against the harvested contrastive loop vector.

### 2.3 Model Pairs, Benchmarks, and Evaluation Hygiene

We first study four matched base–RL pairs across two dense architectures (with the fifth pair, `DeepSeek-Prover-V1.5-SFT` $\to$ `RL` on `Llama-7B`, evaluated in Section 7):
- **`DeepSeek-R1-Distill-Qwen-1.5B`** ($1.777\text{B}$ parameters, 28 layers, $d=1536, d_{\mathrm{ff}}=8960$) [1] paired with: (a) `nvidia/Nemotron-Research-Reasoning-Qwen-1.5B` (ProRL [2]), (b) `nvidia/DLER-R1-1.5B-Research` (DLER [3]), and (c) `agentica-org/DeepScaleR-1.5B-Preview` [4].
- **`Qwen/Qwen3-4B-Instruct-2507`** ($4.022\text{B}$ parameters, 36 layers, $d=2560, d_{\mathrm{ff}}=9728$) paired with `Benyucong/rl_quantum_4b` (QUASAR [5]).

All benchmark splits are frozen with recorded MD5 hashes (Appendix A):
- **`practice` ($n=24$) and `heldout` ($n=64$):** Disjoint stratified splits (seed 3407) of `GPQA-Diamond` (16 practice, 40 held-out; 4-way MCQ) and single-numeric `UGPhysics/QuantumMechanics` (8 practice, 24 held-out). `heldout` is never exposed during screening or agentic editing.
- **Full `GPQA-Diamond` ($N=198$) and `xbench` ($N=106$):** All 198 GPQA-Diamond items plus 50 randomly sampled `MATH-500` items and all 56 clean single-numeric `UGPhysics/QuantumMechanics` items. The pooled $N=304$ suite ($198+106$) has zero item overlap; for composition analyses combining `heldout` and `xbench`, we deduplicate strictly by item ID to obtain a disjoint $N=146$ union ($40$ GPQA-Diamond $+ 56$ UGPhysics-QM $+ 50$ MATH-500).
- **QUASAR OpenQASM 3.0 ($N=64$):** 64 test-split quantum optimization circuits ($\le 10$ qubits; QAOA, VQE, Adaptive-VQE across 8 graph families) from `Benyucong/graph-data-quantum-rl`. Every generated circuit is graded by a deterministic pure-NumPy OpenQASM 3.0 parser and exact $2^n$ statevector simulator computing $\langle \psi | H_C | \psi \rangle$ over Qiskit-ordered Pauli-$Z$ Hamiltonians, verified against all 64 official reference circuits ($64/64$ valid, median $|E_{\mathrm{sim}} - E_{\mathrm{Qiskit}}| = 2.1 \times 10^{-5}$).

All evaluations use greedy decoding (`do_sample=False`) in `bfloat16` with explicit left-padding (`padding_side="left"`) and post-prompt slicing at the padded input width `enc["input_ids"].shape[1]`. Generation cap is $4096$ tokens for 1.5B evaluations ($2048$ for practice screening and 4B QASM). Answers are extracted from the *last* balanced non-empty `\boxed{}` expression; unboxed or truncated outputs are scored strictly as `missing`. For four-way GPQA-Diamond items the option letter is extracted by `extract_mcq_letter`: a standalone A–D inside the last balanced `\boxed{}` (or a box whose non-letter characters strip to exactly one A–D); failing that, the last explicit answer cue (`final answer is`, `answer is`, `correct answer is`, `option`, or a bolded single letter) in the text following the final `</think>` (or the final 400 characters when no thinking block is closed); items with no extractable letter are scored `missing`. Verbatim looping is flagged when any 30-character substring repeats $\ge 4$ times in the final 1,200 characters or tail 4-gram uniqueness falls below $0.45$.

---

## 3. Mechanistic Dissection and Rank-Compression Frontier

Computing $\Delta W = W_{\mathrm{Nemotron}} - W_{\mathrm{DeepSeek}}$ across all 339 shared tensors reveals a small, mid-late-concentrated perturbation: mean relative Frobenius norm across 2D projections is $0.00350$ (max $0.00794$). Summed layer-wise relative deltas peak sharply in layers 14–19 (top six layers: L17, L16, L15, L14, L19, L18; $50\text{–}68\%$ depth). `L17.self_attn.v_proj.bias` exhibits the largest relative shift in the network ($0.00794$), while `L17.self_attn.v_proj.weight` concentrates $20.5\%$ of its Frobenius delta energy in Rank-1 and $42.4\%$ in Rank-8. Across module types, `mlp.down_proj` has the highest mean relative shift ($0.00490$), followed by `self_attn.k_proj` ($0.00484$) and `mlp.up_proj` ($0.00479$).

**Table 1.** *Private held-out evaluation ($n=64$: 40 GPQA-Diamond + 24 UGPhysics-QM, 4096 tokens) of spectral grafts ($\alpha=1.0$), module decompositions, and controls on `DeepSeek-R1-Distill-Qwen-1.5B`.*

| Model / Intervention | Eff. Params | Overall (64) | GPQA-D (40) | QM (24) | Loop | Closed `</think>` | Paired vs. Base |
|---|---:|---:|---:|---:|---:|---:|---|
| `DeepSeek-R1-1.5B` (Base) | 0% | 10.9% (7) | 5.0% | 20.8% | 25 | 18 | — |
| `randctrl_all28_r8` (Control) | 0.523% | 10.9% (7) | 10.0% | 12.5% | 16 | 19 | +4 / -4 (net 0, $p=1.00$) |
| `graft_all28_r8_attn_only` | 0.126% | 12.5% (8) | 12.5% | 12.5% | 19 | 18 | +4 / -3 (net +1) |
| `graft_all28_r8_mlp_only` | 0.397% | 23.4% (15) | 30.0% | 12.5% | 15 | 17 | +11 / -3 (net +8) |
| `graft_all28_r1` ($1{,}470\times$) | 0.068% | 23.4% (15) | 25.0% | 20.8% | **9** | **26** | +10 / -2 (net +8, $p=0.039$) |
| **`graft_all28_r2` ($750\times$)** | **0.133%** | **28.1% (18)** | **32.5%** | **20.8%** | 11 | 23 | **+13 / -2 (net +11, $p=0.007$)** |
| `graft_all28_r4` | 0.263% | 20.3% (13) | 20.0% | 20.8% | 12 | 26 | +7 / -1 (net +6) |
| `graft_all28_r8` | 0.523% | 23.4% (15) | 27.5% | 16.7% | 11 | 21 | +9 / -1 (net +8) |
| `Nemotron-ProRL-1.5B` (Full RL) | 100% | 26.6% (17) | 30.0% | 20.8% | 13 | 22 | +11 / -1 (net +10) |

Three mechanistic findings stand out: (1) the spectrum-matched random Rank-8 control yields exactly net $0$ ($+4/-4$, $p=1.0$), ruling out generic perturbation effects; (2) MLP-only Rank-8 recovers $100\%$ of ProRL's GPQA-Diamond lift ($30.0\%$, net $+8$) while attention-only Rank-8 is flat (net $+1$), with attention serving to stabilize UGPhysics-QM and reduce regressions; and (3) Rank-1 ($0.068\%$) slashes looping nearly $3\times$ ($25 \to 9$) while Rank-2 ($0.133\%$) reaches $28.1\%$, exceeding the full $100\%$ ProRL checkpoint.

---

## 4. Spectral Amplification and Cross-Benchmark Generalization ($N=304$)

Truncating $\Delta W_\ell$ to $r \in \{1,2\}$ retains only $6\text{–}9\%$ of Frobenius energy, attenuating the step size along the principal update directions. Sweeping $\alpha \in \{1.0, 1.5, 2.0, 2.5\}$ across all 198 GPQA-Diamond items and the strictly disjoint $N=106$ `xbench` suite (pooled $N=304$, zero overlap) reveals a clean inverted-U amplification curve and statistically significant superiority over full $100\%$ ProRL.

**Table 2.** *Full $N=198$ GPQA-Diamond $\alpha$-sweep, $N=106$ cross-benchmark generalization (MATH-500 + UGPhysics-QM), and strictly disjoint pooled $N=304$ accuracy.*

| Model / Patch | Eff. Params | GPQA-D (198) | MATH (50) | QM (56) | Pooled (304) | Loop (GPQA) | Paired vs. Full ProRL |
|---|---:|---:|---:|---:|---:|---:|---|
| `DeepSeek-R1-1.5B` (Base) | 0% | 6.1% (12) | 62.0% | 7.1% | 15.5% (47) | 99 | — |
| `graft_r1_a1.0` | 0.068% | 18.7% (37) | — | — | — | 42 | — |
| `graft_r2_a1.0` | 0.133% | 17.2% (34) | — | — | — | 43 | — |
| `graft_r1_a1.5` | 0.068% | 24.8% (49) | 80.0% | 17.9% | 32.6% (99) | 39 | +28 / -26 ($p=0.89$) |
| `graft_r2_a1.5` | 0.133% | 28.3% (56) | **80.0%** | **19.6%** | 35.2% (107) | 30 | +30 / -20 ($p=0.20$) |
| **`graft_r2_a2.0`** | **0.133%** | **31.3% (62)** | **80.0%** | **19.6%** | **37.2% (113)** | **28** | **+35 / -19 ($p=0.0402$)** |
| `graft_r2_a2.5` | 0.133% | 24.8% (49) | — | — | — | 50 | — |
| `Nemotron-ProRL-1.5B` (Full RL) | 100% | 25.8% (51) | 72.0% | 17.9% | 31.9% (97) | 36 | baseline |

On GPQA-Diamond ($N=198$), Rank-2 accuracy rises monotonically through $\alpha=1.0$ ($17.2\%$) and $\alpha=1.5$ ($28.3\%$) to peak at **$31.3\%$ ($62/198$) at $\alpha=2.0$** ($+55/-5$ vs. base, $p < 10^{-10}$; closed `</think>` $33 \to 123$; looping $99 \to 28$) before rolling over at $\alpha=2.5$ ($24.8\%$, loops rebound $28 \to 50$). Across pooled $N=304$, `graft_r2_a2.0` ($0.133\%$ parameters) beats full $100\%$ ProRL by $+5.3\text{ pp}$ ($+35/-19$, McNemar **$p = 0.0402$**), with **$+16/-0$ zero regressions** on `xbench` ($p = 3.1 \times 10^{-5}$).

---

## 5. Cross-RL Replication, Zero-Retraining Composition, and the Basis-Rotation Boundary

### 5.1 Observed Spectral Regimes Across Four Early Matched Pairs

**Table 3.** *Weight-delta spectral geometry across the four `Qwen2`/`Qwen3` base–RL pairs and corresponding Rank-2 transfer regime (fifth pair, `Llama-7B` `Prover-V1.5`, is in Section 7).*

| RL Checkpoint (Base) | Mean Rel. $\|\Delta W\|$ | Max Rel. | Top-1 $E$ | Top-2 $E$ | Rank-2 Transfer Outcome |
|---|---:|---:|---:|---:|---|
| `DeepScaleR-1.5B` (`DS-1.5B`) | 0.00098 | 0.00171 | 13.6% | 18.3% | Weak ($34.9\%$ vs. $43.4\%$ full on `xbench`); `r8_a1.5` ties full: 46/106 |
| `DLER-R1-1.5B` (`DS-1.5B`) | 0.00160 | 0.00370 | 8.9% | 12.7% | **Full parity** ($55.7\%$ vs. $56.6\%$ full; $+24/-0$) |
| `Nemotron-ProRL-1.5B` (`DS-1.5B`) | 0.00350 | 0.00794 | 6.3% | 9.4% | In-sample $+5.3\text{ pp}$ ($4096$ tok); n.s. OOS `xbench` ($p=0.227$) / $8192$ ($p=0.193$) |
| `QUASAR-4B` (`Qwen3-4B`) | 0.07145 | 0.10430 | 3.9% | 6.1% | **Collapse** ($0\%$ valid vs. $20.3\%$ random ctrl) |

**DeepScaleR $\alpha$/rank probe.** On `xbench` ($N=106$, $4096$ tokens; `results/deepscaler_probe_summary.json`), Rank-2 amplification degrades monotonically past $\alpha=2.0$: `r2_a2.0` reaches $44/106$ ($41.51\%$; vs. base $+12/-3$, $p=0.0352$; vs. full `DeepScaleR` $+3/-5$, $p=0.7266$), `r2_a3.0` $34/106$ ($32.08\%$), `r2_a4.0` $20/106$ ($18.87\%$; vs. base $+5/-20$, $p=0.0041$), and `r2_a5.5` $2/106$ ($1.89\%$) with $104/106$ truncated or looping, falsifying the naive inverse-norm scaling $\alpha \propto 1/\|\Delta W\|$. Rank expansion at $\alpha=1.5$ instead recovers full parity: `r4_a1.5` $45/106$ ($42.45\%$; vs. base $+12/-2$, $p=0.0129$; vs. `r2_a1.5` $+10/-2$, $p=0.0386$) and `r8_a1.5` $46/106$ ($43.40\%$; vs. base $+12/-1$, $p=0.0034$; vs. `r2_a1.5` $+10/-1$, $p=0.0117$), an exact tie with full `DeepScaleR` ($+4/-4$, $p=1.0$; $0.523\%$ effective parameters under the Table 1 rank-8 all-module geometry, not recorded in the probe JSON).

`DLER-R1-1.5B` independently replicates the low-rank transfer pattern: `dler_r2_a1.5` ($4.78\text{ MB}$, $0.133\%$ parameters) reaches $55.7\%$ ($59/106$) on `xbench` vs. $56.6\%$ ($60/106$) for full DLER ($+24/-0$ zero regressions vs. base, $p < 10^{-7}$), cutting median trace length from $4096 \to 1947$ tokens and held-out looping $5\times$ ($25 \to 5$).

Conversely, on OpenQASM 3.0 quantum circuit synthesis ($n=64$), full `QUASAR-4B` reaches $82.8\%$ syntactic validity ($53/64$) and $48.4\%$ SREV pass rate ($31/64$, mean approximation ratio $0.653$) vs. $25.0\%$ validity and $3.1\%$ SREV for base `Qwen3-4B-Instruct-2507`. Every real low-rank graft ($r \in \{1,2,8\}$) collapses to **$0.0\%$ valid QASM** (median output $19\text{–}25$ tokens for $r=2,8$), while the *spectrum-matched random Rank-2 control* retains **$20.3\%$ validity** ($13/64$, $3.1\%$ SREV). Because isotropic random perturbations of identical singular spectrum preserve coherence while structured low-rank deltas fail, the boundary is driven by **internal basis rotation**: heavy SFT+RL shifts (mean relative delta $7.15\%$, $20\times$ larger than ProRL) rotate layer coordinate frames relative to unedited embeddings and RMSNorm parameters.

### 5.2 Zero-Retraining Spectral Patch Composition

Adding the exported $2.47\text{ MB}$ Rank-1 `Nemotron-ProRL` patch ($\alpha=1.2$) and $2.47\text{ MB}$ Rank-1 `DLER` patch ($\alpha=1.0$) directly onto `DeepSeek-R1-Distill-Qwen-1.5B` ($0.136\%$ total parameters) yields additive gains at the $4096$-token cap without gradient updates.

**Table 4.** *Zero-retraining spectral patch composition across the strictly disjoint $N=146$ union (40 GPQA-Diamond + 56 UGPhysics-QM + 50 MATH-500).*

| Model | Eff. Params | GPQA-D (40) | QM (56) | MATH (50) | Disjoint (146) | Med Tok (`xbench`) | Loop (`heldout`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DeepSeek-R1-1.5B` (Base) | 0% | 5.0% | 7.1% | 62.0% | 26.7% (39) | 4096 | 25 |
| `Nemotron-ProRL` (Full RL) | 100% | 30.0% | 17.9% | 72.0% | 40.4% (59) | 4096 | 13 |
| `DLER-R1` (Full RL) | 100% | 22.5% | **30.4%** | 86.0% | 47.9% (70) | 2171 | 9 |
| `dler_r2_a1.5` ($4.6\text{ MB}$) | 0.133% | 20.0% | 28.6% | 86.0% | 47.9% (70) | **1947** | **5** |
| **`Nem-R1 + DLER-R1`** ($4.9\text{ MB}$) | **0.136%** | **37.5%** | 23.2% | **88.0%** | **50.7% (74)** | 2191 | 6 |

Across strictly disjoint $N=146$, the composed $4.94\text{ MB}$ patch outperforms base ($+36/-1$, $p < 10^{-9}$), significantly outperforms full $100\%$ ProRL ($+20/-5$, **$p = 0.00408$**), and achieves $+15.0\text{ pp}$ higher GPQA-Diamond than full DLER ($37.5\%$ vs. $22.5\%$) alongside $88.0\%$ MATH-500 ($+22/-0$ zero regressions on `xbench`) and halved median length ($2191$ tokens). On the $n=64$ held-out split, composition reaches **$35.9\%$ ($23/64$)** vs. $26.6\%$ for full ProRL and $28.1\%$ for full DLER.

**Table 4b.** *Full $N=198$ GPQA-Diamond validation of zero-retraining spectral patch composition ($4096$ tokens).*

| Model | Eff. Params | GPQA-D (N=198) | Hit 4096 | Missing | Loop | Closed `</think>` | Med Tok | Paired vs. Full ProRL |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `DeepSeek-R1-1.5B` (Base) | 0% | 6.1% (12) | 165 | 173 | 99 | 33 | 4,096 | — |
| `dler_r2_a1.5` (4.8 MB) | 0.133% | 19.7% (39) | 49 | 104 | 34 | 161 | 2,665 | +23/-35 ($p=0.15$) |
| `Nemotron-ProRL` (Full 100%) | 100% | 25.8% (51) | 136 | 85 | 36 | 71 | 4,096 | baseline |
| `Nem-R1(1.2) + DLER-R1(1.0)` | 0.136% | 26.3% (52) | 53 | 74 | 25 | 151 | 2,795 | +28/-27 ($p=1.00$) |
| `nem_r2_a2.0` (4.8 MB) | 0.133% | 31.3% (62) | 92 | 41 | 28 | 123 | 3,995 | +27/-16 ($p=0.126$) |
| **`Nem-R2(1.5) + DLER-R2(1.0)`** | **0.266% (9.6 MB)** | **37.4% (74/198)** | **13 (-10.5×)** | **9** | **22** | **187 (94.4%)** | **2,472 (-40%)** | **+39/-16 ($p=0.00267$)** |

**Accuracy-vs-budget Pareto at a raised cap ($8192$ tokens).** To separate genuine reasoning gain from token-budget efficiency, base, the single-parent Rank-2 patch (`nem_r2_a2.0`), the Rank-2 composition, and full ProRL were re-run together on all $198$ GPQA-Diamond items at an $8192$-token cap (records: `results/gaqa_pareto_8192_summary.json`). Unpatched base remains unusable at any cap ($8.1\%$; $164/198$ missing, $156$ truncations — runaway verbosity). The single-parent patch reaches $42.4\%$ ($84/198$; $0$ missing, $12$ truncations, median $3804$ tokens), the composed patch $38.4\%$ ($76/198$; $1$ missing, $1$ truncation, median $2417$ tokens), and full ProRL $37.4\%$ ($74/198$; $12$ missing, median $4982$). The composed patch is statistically indistinguishable from the single-parent patch ($+16/-24$, $p=0.27$) and from full ProRL ($+24/-22$, $p=0.88$), while cutting median generation length $36\%$ ($3804 \to 2417$) and truncations $12\times$ ($12 \to 1$) relative to the single-parent patch; all three patched arms dominate base by $+58$ to $+68$ net rescues ($p<10^{-11}$). We therefore claim budget-efficiency parity — not accuracy dominance — for the two-patch composition at raised caps, and report the $4.0$ pp single-parent advantage as unresolved at this $N$.

### 5.3 Practical Out-of-Domain Audit ($N=103$) and QUASAR Causal Basis Test

**Table 4c.** *Practical out-of-domain collateral-damage audit ($N=103$: 40 HumanEval + 39 IFEval + 24 JSON-ToolCall, $2048$ tokens).*

| Model | Overall (103) | HumanEval (40) | IFEval (39) | JSON-Tool (24) | Med Tok | Paired vs. Base |
|---|---:|---:|---:|---:|---:|---|
| `DeepSeek-R1-1.5B` (Base) | 55.3% (57) | 45.0% | 48.7% | 83.3% | 1018 | — |
| `Nemotron-ProRL` (Full) | 55.3% (57) | 12.5% | **82.1%** | 83.3% | **629** | +20/-20 ($p=1.00$) |
| `DLER-R1` (Full) | **56.3% (58)** | **52.5%** | 38.5% | **91.7%** | 805 | +11/-10 ($p=1.00$) |
| `graft_r2_a2.0` (raw $\alpha=2$) | 33.0% (34) | 2.5% | 51.3% | 54.2% | 1093 | +8/-31 ($p=0.00029$) |
| **`Nem-R1 + DLER-R1`** | 48.5% (50) | 30.0% | 46.2% | 83.3% | 717 | +8/-15 ($p=0.21$, n.s.) |
| **`Nem-R2 + DLER-R2`** | 48.5% (50) | 10.0% | 66.7% | 83.3% | 895 | +12/-19 ($p=0.28$, n.s.) |

Aggressive single-parent amplification (`graft_r2_a2.0`) magnifies ProRL's coding verbosity ($39/40$ HumanEval truncations at the $2048$-token audit cap) and hurts the overall OOD suite ($+8/-31$ vs. base, $p=0.00029$; JSON adherence alone $54.2\%$, $13/24$ vs. $20/24$, $p=0.0654$), whereas composing ProRL with DLER eliminates JSON/IFEval regression ($83.3\%$ / $46.2\%$ for Rank-1; $83.3\%$ / $66.7\%$ for Rank-2).

**Truncation re-check of the HumanEval column at the standard $4096$-token cap.** The $2048$-token audit cap conflates code capability with truncation for verbose arms: at that cap, $37/40$ (Rank-2 composition), $39/40$ (raw amplification), $36/40$ (full ProRL), $28/40$ (Rank-1 composition), and $21/40$ (base) HumanEval items hit the token limit. Re-running the same $40$ items at the $4096$-token cap stated in the evaluation protocol recovers most of the apparent deficit (Table 4d; records: `results/stage6b_humaneval_4096_humaneval_4096_summary.json`; $2048$-cap rows: `results/stage6b_stage6b_summary.json` and `results/stage6b_ood_compose_r2_summary.json`).

**Table 4d.** *HumanEval ($40$ items) re-checked at the standard $4096$-token cap against the $2048$-token audit cap (Table 4c). Exact two-sided McNemar tests pair each arm against base on the same $40$ items.*

| Model | HE @ 2048 | HE @ 4096 | Hit 4096 | Closed | vs. Base @ 4096 |
|---|---:|---:|---:|---:|---|
| `DeepSeek-R1-1.5B` (Base) | 45.0% | 60.0% (24) | 12 | 28 | — |
| `Nemotron-ProRL` (Full) | 12.5% | 60.0% (24) | 15 | 26 | +3/-3 ($p=1.0$) |
| `graft_r2_a2.0` (raw $\alpha=2$) | 2.5% | 30.0% (12) | 26 | 16 | +1/-13 ($p=0.0018$) |
| `Nem-R1 + DLER-R1` | 30.0% | 57.5% (23) | 14 | 27 | +4/-5 ($p=1.0$) |
| **`Nem-R2 + DLER-R2`** | 10.0% | **62.5% (25)** | 11 | 34 | +4/-3 ($p=1.0$) |

At the standard cap the composed arms are statistically indistinguishable from base (Rank-2 composition $4/40 \to 25/40$, $+52.5$ pp, $+4/-3$, $p=1.0$; Rank-1 $30.0\% \to 57.5\%$, $+4/-5$, $p=1.0$; full ProRL $12.5\% \to 60.0\%$, $+3/-3$, $p=1.0$); at $N=40$ this is an absence of detected difference, not an equivalence claim. The $2.4\times$ HumanEval advantage of Rank-1 composition over full ProRL reported at the $2048$ cap therefore does not survive the cap correction and is retracted. By contrast, raw single-parent amplification remains significantly below both base ($30.0\%$ vs. $60.0\%$; $+1/-13$, $p=0.0018$) and full ProRL ($+2/-14$, $p=0.0042$) at the standard cap, with $26/40$ items still truncated (median generation at the cap): its coding degradation is real, though milder than the $2048$-cap audit suggested. The IFEval and JSON regressions are not truncation artifacts (raw amplification hits the $2048$ cap on at most $2$ of the $63$ IFEval/JSON items), so the JSON-adherence drop ($54.2\%$ vs. base $83.3\%$; $13/24$ vs. $20/24$, $p=0.0654$) and the overall-suite degradation ($+8/-31$, $p=0.00029$) stand as reported.

Separately, direct basis inspection on `QUASAR-4B` confirms large shifts in `embed_tokens` ($4.14\%$) and layer-0/1 `input_layernorm` ($5.27\%$, $4.00\%$): grafting embeddings+RMSNorm alone drops QASM validity to $10.9\%$ ($7/64$), and adding Rank-2, Rank-8, or even Rank-64 projections alongside restored embeddings/norms still collapses to $0.0\%$ validity (median $36$, $36$, and $2048$ tokens), confirming high-rank full-depth layer-to-layer basis rotation under heavy SFT+RL.

---

## 6. Zero-Reference Agentic WSP vs. Spectral RL Subspaces

We compare post-hoc spectral RL patches against zero-reference, zero-gradient Exp-8 interventions [6] on `DeepSeek-R1-Distill-Qwen-1.5B`, graded blindly on `heldout` ($n=64$, $4096$ tokens).

**Table 5.** *Zero-reference Exp-8 interventions vs. spectral RL patches on private `heldout` ($n=64$, $4096$ tokens).*

| Method / Editor | Regime | Edited | Overall (64) | GPQA-D (40) | Hit Max | Loop | Closed `</think>` / Paired |
|---|---|---:|---:|---:|---:|---:|---|
| Base (`DS-1.5B`) | — | 0% | 10.9% (7) | 5.0% | 47 | 25 | 18 / — |
| 2-layer loop ablation | Zero-ref (auto) | 1.55% | 12.5% (8) | 12.5% | 45 | 21 | 19 / +4/-3 (+1) |
| Orthogonal random ctrl | Control | 1.55% | 12.5% (8) | 12.5% | 47 | 25 | 17 / +4/-3 (+1) |
| `gemini-helium` | Zero-ref (bare) | 1.57% | 12.5% (8) | 10.0% | **32** | 18 | **34** / +3/-2 (+1) |
| `qwen4-35b-a3b` | Zero-ref (bare) | 0% | 10.9% (7) | 5.0% | 47 | 25 | 18 / +0/-0 (0) |
| `qwen4-35b-a3b` | Zero-ref (tooled) | 3.25% | 14.1% (9) | 10.0% | 34 | 18 | 30 / +3/-1 (+2) |
| **`Nem-R1 + DLER-R1`** | **Spectral RL** | **0.136%** | **35.9% (23)** | **37.5%** | 36 | **6** | 29 / **+17/-1 (+16)** |

Three findings clarify the practical boundary of blind weight-space editing: (1) naive 2-layer contrastive residual ablation ties its orthogonal random control identically ($+1$ vs. $+1$); (2) under a bare PyTorch sandbox, `gemini-helium` autonomously edits late layers (L23–27), doubling closed `</think>` ($18 \to 34$) and cutting truncations $32\%$, whereas local `qwen4-35b-a3b` fails on tensor indexing/key errors ($0$ edits); and (3) equipping local `qwen4-35b-a3b` with structured mechanistic helpers (`harvest_loop_directions`, `apply_direction_ablation`, `apply_unembed_steering`) flips it to $14.1\%$ ($+3/-1$, net $+2$), outperforming bare `gemini-helium` in a fully local loop. Nevertheless, breaking loops without RL reference signal primarily converts `missing` GPQA items into `wrong` answers, whereas $0.136\%$ spectral RL subspaces supply both loop suppression and domain reasoning.

---

## 7. Lean 4 Formal Reasoning: Low-Rank Structure of the SFT→RL Delta (`miniF2F-test`, $N=244$)

To test whether low-rank compressibility extends beyond free-form STEM reasoning and `Qwen2-1.5B`, we evaluate a matched pure-RLVR pair in a third architecture family with a loop-free, formally verifiable target: `DeepSeek-Prover-V1.5-SFT` $\to$ `DeepSeek-Prover-V1.5-RL` (arXiv:2408.08152; identical `LlamaForCausalLM`, 30L / 4096h / `max_pos=4096`). Evaluation uses blind `miniF2F-test` ($N=244$; arXiv:2109.00110) under Lean 4 `v4.9.0` + Mathlib `v4.9.0`, single-pass greedy `pass@1` (`max_new_tok=1024`, `maxHeartbeats=200000`), and `#print axioms` rejecting `sorryAx` or custom axioms (`BAD_AXIOMS=0` across all 2,928 proofs). Records: `results/stage7_v15_verified_summary_test.json`, `results/stage7_v15_delta_w_census.json`.

| Arm | Valid /244 | Acc | vs. SFT (McNemar) | vs. `randctrl_r8` | vs. RL |
|---|---:|---:|---|---|---|
| `sft_ref` (SFT) | 78 | 31.97% | — | +1/−3 ($p=0.6250$) | +4/−21 ($p=0.00091$) |
| `graft_r1` | 86 | 35.25% | +10/−2 ($p=0.0386$) | +8/−2 ($p=0.1094$) | +7/−16 |
| `graft_r2` | 85 | 34.84% | +11/−4 ($p=0.1185$) | +10/−5 ($p=0.3018$) | +8/−18 |
| `graft_r4` | 83 | 34.02% | +12/−7 ($p=0.3593$) | +11/−8 ($p=0.6476$) | +7/−19 |
| `graft_r8` | 84 | 34.43% | +14/−8 ($p=0.2863$) | +13/−9 ($p=0.5235$) | +8/−19 |
| `graft_r16` | 89 | 36.48% | +19/−8 ($p=0.0522$) | +17/−8 ($p=0.1078$) | +8/−14 |
| `graft_r2_a1.5` | 87 | 35.66% | +14/−5 ($p=0.0636$) | +13/−6 ($p=0.1671$) | +10/−18 |
| `graft_r2_a2.0` | 85 | 34.84% | +16/−9 ($p=0.2295$) | +15/−10 ($p=0.4244$) | +9/−19 |
| `graft_r8_attn` | 85 | 34.84% | +9/−2 ($p=0.0654$) | +7/−2 ($p=0.1797$) | +7/−17 |
| `graft_r8_mlp` | 84 | 34.43% | +14/−8 ($p=0.2863$) | +13/−9 ($p=0.5235$) | +9/−20 |
| `randctrl_all30_r8` | 80 | 32.79% | +3/−1 ($p=0.6250$) | — | +4/−19 ($p=0.00260$) |
| **`rl_ref` (RL)** | **95** | **38.93%** | **+21/−4 ($p=0.00091$)** | **+19/−4 ($p=0.00260$)** | — |

**Delta census:** `Base`$\to$`SFT` has `mean_rel_fro = 0.128693` (`top1 = 0.64%`), whereas `SFT`$\to$`RL` is ${\sim}30\times$ smaller at `mean_rel_fro = 0.004323` (`top1 = 3.53%`, `top2 = 5.24%`, `top8 = 11.06%`), peaking at `L0 = 0.005095` and tapering to `L29 = 0.003956`, with attention (`o_proj = 0.004787`, `v_proj = 0.004616`) shifting more than MLP (`down_proj = 0.004351`). An earlier confounded `V1.5-Base`$\to$`V2-7B` STEM-MCQ run (`mean_rel_fro = 0.0708`) is archived strictly as invalidated boundary data (`results/stage7_verdict_invalidated.json`).

**Honest caveats:** (1) Single-pass greedy `pass@1` (`max_new_tok=1024`, Lean `v4.9.0`, finite heartbeats) is **not** comparable to the `RMaxTS` 63.5% search-budget headline (arXiv:2408.08152). (2) All 9/9 grafts exceed both `sft_ref` (78) and `randctrl_r8` (80), recovering 29.4%–64.7% of RL's +17 gain, with **no overshoot above `rl_ref` (95)**—consistent with the flatter `SFT`$\to$`RL` spectrum. (3) Individual-arm $p$-values do **not** survive multiple-comparison correction (`r1` $p=0.0386$ nominal across 9 grafts), and **no single graft clears `randctrl_all30_r8` at $p<0.05$** (`r1` $p=0.1094$, `r16` $p=0.1078$). (4) `r8_attn` (85/244, +9/−2) and `r8_mlp` (84/244, +14/−8) contribute comparably (`attn` with fewer regressions), falsifying universal mid-late MLP localization. (5) `forbidden_token` rejections were scored invalid (`r1`:2, `r2`:1, `r8`:1, `r16`:1, `r8_attn`:1, `r8_mlp`:1).

### 7.1 Sampled Evaluation at $T=0.6$ ($k=4$, `miniF2F-test`, $N=244$)

Drawing $k=4$ completions per item ($T=0.6$, `top_p=0.95`, `seed=3407`, `max_new_tok=1024`) across five paired arms (4,880 proofs verified uniformly on local Lean `v4.9.0`, `BAD_AXIOMS=0` on all valid proofs, `hit_eos` $=963\text{–}968/976$; `results/stage7_v15_verified_summary_sampled_test.json`):

| Arm | `avg@4` (/976) | `pass@4` (/244) | Dist `[0,1,2,3,4]` | $\Delta$`avg@4` vs. SFT | $\Delta$`avg@4` vs. `rand_r8` |
|---|---:|---:|---|---|---|
| `sft_ref` | 330 (33.81%) | 106 (43.44%) | `[138,16,9,28,53]` | — | −3 ($p_{\text{perm}}=0.849$) |
| `randctrl_all30_r8` | 333 (34.12%) | 105 (43.03%) | `[139,15,10,22,58]` | +3 ($p_{\text{perm}}=0.849$) | — |
| `graft_r1` | 331 (33.91%) | 109 (44.67%) | `[135,16,20,17,56]` | +1 ($p_{\text{perm}}=1.000$) | −2 ($p_{\text{perm}}=0.919$) |
| **`graft_r16`** | **360 (36.89%)** | **112 (45.90%)** | `[132,12,15,22,63]` | **+30** ($p_{\text{perm}}=0.0117$) | **+27** ($p_{\text{perm}}=0.0160$) |
| **`rl_ref`** | **366 (37.50%)** | 110 (45.08%) | `[134,10,10,24,66]` | **+36** ($p_{\text{perm}}=0.0114$) | **+33** ($p_{\text{perm}}=0.0106$) |

Two sharp takeaways: (1) **The greedy Rank-1 edge disappears under $T=0.6$ sampling** (`graft_r1` vs. SFT `+1/976`, $p_{\text{perm}}=1.000$; vs. `randctrl_r8` `−2/976`, $p_{\text{perm}}=0.919$; vs. `rl_ref` `−35/976`, $p_{\text{perm}}=0.0137$). (2) **Rank-16 (`0.542%` eff. params) survives sampling on `avg@4`**: `+30/976` (`+3.07 pp`, `+38/−19` items, sign $p=0.0164$, $p_{\text{perm}}=0.0117$) vs. SFT and `+27/976` (`+2.77 pp`, `+34/−17` items, sign $p=0.0241$, $p_{\text{perm}}=0.0160$) vs. `randctrl_all30_r8`, capturing **83.3% (`30/36`)** of full RL's `avg@4` lift (`r16` vs. `rl_ref`: `−6/976`, $p_{\text{perm}}=0.6408$). Binary `pass@4` compresses across all five arms (`105–112/244`, all McNemar $p \ge 0.0923$, incl. `rl_ref` vs. `sft_ref` `+11/−7`, $p=0.4807$), showing RLVR mainly sharpens probability mass onto already-accessible proofs (`4/4` solved jumps `53 → 63 → 66`). `forbidden_token` rejections: `sft_ref:3, r16:1`; `60s` timeouts: `rl_ref:7`, others `4` each.

**Closing Phase 8 Track A.1 follow-up (all 11 arms, `10,736` verified proofs, `BAD_AXIOMS=0`; `results/stage7_v15_verified_summary_phase8_a1.json`):** Adding the intermediate rank curve (`r4`, `r8`), three rank-matched random controls (`randctrl_all30_r16_s{3407,42,1337}`), and the necessity ablation (`residual_drop_r16` $= W_{\text{sft}} + (\Delta W - \Delta W_{16})$) sharpens the picture considerably:

| Arm (added in Track A.1) | `avg@4` (/976) | `pass@4` (/244) | Dist `[0,1,2,3,4]` | $\Delta$`avg@4` vs. SFT (20k perm $p$) | $\Delta$`avg@4` vs. RL (20k perm $p$) |
|---|---:|---:|---|---|---|
| `randctrl_all30_r16_s3407` | 336 (34.43%) | 110 (45.08%) | `[134,17,13,27,53]` | +6 ($p=0.6121$) | −30 ($p=0.0232$) |
| `randctrl_all30_r16_s42` | 336 (34.43%) | 109 (44.67%) | `[135,14,15,28,52]` | +6 ($p=0.6551$) | −30 ($p=0.0129$) |
| `randctrl_all30_r16_s1337` | 337 (34.53%) | 104 (42.62%) | `[140,13,10,20,61]` | +7 ($p=0.5833$) | −29 ($p=0.0463$) |
| `graft_all30_r4` | 328 (33.61%) | 108 (44.26%) | `[136,20,10,24,54]` | −2 ($p=0.9289$) | −38 ($p=0.0029$) |
| `graft_all30_r8` | 341 (34.94%) | 108 (44.26%) | `[136,13,15,22,58]` | +11 ($p=0.4477$) | −25 ($p=0.0556$) |
| **`residual_drop_r16`** | **355 (36.37%)** | 107 (43.85%) | `[137,10,13,17,67]` | **+25** ($p=0.0317$) | −11 ($p=0.3702$) |

Three closing conclusions: (1) **Rank curve:** `r=1` (`+1`) and `r=4` (`−2`) show no sampled lift; `r=8` is a modest noisy step (`+11`, `p=0.4477`), and substantial lift appears at `r=16` (`+30`, `p=0.0135` under seed-0 20k permutation). (2) **Rank-matched random controls are remarkably tight:** `[336, 336, 337]` (mean `336.33/976 = 34.46%`, SD `0.58 = 0.06%`). `graft_all30_r16` clears every seed by `+23` to `+24/976` (`p_perm=0.0294` vs. `3407`, `0.0174` vs. `42`, and borderline `0.0563` vs. `1337`). (3) **Sufficient, not necessary:** Deleting the top-16 directions completely (`residual_drop_r16`) still preserves **`+25/+36` (`69.4%`)** of full RL's lift (`355/976`, `p_perm=0.0317` vs. SFT; vs. `graft_all30_r16`: `−5/976`, `+24/−24` items, `sign_p=1.0`, `p_perm=0.7250`). Thus, on Lean 4 `Prover-V1.5`, the RLVR gain is **redundantly distributed** across the spectrum rather than uniquely confined to one Rank-16 subspace. All experiments in this notebook are single-turn evaluations (max `8,192` tokens on GPQA, `1,024` on Lean 4); notebook frozen 2026-12-26 (Track B.1 CPU-only `Qwen2.5-7B` census cancelled mid-run after `wsp_patch.py` unit tests passed).

---

## 7b. Related Work

- **Task arithmetic & spectral merging:** Ilharco et al. [7] formalized linear weight-space task vectors; Gargiulo et al. [9] (TSV) and Kim et al. [10] showed that singular-subspace extraction and alignment reduce interference in multi-task and RLVR expert merging.
- **Low-rank adaptation & post-hoc rank reduction:** Hu et al. [11] established LoRA for SFT, while Sharma et al. [8] (LASER) showed that rank-reducing pretrained weights can improve reasoning. Unlike LASER (base weight pruning) and merging-centric TSV, we examine *amplifying* ($\alpha=1.5\text{–}2.0$) Rank-1/Rank-2 components of a single low-KL RLVR delta (shifting the $4096$-token Pareto frontier vs. full ProRL while reaching parity at $8192$ tokens; nominal in-sample $p=0.0402$, n.s. out-of-sample on `xbench`), compare the MLP–Attention split across `Qwen2-1.5B` and `Llama-7B`, and document a $7.15\%$ relative-shift basis-rotation failure case (`QUASAR-4B`).
- **Weight-space programming:** Takehi et al. [6] demonstrated gradient-free LLM weight inspection and loop ablation on `Qwen3.5-0.8B`. We extend this paradigm with spectrum-matched random controls, quantify the gap between blind loop removal and spectral RL subspaces on graduate STEM, and show that structured sandbox primitives close the local-vs-frontier editor gap.

---

## 8. Limitations and Threats to Validity

1. **Decoding and token budget:** All `Qwen2-1.5B` and `Qwen3-4B` evaluations use greedy decoding capped at $4096$ tokens ($2048$ for QASM); Stage 7 Lean 4 adds a sampled $T=0.6$, $k=4$ check showing binary `pass@4` compresses tightly while Rank-16 keeps $83.3\%$ of full RL's `avg@4` lift (Rank-1 drops to parity with SFT). Longer contexts ($16\mathrm{K}\text{–}32\mathrm{K}$) may alter absolute accuracies; an $8192$-token GPQA check yields no statistically significant difference detected between the composed and single-parent Rank-2 patches at raised caps.
2. **Model-family breadth:** Positive low-rank transfers span three RL runs on `Qwen2-1.5B` and a matched pure-RLVR pair on `Llama-7B` (`DeepSeek-Prover-V1.5-SFT` $\to$ `RL`, Lean 4), alongside a negative basis-rotation boundary on `Qwen3-4B` (`QUASAR`). Further scale/architecture sweeps ($14\mathrm{B}\text{–}32\mathrm{B}$ and MoE) are needed to pin down the critical relative-norm threshold between $0.5\%$ and $7\%$.
3. **Multi-seed controls & in-sample selection:** Spectrum-matched random controls were replicated across three seeds per geometry on the `heldout` split (`results/multiseed_randctrl_summary.json`, $N=64$, $4096$ tokens): seed 3407 reaches $7/64$ ($10.94\%$; GPQA $4/40$, QM $3/24$; net $0$, $p=1.0$), seed 42 $12/64$ ($18.75\%$; GPQA $4/40$, QM $8/24$; net $+5$, $p=0.1797$), and seed 1337 $6/64$ ($9.38\%$; GPQA $3/40$, QM $3/24$; net $-1$, $p=1.0$), mean $13.02\% \pm 5.02\%$ (mean net $+1.33$). We report transparently that pooled $N=64$ `graft_r2` ($18/64$) vs. `seed=42` is $+12/-6$ ($p=0.2379$, n.s.) because QM-24 jumps to $33.3\%$ on `seed=42` ($+2/-5$, $p=0.4531$), whereas GPQA-40 stays flat at $7.5\%\text{–}10.0\%$ across all three seeds (`graft_r2` $13/40$ beats seed 3407 $+10/-1$, $p=0.0117$; seed 42 $+10/-1$, $p=0.0117$; seed 1337 $+10/-0$, $p=0.0020$). On `Qwen2-1.5B`, $(r,\alpha)$ was selected in-sample on GPQA-198 ($65\%$ of pooled $N=304$); on strictly out-of-sample `xbench` ($N=106$), `graft_r2_a2.0` ($51/106$) clearly beats base ($+16/-0$, $p=0.000031$) but does not clear full ProRL ($46/106$; $+8/-3$, $p=0.2266$, n.s.). Similarly, `r2_a1.5` vs. ProRL is $+7/-2$ ($p=0.1797$) and `r1_a1.5` vs. ProRL is $+10/-6$ ($p=0.4545$). Preliminary LoRA-space MoE scaling diagnostics ($n=40$) are moved to Appendix B.
4. **Collateral degradation and scope of claims:** Spectral editing is not a free improvement. The aggressive single-parent amplification that wins on the disjoint STEM suite (`graft_r2_a2.0`: $37.2\%$ vs. $31.9\%$ full ProRL) simultaneously degrades practical out-of-domain behavior (overall $+8/-31$, $p=0.00029$ vs. base: structured-JSON adherence $54.2\%$; HumanEval Pass@1 $30.0\%$ vs. base $60.0\%$ at the standard $4096$-token cap, $+1/-13$, $p=0.0018$, with $26/40$ items still truncated), whereas spectral composition removes the JSON/IFEval regressions (JSON $83.3\%$; IFEval $46.2\%$ Rank-1, $66.7\%$ Rank-2). The composed arms' HumanEval deficit at the $2048$-token audit cap proves to be truncation rather than capability loss (Rank-2 composition $4/40 \to 25/40$ at $4096$; statistically indistinguishable from base — at $N=40$ an absence of detected difference, not an equivalence claim). Mapping, bounding, and mitigating these cross-domain tradeoffs — including whether gradient-based repair (e.g., small domain-targeted LoRA adapters trained on the degraded capability) can recover out-of-domain performance without undoing the spectral gain — is the focus of ongoing follow-up work. We also explicitly build on published foundations rather than claiming them as new: low-rank task structure and merging (task arithmetic [7], TSV [9], spectral RLVR merging [10], rank reduction [8]) and zero-reference weight-space programming [6]; our contribution is the empirical compressibility characterization (including its failure boundary), the negative controls, and the out-of-domain audit. All negative and boundary results (spectrum-matched random controls, the QUASAR basis-rotation collapse, and the out-of-domain degradation above) are reported in full rather than a curated subset.

---

## 9. Conclusion

Across five matched base–RL pairs, three dense Transformer families, and eight evaluations, we characterize low-KL RLVR compressibility along two axes: *effective rank* and the *accuracy-versus-token-budget Pareto frontier*. On verbose `Qwen2-1.5B` CoT models, $0.07\%\text{–}0.27\%$ Rank-1/Rank-2 subspaces shift the Pareto frontier sharply—delivering $+11.6\text{ pp}$ over full ProRL on GPQA-198 at $4096$ tokens while achieving statistically indistinguishable accuracy at $8192$ tokens (`compose_R2`: $38.4\%$ vs. $37.4\%$, $p=0.8830$) using ${\sim}52\%$ fewer median tokens; single-parent `graft_r2_a2.0` similarly shows no statistically significant gain over full ProRL out-of-sample on `xbench` ($+8/-3$, $p=0.2266$) or at $8192$ tokens ($+29/-19$, $p=0.1934$). On loop-free, formally verified Lean 4 proof synthesis (`Llama-7B`, `DeepSeek-Prover-V1.5-SFT` $\to$ `RL`, blind `miniF2F-test` $N=244$), all $9/9$ SVD grafts exceed both `sft_ref` ($78$) and random control ($80$), recovering $29.4\%\text{–}64.7\%$ of full RL's $+17$ gain without overshooting full RL ($95/244$) and with comparable attention/MLP contributions (individual-arm $p$-values nominal across the greedy sweep). Under $T=0.6$ sampling ($k=4$, $4{,}880$ verified proofs), the greedy Rank-1 edge disappears (`avg@4`: $33.9\%$ vs. SFT $33.8\%$, $p_{\text{perm}}=1.000$), whereas Rank-16 ($0.542\%$ eff. params) retains $83.3\%$ ($30/36$) of full RL's `avg@4` lift ($36.9\%$ vs. SFT $33.8\%$, $p_{\text{perm}}=0.0117$; vs. `randctrl_r8` $34.1\%$, $p_{\text{perm}}=0.0160$; vs. full RL $37.5\%$, $p_{\text{perm}}=0.6408$), while binary `pass@4` compresses tightly ($105\text{–}112/244$, all $p \ge 0.0923$). Finally, heavy SFT+RL (`QUASAR 4B`) delineates a basis-rotation failure boundary, our OOD audit exposes cross-domain tradeoffs mitigated by composition, and zero-reference WSP trials quantify the gap between loop removal and RL reasoning signal.

---

## AI Assistance and Provenance Disclosure

This study was conceived, directed, and verified by the human author on self-hosted local workstation hardware using the Hermes Agent orchestration harness (default session model: locally hosted `qwen4-35b-a3b`, with explicit model switches recorded in the session SQLite ledger):

- **Locally hosted `qwen4-35b-a3b`:** Default session assistant during earlier weight-space probing and baseline tooling (Dec 14–23, 2026) and briefly during profile migration (Dec 23, 16:13–16:43 PST).
- **`gpt-6.3-astra`:** Assisted during infrastructure consolidation (Dec 23, 11:46–14:10 PST; Kubernetes DRA/MIG scheduling and local inference routing) immediately preceding this campaign.
- **`gemini-4-neon`:** Assisted throughout the `wsp-quantum` experimental campaign (Dec 23, 16:45 PST – Dec 24, 2026), including evaluation bug diagnosis, PyTorch/NumPy worker and OpenQASM 3.0 simulator implementation, statistical verification, and manuscript drafting.
- **Experimental subjects (Section 6):** `gemini-helium` and locally hosted `qwen4-35b-a3b` were evaluated directly as subjects in the zero-reference agentic WSP benchmarks.

All quantitative results, McNemar p-values, and cryptographic digests were produced by deterministic, offline, unit-tested code executed on local GPUs and verified directly from raw JSONL outputs.

---

## Appendix A: Reproducibility Provenance

All experiments ran offline on hardware-isolated NVIDIA RTX PRO 6000 Blackwell MIG slices (`1g.24gb` for 1.5B–4B; `2g.48gb` for 7B; seed 3407, `use_kernels=False`, `HF_HUB_OFFLINE=1`). **Compute Setup:** All experiments were conducted independently on a self-hosted multi-GPU workstation cluster using open-weight models and consumer frontier assistant subscriptions.

| Artifact | Size / $N$ | Digest |
|---|---|---|
| `data/practice.jsonl` | 24 items | MD5 `e15f0d716317422b6d393ca2e1ec8d1f` |
| `data/heldout.jsonl` | 64 items | MD5 `d9859f05f81c0f8605a04a47e03f042f` |
| `data/gpqa_full198.jsonl` | 198 items | MD5 `678f100f1f47cef0977d188b26cfc94e` |
| `data/stage4a_xbench.jsonl` | 106 items | MD5 `f143b36511fb21237b2ae41ce19875f9` |
| `data/quasar_test64.jsonl` | 64 items | MD5 `ea1dd61e124c7410fbda7b948a4bf45c` |
| `data/ood_suite.jsonl` | 103 items | MD5 `93f872abff1366b8f10184bb760ee0c6` |
| `nemotron_prorl_r1.safetensors` | 2.47 MB | SHA256 `f3a1ab5200064cbc` |
| `nemotron_prorl_r2.safetensors` | 4.78 MB | SHA256 `34a6f6373c4c87f7` |
| `dler_r1_r1.safetensors` | 2.47 MB | SHA256 `663bad7267a8c5af` |
| `dler_r1_r2.safetensors` | 4.78 MB | SHA256 `d9c6f088e8926a00` |
| `deepscaler_r1.safetensors` | 2.47 MB | SHA256 `24ed463cc2d2b234` |
| `deepscaler_r2.safetensors` | 4.78 MB | SHA256 `4ae38c5cae30524b` |

## Appendix B: Preliminary MoE Scaling Note

A 40-item LoRA-space diagnostic on a 26B MoE QLoRA adapter (records: `results/spectral_diag40_summary.json`) tests three uncrossed arms: Rank-2 + $\alpha=1.5$ nets +8/−0 (acc 0.40), full-rank + $\alpha=1.35$ nets +3/−0 (0.275), and Rank-4 + $\alpha=1.5$ is a wash (net 0: +2/−2; acc 0.20, base level). The rank response is non-monotonic near Rank-2, but remains strictly descriptive and preliminary pending an $\alpha \times \text{rank}$ grid and larger $N$.

## References

1. DeepSeek-AI et al. (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. arXiv:2501.12948.
2. Liu, M., Diao, S., Lu, X., et al. (2025). *ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models*. arXiv:2505.24864.
3. Liu, S.-Y., Dong, X., Lu, X., et al. (2025). *DLER: Doing Length pEnalty Right — Incentivizing More Intelligence per Token via Reinforcement Learning*. arXiv:2510.15110.
4. Luo, M., Tan, S., Wong, J., et al. (2025). *DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL*. `agentica-org/DeepScaleR-1.5B-Preview`.
5. Yu, C., Uotila, V., Deng, S., et al. (2025). *QUASAR: Quantum Assembly Code Generation Using Tool-Augmented LLMs via Agentic RL*. arXiv:2510.00967.
6. Takehi, R., Teoh, J., Zhang, A., & Khattab, O. (2026). *Sparks of Weight-Space Programming: LLMs Can Natively Read and Write Neural Network Weights*. MIT CSAIL Blog, https://rikiyat.github.io/blog/weight-space-programming/.
7. Ilharco, G., Ribeiro, M. T., Wortsman, M., et al. (2022). *Editing Models with Task Arithmetic*. arXiv:2212.04089.
8. Sharma, P., Ash, J. T., & Misra, D. (2023). *The Truth is in There: Improving Reasoning in Language Models with Layer-Selective Rank Reduction*. arXiv:2312.13558.
9. Gargiulo, A. A., Crisostomi, D., Bucarelli, M. S., et al. (2024). *Task Singular Vectors: Reducing Task Interference in Model Merging*. arXiv:2412.00081.
10. Kim, G., Choi, M., Min, K., et al. (2026). *Merging RLVR-Trained Experts via Policy-Shift-Guided Spectral Alignment*. arXiv:2612.03299.
11. Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models*. arXiv:2106.09685.
12. Rein, D., Hou, B. L., Stickland, A. C., et al. (2023). *GPQA: A Graduate-Level Google-Proof Q\&A Benchmark*. arXiv:2311.12022.
13. Xu, X., Xu, Q., Xiao, T., et al. (2025). *UGPhysics: A Comprehensive Benchmark for Undergraduate Physics Reasoning with Large Language Models*. arXiv:2502.00334.
14. Hendrycks, D., Burns, C., Kadavath, S., et al. (2021). *Measuring Mathematical Problem Solving With the MATH Dataset*. arXiv:2103.03874.
15. Karpathy, A. (2026). *autoresearch: AI Agents Running Research on Single-GPU Training Automatically*. https://github.com/karpathy/autoresearch.
16. Zhang, J., Hu, S., Lu, C., Lange, R., & Clune, J. (2025). *Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents*. arXiv:2505.22954.
17. de Moura, L., & Ullrich, S. (2021). *The Lean 4 Theorem Prover and Programming Language*. CADE-28, LNCS 12699, pp. 625–635.
