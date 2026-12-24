# wsp-quantum

**Low-Rank Spectral Dissection, Amplification, and Zero-Retraining Composition of Reinforcement Learning Updates in Reasoning Language Models**

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

> **Preprint:** Read the full manuscript in [`paper/preprint.md`](paper/preprint.md) or compile the arXiv LaTeX source in [`paper/main.tex`](paper/main.tex) + [`paper/references.bib`](paper/references.bib).

---

## Overview

This repository contains the complete, reproducible experimental artifacts, frozen benchmark splits, pure-NumPy OpenQASM 3.0 statevector simulator, evaluation harnesses, and verified JSON results for our weight-space study of reinforcement learning with verifiable rewards (RLVR) across four matched base–RL pairs (`Qwen2-1.5B` and `Qwen3-4B`) and seven deterministic evaluations (`GPQA-Diamond`, `UGPhysics Quantum Mechanics`, `MATH-500`, `OpenQASM 3.0`, `HumanEval`, `IFEval`, and structured `JSON-ToolCall`), conducted on an independent workstation homelab (NVIDIA RTX PRO 6000 Blackwell MIG slices).

### Key Verified Results

| Experiment | Model / Intervention | Eff. Params | Headline Result | Statistical Significance / Control |
|---|---|---:|---|---|
| **Full GPQA-Diamond ($N=198$)** | `Nem-R2(1.5) + DLER-R2(1.0)` *(zero-retraining composition, 9.6 MB)* | **0.266%** | **37.4% (74/198)** vs. 25.8% full ProRL & 6.1% base; **94.4%** closed `</think>`; **-40%** median tokens | **+39 / -16** vs. full ProRL (**McNemar $p=0.00267$**); **+65 / -3** vs. base ($p < 10^{-16}$) |
| **Pooled STEM ($N=304$ disjoint)** | `Nem-R2(α=2.0)` *(750× compression, 4.8 MB)* | **0.133%** | **37.2% (113/304)** vs. 31.9% full ProRL & 15.5% base (`MATH-500` 80.0%, `QM` 19.6%) | **+35 / -19** vs. full ProRL (**$p=0.0402$**); `+16 / -0` zero regressions on `xbench` |
| **Disjoint Composition ($N=146$)** | `Nem-R1(1.2) + DLER-R1(1.0)` *(4.9 MB)* | **0.136%** | **50.7% (74/146)** vs. 40.4% full ProRL & 47.9% full DLER (`MATH-500` 88.0%, `GPQA-D` 37.5%) | **+20 / -5** vs. full ProRL (**$p=0.00408$**); `+22 / -0` zero regressions on `xbench` |
| **Spectrum-Matched Random Control** | `randctrl_all28_r8` *(exact $\Sigma_{1:8}$, random QR bases)* | 0.523% | **10.9% (7/64)** — identical to base | **+4 / -4 (net 0, $p=1.00$)** |
| **Practical OOD Audit ($N=103$)** | `Nem-R1 + DLER-R1` vs. raw `r2_a2.0` | 0.136% | Composed preserves **83.3% JSON**, **46.2% IFEval**, and beats full ProRL **2.4× on HumanEval** (`30.0%` vs `12.5%`); raw `α=2.0` degrades OOD (`33.0%`) | Composed vs. base $p=0.21$ (n.s.); raw `α=2.0` vs. base $p=0.00029$ |
| **Heavy SFT+RL Basis Boundary** | `QUASAR` (`Qwen3-4B`, mean rel. shift **7.15%**) | 0.05–0.41% | Full QUASAR **82.8%** valid QASM; low-rank grafts collapse to **0%** even with restored embeddings/RMSNorm (`4.14%`/`5.27%` shift) | Spectrum-matched random `r2_a1.5` stays **20.3%** valid — confirms basis rotation |
| **Zero-Ref Agentic Exp-8 WSP** | Local `qwen4-35b-a3b` *(bare vs. tooled sandbox)* | 3.25% | Bare: 0 edits (`10.9%`) → Tooled helpers: **14.1% (`+3/-1`, net +2)**, surpassing bare frontier `gemini-helium` (`12.5%`, net +1) | Loop suppression succeeds (`closed_think 18→30`), but does not substitute for RL reasoning subspaces |

---

## Repository Structure

```text
├── LICENSE                  # MIT + NO CLAUDE License (MITNC-1.0)
├── README.md
├── paper/
│   ├── main.tex             # arXiv-ready LaTeX manuscript
│   ├── references.bib       # Verified BibTeX bibliography
│   └── preprint.md          # Rendered Markdown version of the preprint
├── data/                    # Frozen benchmark splits (MD5-recorded in paper Appendix A)
│   ├── practice.jsonl       # 24 items (16 GPQA-Diamond + 8 UGPhysics-QM)
│   ├── heldout.jsonl        # 64 items (40 GPQA-Diamond + 24 UGPhysics-QM)
│   ├── gpqa_full198.jsonl   # Full 198 GPQA-Diamond test items
│   ├── stage4a_xbench.jsonl # 106 items (56 UGPhysics-QM + 50 MATH-500)
│   ├── quasar_test64.jsonl  # 64 <=10-qubit OpenQASM 3.0 tasks (QAOA/VQE/Adaptive-VQE)
│   └── ood_suite.jsonl      # 103 OOD tasks (40 HumanEval + 39 IFEval + 24 JSON-ToolCall)
├── results/                 # Verified JSON evaluation summaries (Stages 1 through 6A)
├── scripts/                 # Deterministic workers, QASM 3.0 simulator, unit tests, offline HF sync
└── k8s/                     # Parameterized Kubernetes DRA MIG Job templates
```

---

## Reproducing Locally

1. **Sync matched base & RL checkpoints offline** (zero external dependencies beyond Python stdlib + `curl`):
   ```bash
   python3 scripts/sync_hf_model_offline.py \
     --dest ./work/models \
     --repo deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B DeepSeek-R1-Distill-Qwen-1.5B \
     --repo nvidia/Nemotron-Research-Reasoning-Qwen-1.5B Nemotron-Research-Reasoning-Qwen-1.5B \
     --repo nvidia/DLER-R1-1.5B-Research DLER-R1-1.5B-Research
   ```
2. **Verify scorers & OpenQASM 3.0 simulator unit tests** (before spending GPU time):
   ```bash
   python3 scripts/test_scorer.py
   ```
3. **Run Stages 1 → 6A** on any 24 GB+ CUDA GPU (BF16, offline mode `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`). Portable `2.47 MB` (Rank-1) and `4.78 MB` (Rank-2) `.safetensors` patches are generated deterministically by `scripts/stage5a_worker.py` (exact SHA256 digests listed in Appendix A of the preprint; derivative binaries of CC-BY-NC upstream checkpoints are intentionally omitted from this repository to respect upstream licensing).

---

## License

Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** — see [`LICENSE`](LICENSE). Permissive MIT-style terms apply to all parties except Excluded Parties defined in Section 2 (`Anthropic, PBC` and its Affiliates). Upstream benchmark datasets and base/RL model checkpoints remain subject to their respective licenses.
