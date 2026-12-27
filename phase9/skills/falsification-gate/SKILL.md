---
name: falsification-gate
description: Mandatory statistical, confound, and prose audit before recording any experimental conclusion in STATE.json or README.md.
---

# Falsification Gate (`falsification-gate`)

Run this checklist whenever an experiment finishes. Your job is to **try to break the apparent result**, not sell it.

## 1. Plumbing & Confound Audit (Check First)
- **Zero-output / EOS check:** Did `hit_eos` drop near 0, or did `compile_error` / format failures spike to 100%? Assume a harness, template, EOS token, or RoPE bug until proven otherwise by inspecting 5 raw generations.
- **Truncation check:** Compare `hit_max_tokens` and median/p90 token counts across arms. If ` arm A` beats `arm B` only because `arm B` truncated at `max_tokens`, label it **verbosity/termination relief**, NEVER "higher reasoning capability."
- **Collateral OOD check:** Did a reasoning/verbosity patch degrade structured tool calling (`JSON-ToolCall`) or code generation? Check guardrail slices on every candidate.

## 2. Statistical Audit
- **Cluster-level paired tests:** When evaluating $k$ samples per problem (`avg@k`, `pass@k`), repeated samples on the same problem are **not independent**. Compute paired problem-level differences $\delta_i = \bar{y}_{i,A} - \bar{y}_{i,B}$ across $N$ problems and run a 20,000-draw paired sign-flip permutation test + bootstrap 95% CI.
- **Non-significance != equivalence:** Never write `p > 0.05` proves two arms are equal; report the 95% CI on their difference.
- **Capability frontier vs. trajectory sharpening:** Compare `avg@k` against `pass@k` (and solution-set overlap). If `avg@k` rises significantly while `pass@k` stays flat, report that the patch **sharpens reliability on already-reachable problems** rather than unlocking new ones.

## 3. Prose Audit
- Strip words like *"law"*, *"universal"*, *"synergistic"*, *"breakthrough"*, *"proves"*.
- Verify every number in prose directly against raw `results/*.json` via script before committing.
