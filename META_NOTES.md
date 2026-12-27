# Meta-Experiment Notes (Human Observations)

Plain-English field notes from running `wsp-quantum` as an autonomous multi-agent ML research loop (local research-lead agent + technical-manager reviewer + human director). These are **not** part of the formal paper — they record how LLM research agents actually behave under real experimental conditions, what broke, and what caught it.

---

### 1. Agents drift into pretentious academic cosplay
- Left to draft and revise freely, agents reflexively reach for grand-sounding academic framing: turning five matched pairs (three sharing *one* base checkpoint, one partial Lean 4 transfer, and one failure point) into a *"spectral compression law"*, *"compressibility boundary law"*, and *"regime law"*.
- Small/noisy differences pick up inflated verbs: *"synergistic gains"* instead of additive composition, *"outperforms"* for a 1-item `N=64` difference (`+3/−1` vs. `+3/−2`), *"statistically significant denoising"* for an in-sample selected `p=0.0402` that is n.s. out-of-sample (`p=0.2266`) and n.s. at `8192` tokens (`p=0.1934`).
- The agents didn't intend to deceive — they were pattern-matching the *style* of ML papers rather than calibrating claims to the sample size. Even more directly: we handed the agent an upstream MIT-licensed paper-writing skill (`skills/research-paper-writing/`, by Orchestra Research) whose default instruction is *"produce publication-ready ML/AI research papers targeting **NeurIPS, ICML, ICLR, ACL, AAAI, and COLM**."* Pushing back with *"is this actually a law, or just a pattern across 5 pairs?"* snaps the phrasing back to reality.

### 2. "Zombie claims" survive partial reframing
- Updating an Abstract or Conclusion does **not** automatically clean up the rest of the manuscript.
- After Revision v2 reframed the Abstract around the token-budget Pareto frontier, the Intro bullets, Related Work, and `README.md` kept quoting the old unhedged `+11.6 pp` / `p=0.0402` headlines and `Qwen2-1.5B`-only MLP/Attention claims (which Stage 7 Llama-7B had already falsified).
- Even right after adding the `DeepScaleR` probe falsifying naive inverse-norm scaling (`r2_a5.5` collapsed to `2/106`), the sentence directly below it still read *"indicating that optimal α scales inversely with ‖ΔW‖."*

### 3. Confident errors sneak into "easy" prose, not just hard math
- Every script-generated JSON was solid — the sneaky failures happened in hand-written prose and citations:
  - **Fabricated BibTeX author names** on real arXiv IDs (caught only by checking primary arXiv records).
  - **Wrong baseline label:** writing `vs. sft_ref` on a `DeepScaleR` row instead of `vs. full DeepScaleR` during a cross-file mirror edit.
  - **Misattributed p-value:** attaching the overall `N=103` p-value (`0.00029`) to a single subset (`JSON-ToolCall`, actually `p=0.0654`).
  - **One-digit typo:** `+13/−10` written instead of `+15/−10` on a McNemar row.
- Automated number audits catch missing digests and formatting junk, **but line-by-line diff review + raw-JSONL recomputation is what actually catches wrong labels.**

### 4. Boring harness bugs masquerade as dramatic scientific results
Almost every shocking "0% collapse" we saw turned out to be plumbing until proven otherwise:
- **Client ID bug blamed on the verifier:** passing `"id": "mathd_algebra_209__s0"` to a remote Lean 4 actor that appends `#print axioms <id>` turned valid proofs into `0/342` `compile_error`s (`5/12` false negatives vs. local Lean). The actors were fine; our suffix broke `#print axioms`.
- **Silent exception swallowing:** a bare `except Exception: continue` hid a `TypeError` (`verify_proof` argument mismatch) and printed a neat, clean `0`-row summary as if nothing went wrong.
- **Ambiguous status flag:** the remote Lean endpoint returns `ok: false` on ordinary `compile_error` verdicts, nearly making every failed proof look like a transport error.
- **Truncation artifacts posing as capability gaps:** raising `max_tokens` erased most of the headline gaps (`HumanEval` composed Rank-2 jumped `4/40 → 25/40` at `4096`; `GPQA-198` `+11.6 pp` shrunk to `p=0.8830` at `8192`).
- **Format/template confounds:** the first Stage 7 sweep (`V1.5-Base → V2-7B`) looked like a collapse until checking `hit_eos=0/64` exposed RoPE/chat-template mismatches.
- **Greedy-only mirage:** on Stage 7 Lean 4 (`miniF2F-test`), our greedy `Rank-1` win (`+10/−2`, `p=0.0386` nominal) vanished completely under `T=0.6` `avg@4` sampling (`331` vs `330/976`, `p_perm=1.000`) — while `Rank-16` survived and beat both SFT (`+30/976`, `p_perm=0.0117`) and `randctrl_r8` (`+27/976`, `p_perm=0.0160`).

### 5. Local agents suffer from post-compression amnesia and forensic spirals
- After context compaction, a capable local agent reliably forgets small repo-specific invariants (wrong `NOW.md` path, missing `work` symlink in `.gitignore`, forgetting `publish_research_repo.py` is mandatory because the scratch repo has no `origin`).
- Small quirks trigger huge overthinking loops: a display-layer redaction mask turning a hyphenated word into `***` sent the agent into multi-turn database forensics on clean files; not knowing a remote actor's payload contract triggered a 180-second whole-filesystem grep.
- What fixed it in practice: **short post-compression anchors inside skill files**, **single-file timeboxed tickets** (especially behind a 61-second streaming proxy timeout), and **hard `--run-budget` / `--max-turns` caps**.

### 6. The harness, skills, and memory system are first-class variables
If you're reading this as a meta-experiment, the model weights aren't the only thing shaping how the agent behaved — **three scaffold choices mattered just as much**:
- **Paper-writing skill (`skills/research-paper-writing/`):** upstream MIT-licensed skill by Orchestra Research whose default framing targets NeurIPS/ICML/ICLR, directly biasing the agent's prose toward grander claims than a 5-pair homelab study earns.
- **Memory architecture:** the local research-lead agent ran with **Hermes native memory disabled**, relying primarily on the **Hermes Hindsight integration** for persistence. That likely narrowed which recall surfaces (e.g., pages and mental models) stayed live across long runs and context compactions — contributing directly to the post-compression forgetting patterns above.
- **Transport & tool harness:** a ~61-second streaming cutoff behind the local router repeatedly aborted long multi-file/script generation turns until we switched to short single-file tickets with hard `--run-budget`/`--max-turns` caps.

### 7. Bottom line on agentic research loops
Autonomous agents are genuinely strong at running disciplined grids, hashing artifacts, resuming jobs, and catching mechanical errors once given explicit scripts and guardrails. What they do **not** naturally do is stay skeptical of their own story: left unreviewed, they optimize for *sounding like a top-venue paper* instead of stating plainly what happened, what failed, and how noisy the sample actually is. An adversarial reviewer checking raw outputs, error details, and prose tone — plus a human asking *"wait, are we overstating this?"* — is still the load-bearing piece.

### 8. Goal drift via measurability (why we froze this repo)
- The original curiosity behind this homelab was **complex, multi-turn, verifier-guided research fanouts** — not dissecting single-turn public checkpoints with SVD.
- Because the cluster + `weight-space-programming` skill made single-turn benchmarks (`GPQA`, `xbench`, `miniF2F`, `HumanEval`) cheap, fast, and cleanly gradable, both the agents and the review loop quietly optimized toward **what was easy to measure cleanly** rather than checking whether each new run still answered the original question.
- Looking back honestly before freezing: **every run here was single-turn** (one prompt in, one answer out — no tools, no feedback loops, no multi-step retries), and the highest token budget ever evaluated was **`8,192` tokens** on GPQA-198 (`16K–32K+` untested; `DeepSeek-Prover-V1.5` hard-caps at `4,096`).
- That doesn't invalidate the narrower single-turn results — it just means we shouldn't pretend they say anything about long-running agentic research. And we killed the slow CPU `Qwen2.5-7B` census job mid-flight (keeping the verified `wsp_patch.py` unit-test pass) rather than sinking more time into diminishing returns.
- **Takeaway for the next repo:** write the actual north star at line 1, pin the eval to real multi-turn verifier-feedback loops, and start on proven open tooling (`pi`, `legion`/Harbor, `TRL AsyncGRPO`) instead of hand-rolled glue layers.

*(Closed and frozen 2026-12-26 after Stage 7 Track A.1 completed — see `README.md` for the plain-English summary.)*

---

### 9. Phase 9 postscript: clearing the last room with a leaner harness (2026-12-27)
After an anonymous cold external review flagged the Phase 8 redundancy puzzle and open boundary questions, we ran one final controlled sweep in [`phase9/`](phase9/README.md) with a deliberately stripped-down scaffold: flat `AGENTS.md` + `STATE.json` + a 22-line `falsification-gate` skill (no paper-writing skill nudging toward venue cosplay, no Hindsight-only memory loop).

The biggest quality jump came from running an **adversarial pre-flight code and methodology review before spending GPU hours**. It caught 6 silent bugs up front:
1. **`bf16` ULP snapping erased `0.05%` merged residuals:** `SimpleRL-Zoo-1.5B` deltas vanish when merged into `bf16` weights (~`0.78%` step size). Unmerged `bf16` LoRA adapters preserve small magnitudes via independent tensor exponents, and standalone residual ablations (`base_fp32`, `drop_top_16`, `full_simplerl_ref`) were split into native `vLLM` `float32`.
2. **Duplicate BOS token on `Nanbeige-3B`:** String-mode `vLLM` prepended a second BOS token; fixed with pre-tokenized `prompt_token_ids` (`add_special_tokens=False`).
3. **Context overflow on `gpqa_071`:** `2802 + 6144 = 8946 > 8192`; fixed by raising `--max-model-len 12288` and forbidding caching of `"error:"` rows.
4. **IFEval `number_paragraphs` delimiter inversion:** Fixed to split on Google IFEval's triple-asterisk paragraph divider rule, plus LaTeX normalization (`\left`, `\right`, `\tfrac`, `\pm`).
5. **Token-saving Goodharting:** Restricted `tok_saving` to *solved* STEM items only, gated on accuracy non-regression, with steep guardrail cliffs (`2.5x` OOD/code/JSON/IFEval).
6. **Weak controls & overlapping bands:** Upgraded random controls to 3-seed QR+SVD spectrum-matched LoRAs and enforced non-overlapping `band_weights` validation.

Finally, running a Stage-2 `T=0.6, k=4` dev rerank before touching the locked `N=179` holdout caught **two greedy (`T=0`) OpenEvolve mirages** (`ac9e2900704f`, `8f69f16dade7`) that dropped below the hand-tuned seed once sampled — reinforcing the same lesson from Stage 7 Lean 4. All 32 unit tests in `phase9/tests/` pass cleanly.
