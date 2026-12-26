---
name: public-research-publishing
description: "Use when scrubbing, verifying, and pushing public research."
version: 1.0.0
author: Nyx
license: MIT
metadata:
  hermes:
    tags: [publishing, arxiv, paper, pii-scrub, provenance, github, mitnc]
    category: mlops
    related_skills: [weight-space-programming, openevolve-gpu-arcs, grounded-citations, github-repo-management]
---

# Public Research Publishing — Continuous Experiment-to-Paper-to-GitHub Loop

## When to Use
Use whenever a completed experiment needs to be folded into a live research paper (`paper/main.tex` + `paper/preprint.md`), audited for number/citation accuracy and AI provenance transparency, scrubbed of all PII/internal infrastructure metadata, and pushed to a public GitHub repository. Designed so locally hosted models (`qwen4-35b-a3b`) can run the entire closing loop mechanically without leaks or drift.

## Core Invariants (non-negotiable)

1. **Public repo = zero internal leaks.** Never add `origin` or run `git push` from the local scratch repo (`<home>/projects/wsp-quantum`), and never push local scratch git history directly to a public remote. Always stage onto a clean clone of the public remote via `scripts/publish_research_repo.py` and pass the automated PII/IP/hostname/secret/path scanner (`0` hits mandatory) before committing or pushing. Keep both `work` (symlink) and `work/` (directory) in `.gitignore` so a symlink to the NFS PVC is never staged.
2. **Never fabricate or hand-copy numbers.** Every metric, rescue/regression count, McNemar p-value, and dataset MD5 in `paper/main.tex` and `paper/preprint.md` must come from verified JSON/JSONL records and pass `scripts/audit_paper_numbers.py`. Export each newly completed stage's verified summary JSON into `results/*.json` before updating prose or publishing (don't leave cited summaries solely under `work/`).
3. **Keep AI assistance provenance transparent and auditable.** Run `scripts/update_ai_provenance.py` against `~/.hermes/state.db` (`session_model_usage`, read-only) whenever models were swapped during a campaign, and keep the **AI Assistance and Provenance Disclosure** section accurate (separating orchestrating assistants from experimental subjects).
4. **Report negative results, random controls, and boundaries honestly.** Never drop a failed random control, OOD regression, or negative boundary experiment from tables or prose.
5. **Respect upstream checkpoint licensing.** Do not commit derivative `.safetensors` binaries of `CC-BY-NC` upstream models into permissive/MITNC public repos; publish the exact deterministic reproduction script and SHA256 digests instead.
6. **Timeline notes state dates, not durations.** When documenting the experiment program (README/paper), state the start date and what is currently in use. Do not name retired stacks (they go stale) and do not write duration windows ('within a 36-hour window') — duration claims are a maintenance burden that ages as the program extends. Fixed historical dates (program origin) are fine.
7. **Verify the remote before any publication status claim.** Answer "is it posted?" from the remote's actual state — `git ls-remote <remote> main`, the `results/` record set, and the live commit SHA via `gh api` — never from memory or from what was reported in chat. The audited remote record is the source of truth; a chat summary is not publication. If a stage is incomplete or unaudited, state plainly what is banked and what is blocking rather than implying the results are available.

## Mechanical End-to-End Loop (after every experiment stage completes)

### Step 1 — Audit verified results & dataset digests
Run the deterministic paper auditor against the local research workspace:

```bash
python3 scripts/audit_paper_numbers.py --repo <home>/projects/wsp-quantum
```

Checks:
- Every `results/*.json` summary parses cleanly and lists exact accuracies/p-values.
- Every `data/*.jsonl` file's live MD5 matches `paper/main.tex` and `paper/preprint.md` Appendix A.
- Every `\cite{...}` key in `paper/main.tex` exists in `paper/references.bib`.
- `paper/main.tex` and `paper/preprint.md` contain no leftover placeholders (`TODO`, `TBD`, `in progress` on finished stages).

### Step 2 — Update paper & transparent AI provenance
1. Update `paper/main.tex` and `paper/preprint.md` in lockstep with the verified new table rows, paired McNemar stats, and honest boundary/limitation notes (formal scientific prose; no informal voice).
2. Refresh the model-switch provenance audit if any model swaps occurred:
   ```bash
   python3 scripts/update_ai_provenance.py --session <session_id> --since 2026-12-22
   ```
   Verify the **AI Assistance and Provenance Disclosure** section matches the SQLite ledger.

### Step 3 — Dry-run scrub, syntax-check, and PII gate
```bash
python3 scripts/publish_research_repo.py \
  --src <home>/projects/wsp-quantum \
  --remote Mad-Deecent/wsp-quantum \
  --staging /tmp/wsp-quantum-public \
  --dry-run
```

Verify output shows:
- `py_compile`: `0` errors across all copied `scripts/*.py`
- `PII / infra / secret audit`: **`0` hits** (checks private IPs, `*.internal`, internal hostnames `<gpu-node>`/`<node-2>`/`<node-3>`/`<cluster>`, personal locations/emails, tokens/<secret-store> URLs, private `<home>` or `<nfs-mount>` paths, and internal k8s namespaces).
- License check confirms `LICENSE` (`MITNC-1.0` when Anthropic exclusion is requested) is intact and no `*.safetensors` binaries are staged.

### Step 4 — Publish & verify remote HEAD
```bash
python3 scripts/publish_research_repo.py \
  --src <home>/projects/wsp-quantum \
  --remote Mad-Deecent/wsp-quantum \
  --staging /tmp/wsp-quantum-public \
  --message "results: fold verified Stage <N> results into preprint and results/" \
  --push
```

Confirm the script prints the live GitHub commit SHA via `gh api repos/<owner>/<repo>/commits/main`. Never report a push complete without the verified remote SHA. Verify file contents against the git tree via `gh api repos/<owner>/<repo>/contents/<path>` — not raw.githubusercontent.com, which serves cached content for a while after a push and will falsely report fresh changes as missing.
