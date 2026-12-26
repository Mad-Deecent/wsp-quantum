# Agent Skills Used in `wsp-quantum`

For full transparency (see also [META_NOTES.md](../META_NOTES.md)), these are the
anonymized copies of the agent skill instructions our local research-lead agent
used during this campaign. Internal hostnames, namespaces, and local paths have
been replaced with placeholders (`<gpu-node>`, `<research-namespace>`, `<home>`,
`<cluster>`, `<secret-store>`, `<nfs-mount>`).

| Directory | Role | Attribution / Notes |
|---|---|---|
| `weight-space-programming/` | Experiment workflow, random-control rules, Lean 4 / `miniF2F` post-compression anchor, and reusable offline scorers/job template | Written in-repo for this campaign |
| `public-research-publishing/` | Clean-clone publish gate (`audit_paper_numbers.py`, `publish_research_repo.py`), PII scanner, and AI provenance script | Written in-repo for this campaign |
| `research-paper-writing/` | Paper-writing pipeline (`SKILL.md` + `references/`; LaTeX venue `templates/` omitted to keep repo lean) | Upstream MIT-licensed skill by **Orchestra Research** (v1.1.0). *Note:* its default framing targets NeurIPS/ICML/ICLR — which directly explains why agent drafts drifted into grandiose "law" phrasing! |
| `research-claim-ledger/` | Structured claim-to-evidence tracking instructions | Included as used alongside the research loop |

*Note on omitted harness/memory layers:* these Markdown skills were only one variable. The local research-lead agent ran inside Hermes with **native memory disabled**, relying primarily on the **Hermes Hindsight integration** (whose integration surface for things like pages and mental models may be narrower than native memory — see [META_NOTES.md](../META_NOTES.md)).
