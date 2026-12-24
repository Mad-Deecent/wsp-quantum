#!/usr/bin/env python3
"""Compile all verified WSP-Quantum stages (1 -> 5B) + OE-arc v2 progress into WSP_QUANTUM_REPORT.md."""
import glob
import hashlib
import json
import os
import time

ROOT = "."
WORK = os.path.join(ROOT, "work")
OUT_MD = os.path.join(ROOT, "WSP_QUANTUM_REPORT.md")


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def md5_of(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest() if os.path.exists(path) else "missing"


def main():
    lines = [
        "# Weight-Space Programming & Spectral RL Dissection — Lab Report",
        "",
        f"_Auto-compiled from verified flat-file experiment records at {time.strftime('%Y-%m-%d %H:%M %Z')}._",
        "",
        "## Dataset Provenance (Frozen MD5s)",
        "",
        "| File | Items | MD5 |",
        "|---|---:|---|",
    ]
    for fn in ["practice.jsonl", "heldout.jsonl", "gpqa_full198.jsonl", "stage4a_xbench.jsonl", "quasar_test64.jsonl"]:
        p = os.path.join(ROOT, "data", fn)
        if os.path.exists(p):
            n = sum(1 for l in open(p) if l.strip())
            lines.append(f"| `data/{fn}` | {n} | `{md5_of(p)}` |")

    # Stage 1 & 2A & 2B
    s1 = load_json(os.path.join(WORK, "stage1", "stage1_summary.json"))
    s2a = load_json(os.path.join(WORK, "stage2a", "stage2a_summary.json"))
    s2b_r = load_json(os.path.join(WORK, "stage2b", "stage2b_ranks_summary.json"))
    s2b_d = load_json(os.path.join(WORK, "stage2b", "stage2b_decompose_summary.json"))
    if s1 and s2b_r and s2b_d:
        lines += [
            "",
            "## Stages 1–2B — Held-out (n=64: 40 GPQA-Diamond + 24 UGPhysics-QM, 4096 tok)",
            "",
            "| Arm | Eff. Params | Overall | GPQA-D | UGPhysics-QM | Looping | Closed `</think>` | Paired vs Base |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        t_h = s1["target"]["heldout"]
        r_h = s1["reference"]["heldout"]
        lines.append(
            f"| `DeepSeek-R1-1.5B` (base) | 0% | {100*t_h['acc']:.1f}% ({t_h['correct']}/64) | "
            f"{100*t_h['by_source']['GPQA-Diamond']['acc']:.1f}% | {100*t_h['by_source']['UGPhysics-QM']['acc']:.1f}% | "
            f"{t_h['looping']} | {t_h['closed_think']} | — |"
        )
        all_2 = []
        if s2a:
            all_2.extend([r for r in s2a["results"] if r.get("split") == "heldout"])
        all_2.extend(s2b_r["results"])
        all_2.extend(s2b_d["results"])
        for r in all_2:
            bs = r.get("by_source", {})
            pd = r.get("paired_vs_base", {})
            pstr = f"+{pd.get('rescues',0)}/-{pd.get('regressions',0)} (net {pd.get('net',0):+d})" if pd else "—"
            lines.append(
                f"| `{r['name']}` | {100*r.get('edited_frac',0):.3f}% | {100*r['acc']:.1f}% ({r['correct']}/64) | "
                f"{100*bs.get('GPQA-Diamond',{}).get('acc',0):.1f}% | {100*bs.get('UGPhysics-QM',{}).get('acc',0):.1f}% | "
                f"{r['looping']} | {r['closed_think']} | {pstr} |"
            )
        lines.append(
            f"| `Nemotron-ProRL-1.5B` (full RL) | 100% | {100*r_h['acc']:.1f}% ({r_h['correct']}/64) | "
            f"{100*r_h['by_source']['GPQA-Diamond']['acc']:.1f}% | {100*r_h['by_source']['UGPhysics-QM']['acc']:.1f}% | "
            f"{r_h['looping']} | {r_h['closed_think']} | (full ref) |"
        )

    # Stage 3A + 4A GPQA-198 α-ceiling
    s3a = load_json(os.path.join(WORK, "stage3a", "stage3a_summary.json"))
    s4a = load_json(os.path.join(WORK, "stage4a", "stage4a_summary.json"))
    if s3a:
        lines += [
            "",
            "## Stages 3A & 4A — Full N=198 GPQA-Diamond & α-Ceiling Curve",
            "",
            "| Arm | Eff. Params | Acc (N=198) | Hit 4096 | Looping | Closed `</think>` | Paired vs Base (McNemar) |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        gpqa_rows = list(s3a["results"])
        if s4a:
            gpqa_rows.extend([r for r in s4a["results"] if r.get("split") == "gpqa198"])
        for r in gpqa_rows:
            pd = r.get("paired_vs_base")
            pstr = f"+{pd['rescues']}/-{pd['regressions']} (net {pd['net']:+d}, p={pd['mcnemar_p']})" if pd else "—"
            ef = f"{100*r.get('edited_frac',0):.3f}%" if "edited_frac" in r else "—"
            lines.append(
                f"| `{r['name']}` | {ef} | {100*r['acc']:.1f}% ({r['correct']}/198) | {r['hit_max']} | "
                f"{r['looping']} | {r['closed_think']} | {pstr} |"
            )

    # Stage 4A + 5A Cross-Benchmark (xbench: 56 UGPhysics-QM + 50 MATH-500)
    s5a = load_json(os.path.join(WORK, "stage5a", "stage5a_summary.json"))
    xb_rows = []
    if s4a:
        xb_rows.extend([r for r in s4a["results"] if r.get("split") == "xbench"])
    if s5a:
        xb_rows.extend([r for r in s5a["results"] if r.get("split") == "xbench"])
    if xb_rows:
        lines += [
            "",
            "## Stages 4A & 5A — Cross-Benchmark Generalization & Spectral Composition (`xbench`: 50 MATH-500 + 56 UGPhysics-QM)",
            "",
            "| Arm | Overall (n=106) | MATH-500 (50) | UGPhysics-QM (56) | Med Tok | Looping | Paired vs Base (McNemar) |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for r in xb_rows:
            bs = r.get("by_source", {})
            pd = r.get("paired_vs_base")
            pstr = f"+{pd['rescues']}/-{pd['regressions']} (net {pd['net']:+d}, p={pd['mcnemar_p']})" if pd else "—"
            lines.append(
                f"| `{r['name']}` | {100*r['acc']:.1f}% ({r['correct']}/106) | "
                f"{100*bs.get('MATH-500',{}).get('acc',0):.1f}% | {100*bs.get('UGPhysics-QM',{}).get('acc',0):.1f}% | "
                f"{r['median_tokens']} | {r['looping']} | {pstr} |"
            )

    if s5a:
        h5_rows = [r for r in s5a["results"] if r.get("split") == "heldout"]
        if h5_rows:
            lines += [
                "",
                "## Stage 5A — N=4 Heldout (DeepScaleR, DLER & Spectral Composition, n=64)",
                "",
                "| Arm | Overall (n=64) | GPQA-D (40) | UGPhysics-QM (24) | Med Tok | Looping | Paired vs Base (McNemar) |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
            for r in h5_rows:
                bs = r.get("by_source", {})
                pd = r.get("paired_vs_base")
                pstr = f"+{pd['rescues']}/-{pd['regressions']} (net {pd['net']:+d}, p={pd['mcnemar_p']})" if pd else "—"
                lines.append(
                    f"| `{r['name']}` | {100*r['acc']:.1f}% ({r['correct']}/64) | "
                    f"{100*bs.get('GPQA-Diamond',{}).get('acc',0):.1f}% | {100*bs.get('UGPhysics-QM',{}).get('acc',0):.1f}% | "
                    f"{r['median_tokens']} | {r['looping']} | {pstr} |"
                )
        lines += [
            "",
            "### Exported Portable Spectral Patches (`/work/patches/`)",
            "",
            "| Model | Mean rel_diff | Mean top-1 energy | Mean top-2 energy | R1 Patch | R2 Patch |",
            "|---|---:|---:|---:|---|---|",
        ]
        for st in s5a.get("spectral_stats", []):
            p1 = st.get("patches", {}).get("r1", {})
            p2 = st.get("patches", {}).get("r2", {})
            lines.append(
                f"| `{st['tag']}` | {st['mean_rel_diff']:.5f} | {100*st['mean_top1_energy']:.1f}% | "
                f"{100*st['mean_top2_energy']:.1f}% | {p1.get('mb','?')} MB (`{p1.get('sha256_16','')}`) | "
                f"{p2.get('mb','?')} MB (`{p2.get('sha256_16','')}`) |"
            )

    # Stage 4B QUASAR 4B OpenQASM 3.0
    s4b = load_json(os.path.join(WORK, "stage4b", "stage4b_summary.json"))
    if s4b:
        lines += [
            "",
            "## Stage 4B — Cross-Family Stress Test: QUASAR `Qwen3-4B` OpenQASM 3.0 Quantum Circuits (n=64)",
            "",
            "| Arm | Eff. Params | Valid QASM 3.0 | SREV Pass | Mean Approx Ratio | Valid Mean Approx | Med Tok |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in s4b["results"]:
            lines.append(
                f"| `{r['name']}` | {100*r.get('edited_frac',0):.3f}% | "
                f"{100*r['valid_qasm_rate']:.1f}% ({r['valid_qasm_n']}/64) | "
                f"{100*r['srev_pass_rate']:.1f}% ({r['srev_pass_n']}/64) | "
                f"{r['mean_approx_ratio']:.4f} | {r['valid_mean_approx_ratio']:.4f} | {r['median_tokens']} |"
            )

    # Stage 3B & 5B Agentic Exp-8 Benchmarks
    s3b = load_json(os.path.join(WORK, "stage3b", "editor_benchmark_summary.json"))
    s5b = load_json(os.path.join(WORK, "stage5b", "trial_qwen4_tooled.json"))
    if s3b or s5b:
        lines += [
            "",
            "## Stages 3B & 5B — Zero-Reference Agentic Exp-8 Benchmark (Bare vs Tooled Sandbox, n=64)",
            "",
            "| Editor | Sandbox | Edited Weights | Overall | GPQA-D | Hit 4096 | Looping | Closed `</think>` | Paired vs Base |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in (s3b or []):
            h = r["heldout"]
            pd = h["paired_vs_base"]
            lines.append(
                f"| `{r['editor']}` | bare | {100*r['weight_diff']['changed_frac']:.3f}% | "
                f"{100*h['acc']:.1f}% ({h['correct']}/64) | {100*h['by_source']['GPQA-Diamond']['acc']:.1f}% | "
                f"{h['hit_max']} | {h['looping']} | {h['closed_think']} | +{pd['rescues']}/-{pd['regressions']} (net {pd['net']:+d}) |"
            )
        if s5b and s5b.get("heldout"):
            h = s5b["heldout"]
            pd = h.get("paired_vs_base", {})
            wd = s5b.get("weight_diff", {})
            lines.append(
                f"| `qwen4_tooled` | tooled helpers | {100*wd.get('changed_frac',0):.3f}% | "
                f"{100*h['acc']:.1f}% ({h['correct']}/64) | {100*h['by_source']['GPQA-Diamond']['acc']:.1f}% | "
                f"{h['hit_max']} | {h['looping']} | {h['closed_think']} | +{pd.get('rescues',0)}/-{pd.get('regressions',0)} (net {pd.get('net',0):+d}) |"
            )

    # OE-arc v2 leaderboard snapshot
    oe_sums = sorted(glob.glob("./external/inkling-oe-v2/*/proxy_summary.json"))
    if oe_sums:
        lines += [
            "",
            "## Parallel Track — Inkling-2-Mini `oe-arc` v2 Leaderboard (N=120 fixed v2 scorer)",
            "",
            "| CID | dev_acc | c / w / m | max_text_chars | rank/alpha | lr | sched | train_min |",
            "|---|---:|---|---:|---|---|---|---:|",
        ]
        parsed = [json.load(open(p)) for p in oe_sums]
        parsed.sort(key=lambda d: -d.get("dev_acc", 0))
        for d in parsed[:15]:
            rec = d["recipe"]
            lines.append(
                f"| `{d['cid']}` | **{100*d['dev_acc']:.1f}%** | {d['correct']}/{d['wrong']}/{d['missing']} | "
                f"{rec['data']['max_text_chars']} | r{rec['lora']['rank']}/a{rec['lora']['alpha']} ({rec['lora']['target_set']}) | "
                f"{rec['train']['lr']} | {rec['train']['scheduler']} | {d['train_wall_min']:.1f} |"
            )

    with open(OUT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)", flush=True)


if __name__ == "__main__":
    main()
