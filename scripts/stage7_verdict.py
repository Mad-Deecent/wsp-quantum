"""Stage 7 verdict: fold the Prover family-breadth sweep into the skill's flat-file verdict.

Data-driven — reads ONLY what the worker wrote to /work/stage7 (== work/stage7 on the PVC):
  - stage7_results.jsonl   (per-arm, appended incrementally; robust to a partial/deadline sweep)
  - stage7_delta_w_census.json (matched-pair ΔW census)
Produces the verdict the weight-space-programming skill requires: does any low-rank ΔW graft
beat the V1.5-Base baseline on private heldout, and (if present) does it clear the norm-matched
random control? Handles a partial sweep gracefully (missing arms are reported, not assumed).
"""
import json
import os
import sys

OUT_DIR = os.environ.get("STAGE7_DIR", "/work/stage7")


def load_jsonl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    results = load_jsonl(os.path.join(OUT_DIR, "stage7_results.jsonl"))
    census_path = os.path.join(OUT_DIR, "stage7_delta_w_census.json")
    census = json.load(open(census_path)) if os.path.exists(census_path) else None

    if not results:
        print("STAGE7_VERDICT: no arms recorded yet (sweep may still be loading)")
        return

    baseline = next((r for r in results if r.get("family") == "baseline"), None)
    grafts = [r for r in results if r.get("family") == "sparse_graft"]
    controls = [r for r in results if r.get("family") == "random_control"]

    print("=" * 72)
    print("STAGE 7 VERDICT — Prover-V1.5-Base <-> V2-7B family breadth (heldout n=64 @4096)")
    print("=" * 72)

    if baseline:
        print(f"\nBASELINE  V1.5-Base: acc={baseline['acc']:.4f} "
              f"({baseline['correct']}/{baseline['n']})  wrong={baseline['wrong']} missing={baseline['missing']} "
              f"hit_max={baseline['hit_max']} looping={baseline['looping']} med_tok={baseline['median_tokens']}")
    else:
        print("\nBASELINE  (not yet recorded)")

    if census:
        c = census.get("census", {})
        rels = [v["rel_fro"] for v in c.values() if "rel_fro" in v]
        top1 = [v.get("sv_top1_energy") for v in c.values() if v.get("sv_top1_energy") is not None]
        print(f"\nΔW CENSUS: {len(c)} tensors  mean_rel_fro={sum(rels)/max(len(rels),1):.5f}  "
              f"max_rel_fro={max(rels) if rels else 0:.5f}  "
              f"mean_top1_SVD_energy={sum(top1)/max(len(top1),1):.4f}" if top1 else
              f"\nΔW CENSUS: {len(c)} tensors  mean_rel_fro={sum(rels)/max(len(rels),1):.5f}")

    print(f"\n{'ARM':30s} {'rank':>4} {'acc':>7} {'net':>5} {'res/reg':>9} {'miss':>5} {'hitmax':>6} {'medtok':>6} {'edit%':>7}")
    print("-" * 72)
    for r in results:
        if r.get("family") == "baseline":
            continue
        pd = r.get("paired_vs_base", {})
        net = pd.get("net", "-")
        res_reg = f"{pd.get('rescues','-')}/{pd.get('regressions','-')}"
        tag = "CTRL" if r.get("random_control") else f"r{r.get('rank')}"
        print(f"{r['name']:30s} {tag:>4} {r.get('acc',0):7.4f} {str(net):>5} {res_reg:>9} "
              f"{r.get('missing','-'):>5} {r.get('hit_max','-'):>6} {r.get('median_tokens','-'):>6} "
              f"{100*r.get('edited_frac',0):7.4f}")

    # Verdict logic
    print("\n" + "-" * 72)
    if baseline and grafts:
        bacc = baseline["acc"]
        beat = [g for g in grafts if g.get("acc", 0) > bacc]
        clear_net = [g for g in grafts if g.get("paired_vs_base", {}).get("net", 0) > 0]
        ctrl_acc = controls[0]["acc"] if controls else None
        print(f"baseline_acc={bacc:.4f}  grafts_recorded={len(grafts)}  "
              f"grafts_beating_baseline={len(beat)}  grafts_with_positive_net={len(clear_net)}")
        if controls:
            print(f"random_control_acc={ctrl_acc:.4f}  (a real graft must beat this to be credited)")
            credited = [g for g in grafts if g.get("acc", 0) > ctrl_acc and g.get("paired_vs_base", {}).get("net", 0) > 0]
            print(f"grafts_cleared_control={len(credited)}")
        else:
            print("random_control: NOT COMPLETED (partial sweep) — no positive edit can be credited "
                  "without the matched control (skill invariant #4); report graft trajectory only.")
        if not beat:
            print("VERDICT: no low-rank ΔW graft beat the V1.5-Base baseline on this family's heldout — "
                  "a boundary/negative result, reported in full per the skill (negative results carry weight).")
        elif not controls:
            print("VERDICT: some graft beat baseline but the random control is missing — UNCONFIRMED; "
                  "do not claim transfer until the control arm completes.")
        else:
            print("VERDICT: graft(s) beat baseline AND the control ran — cross-check cleared-control set above.")
    else:
        print("VERDICT: sweep incomplete (baseline or grafts missing) — partial result, report what landed.")

    # Flat-file verdict artifact
    verdict = {
        "pair": "DeepSeek-Prover-V1.5-Base <-> DeepSeek-Prover-V2-7B",
        "split": "heldout",
        "n": baseline["n"] if baseline else None,
        "baseline_acc": baseline["acc"] if baseline else None,
        "arms_recorded": len(results),
        "grafts": [{"name": g["name"], "rank": g.get("rank"), "acc": g.get("acc"),
                    "net": g.get("paired_vs_base", {}).get("net")} for g in grafts],
        "control_acc": controls[0]["acc"] if controls else None,
        "census_mean_rel_fro": (sum(v["rel_fro"] for v in census["census"].values() if "rel_fro" in v)
                                / max(len([v for v in census["census"].values() if "rel_fro" in v]), 1)) if census else None,
    }
    vp = os.path.join(OUT_DIR, "stage7_verdict.json")
    with open(vp, "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"\nwrote {vp}")


if __name__ == "__main__":
    main()