"""Stage 7 follow-up: matched random controls to interpret the attn_only positive candidate.

Why this exists: the main sweep (wsp-quantum-stage7-prover) hit its activeDeadlineSeconds and
partial-completed with 7 arms banked — every full/mlp graft negative or a wash, and the ONE
positive candidate `graft_all30_r8_attn_only` (acc 0.1406 vs baseline 0.1094, net +2). The
worker's designed control (`randctrl_all30_r8`, all-tensor) was last in the queue and the
deadline killed it first. Per the weight-space-programming skill invariant #4 — never trust a
positive edit without a MATCHED random control — that candidate is UNCONFIRMED until a control
runs. This follow-up supplies exactly the missing controls and nothing else.

It reuses the unit-tested stage7_worker functions VERBATIM (apply_svd_graft / evaluate_heldout /
paired_diff / load_ref_tensors / restore); it does NOT re-run the baseline (records are read from
work/stage7/stage7_baseline_heldout.jsonl) and does NOT recompute the ΔW census (already on disk).
Controls appended to stage7_results.jsonl incrementally (per-arm fsync), so a kill loses no arm.

Arms:
  randctrl_all30_r8_attn : random rank-8 ATTN-only perturbation, spectrum-matched (seed 3407)
                           -> the matched control for the attn_only positive candidate
  randctrl_all30_r8     : the designed all-tensor random rank-8 control (seed 3407)
                           -> completes the rank-sweep-vs-control story for the full graft
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage7_worker as W  # noqa: E402  (tested harness; reuse, don't reimplement)

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def main():
    os.makedirs(W.OUT_DIR, exist_ok=True)
    heldout = [json.loads(l) for l in open(os.path.join(W.DATA_DIR, "heldout.jsonl")) if l.strip()]

    # Baseline records from disk — paired_diff needs id+verdict; no baseline re-run.
    base_path = os.path.join(W.OUT_DIR, "stage7_baseline_heldout.jsonl")
    if not os.path.exists(base_path):
        raise SystemExit(f"baseline records missing at {base_path} — run the main sweep first")
    base_recs = [json.loads(l) for l in open(base_path) if l.strip()]
    print(f"STAGE7_CTRL loaded {len(base_recs)} baseline records from disk", flush=True)

    tok = AutoTokenizer.from_pretrained(W.BASE_DIR)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        W.BASE_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    eos_ids = {tok.eos_token_id, tok.pad_token_id}
    if isinstance(model.generation_config.eos_token_id, list):
        eos_ids.update(model.generation_config.eos_token_id)
    elif model.generation_config.eos_token_id is not None:
        eos_ids.add(model.generation_config.eos_token_id)
    eos_ids.discard(None)

    base_cache = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
    ref_tensors = W.load_ref_tensors(W.REF_DIR)

    attn_sufs = [
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
        "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias",
    ]
    mlp_sufs = ["mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"]
    all_sufs = attn_sufs + mlp_sufs
    all30 = list(range(W.N_LAYERS))

    # Spectrum-matched random controls (random directions, real ΔW singular values, seed 3407).
    controls = [
        ("randctrl_all30_r8_attn", all30, attn_sufs, 8, 3407),  # matched to attn_only candidate
        ("randctrl_all30_r8", all30, all_sufs, 8, 3407),        # designed all-tensor control
    ]

    done = []
    for name, lys, sufs, rk, rseed in controls:
        touched, eff_p, eff_f = W.apply_svd_graft(model, base_cache, ref_tensors, lys, sufs, rk, random_seed=rseed)
        save_p = os.path.join(W.OUT_DIR, f"heldout_{name}.jsonl")
        met, recs = W.evaluate_heldout(model, tok, eos_ids, heldout, save_p)
        entry = {
            "name": name,
            "family": "random_control",
            "split": "heldout",
            "rank": rk,
            "random_control": True,
            "tensor_set": "attn" if sufs is attn_sufs else "all",
            "edited_weights": eff_p,
            "edited_frac": eff_f,
            "paired_vs_base": W.paired_diff(base_recs, recs),
            **met,
        }
        with open(os.path.join(W.OUT_DIR, "stage7_results.jsonl"), "a") as f:
            f.write(json.dumps({k: v for k, v in entry.items() if k != "by_source"}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print("STAGE7_CTRL " + json.dumps({k: v for k, v in entry.items() if k != "by_source"}), flush=True)
        done.append(name)
        W.restore(model, base_cache, touched)
        del touched
        torch.cuda.empty_cache()

    print("STAGE7_CTRL_ALL_DONE n_controls=" + str(len(done)) + " arms=" + ",".join(done), flush=True)


if __name__ == "__main__":
    main()