#!/usr/bin/env python3
"""Track D verification: synthetic torch unit tests for the wsp_patch.py CLI.

Covers every subcommand and refusal path on tiny synthetic checkpoints:
  census (--svd), extract (--rank / --energy-tau / --rank-slice / --complement /
  --with-randctrl), >5% mean_rel_fro refusal, config-mismatch refusal, apply,
  compose add|ties|dare. No real model access; exits non-zero on any failure.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

WSP = "/code/wsp_patch.py"
PY = sys.executable
FAILURES = []
HID, LAYERS, VOCAB = 64, 2, 100


def run(label, args, expect_rc=0, expect_in=None):
    p = subprocess.run([PY, WSP, *args], capture_output=True, text=True)
    blob = p.stdout + p.stderr
    ok = p.returncode == expect_rc
    if ok and expect_in is not None and expect_in not in blob:
        ok = False
    print(f"  [{'PASS' if ok else 'FAIL'}] {label} (rc={p.returncode})")
    if not ok:
        FAILURES.append(label)
        print("    stdout:", p.stdout[-400:].strip())
        print("    stderr:", p.stderr[-400:].strip())
    return p


def build_sd(seed=3407):
    import torch
    torch.manual_seed(seed)
    sd = {}
    for L in range(LAYERS):
        sd[f"model.layers.{L}.self_attn.q_proj.weight"] = torch.randn(HID, HID)
        sd[f"model.layers.{L}.self_attn.k_proj.weight"] = torch.randn(HID // 8, HID)
        sd[f"model.layers.{L}.self_attn.v_proj.weight"] = torch.randn(HID // 8, HID)
        sd[f"model.layers.{L}.self_attn.o_proj.weight"] = torch.randn(HID, HID)
        sd[f"model.layers.{L}.mlp.gate_proj.weight"] = torch.randn(HID * 2, HID)
        sd[f"model.layers.{L}.mlp.up_proj.weight"] = torch.randn(HID * 2, HID)
        sd[f"model.layers.{L}.mlp.down_proj.weight"] = torch.randn(HID, HID * 2)
        sd[f"model.layers.{L}.input_layernorm.weight"] = torch.randn(HID)
    sd["model.embed_tokens.weight"] = torch.randn(VOCAB, HID)
    sd["lm_head.weight"] = torch.randn(VOCAB, HID)
    return sd


CFG = {"max_position_embeddings": 2048, "rope_theta": 10000.0, "rope_scaling": None,
       "vocab_size": VOCAB, "bos_token_id": 0, "eos_token_id": 1,
       "hidden_size": HID, "num_hidden_layers": LAYERS}


def write_model(d, sd, cfg=None):
    from safetensors.torch import save_file
    d.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps(cfg or CFG))


def main():
    import torch
    tmp = Path(tempfile.mkdtemp(prefix="trackb1_"))
    try:
        base_sd = build_sd(3407)
        torch.manual_seed(999)
        near_sd = {k: v * (1.0 + 0.005 * torch.randn_like(v)) for k, v in base_sd.items()}
        far_sd = {k: v * 3.0 for k, v in base_sd.items()}          # rel_fro ~ 2.0 > 0.05
        mismatch_cfg = dict(CFG, vocab_size=VOCAB + 50)

        base = tmp / "base"; write_model(base, base_sd)
        near = tmp / "near"; write_model(near, near_sd)
        far = tmp / "far"; write_model(far, far_sd)
        mism = tmp / "mism"; write_model(mism, near_sd, cfg=mismatch_cfg)

        print("=== WSP_PATCH.PY SYNTHETIC CLI UNIT TESTS ===")

        # --- census ---
        run("census --svd (matched pair)",
            ["census", str(base), str(near), "--svd", "-o", str(tmp / "c1.json")])
        c1 = json.loads((tmp / "c1.json").read_text())
        assert c1["config_check"]["checked"] and not c1["config_check"]["mismatches"], "config parity"
        assert c1["readiness"] in ("low<0.5%", "untested_0.5_5%"), c1["readiness"]
        print(f"  [PASS] census json parsed (mean_rel_fro={c1['mean_rel_fro']}, readiness={c1['readiness']})")

        run("census --svd (far pair -> danger readiness)",
            ["census", str(base), str(far), "--svd", "-o", str(tmp / "c2.json")])
        c2 = json.loads((tmp / "c2.json").read_text())
        assert c2["readiness"] == "danger>5%_basis_rotation_risk", c2["readiness"]
        print(f"  [PASS] far pair readiness=danger (mean_rel_fro={c2['mean_rel_fro']})")

        # --- extract: band selection modes ---
        run("extract --rank 4",
            ["extract", str(base), str(near), "--rank", "4", "-o", str(tmp / "p_r4.safetensors")])
        from safetensors.torch import load_file
        pr4 = load_file(str(tmp / "p_r4.safetensors"))
        assert any(k.endswith("::US") for k in pr4) and any(k.endswith("::Vh") for k in pr4), "US/Vh keys"
        print(f"  [PASS] extract --rank 4 wrote {len(pr4)} tensors")

        run("extract --energy-tau 0.9",
            ["extract", str(base), str(near), "--energy-tau", "0.9", "-o", str(tmp / "p_tau.safetensors")])
        run("extract --rank-slice 2:6",
            ["extract", str(base), str(near), "--rank-slice", "2:6", "-o", str(tmp / "p_sl.safetensors")])
        run("extract --rank 2 --complement",
            ["extract", str(base), str(near), "--rank", "2", "--complement", "-o", str(tmp / "p_comp.safetensors")])
        pcomp = load_file(str(tmp / "p_comp.safetensors"))
        assert any(k.endswith("::full") for k in pcomp), "complement ::full keys"
        print("  [PASS] extract --complement wrote ::full keys")

        run("extract --rank 4 --with-randctrl 3407,42",
            ["extract", str(base), str(near), "--rank", "4", "--with-randctrl", "3407,42",
             "-o", str(tmp / "p_rc.safetensors")])
        assert (tmp / "p_rc_randctrl_s3407.safetensors").exists(), "randctrl s3407"
        assert (tmp / "p_rc_randctrl_s42.safetensors").exists(), "randctrl s42"
        print("  [PASS] extract --with-randctrl wrote main + 2 control files")

        # --- refusals ---
        run("extract >5% refusal (no --force)",
            ["extract", str(base), str(far), "--rank", "4", "-o", str(tmp / "p_far.safetensors")],
            expect_rc=1, expect_in="REFUSED")
        run("extract >5% override (--force)",
            ["extract", str(base), str(far), "--rank", "4", "--force", "-o", str(tmp / "p_far_f.safetensors")])
        run("extract config-mismatch refusal",
            ["extract", str(base), str(mism), "--rank", "4", "-o", str(tmp / "p_mism.safetensors")],
            expect_rc=1, expect_in="REFUSED: config mismatch")
        run("extract config-mismatch override (--force)",
            ["extract", str(base), str(mism), "--rank", "4", "--force", "-o", str(tmp / "p_mism_f.safetensors")])
        run("extract without band flag (argparse error)",
            ["extract", str(base), str(near), "-o", str(tmp / "p_none.safetensors")],
            expect_rc=2)

        # --- apply ---
        run("apply --alpha 0 (identity)",
            ["apply", str(base), str(tmp / "p_r4.safetensors"), "--alpha", "0", "-o", str(tmp / "a0.safetensors")])
        a0 = load_file(str(tmp / "a0.safetensors"))
        assert all(torch.equal(a0[k], base_sd[k]) for k in base_sd), "alpha=0 must equal base"
        print("  [PASS] apply --alpha 0 reproduces base exactly")
        run("apply --alpha 1",
            ["apply", str(base), str(tmp / "p_r4.safetensors"), "--alpha", "1", "-o", str(tmp / "a1.safetensors")])
        a1 = load_file(str(tmp / "a1.safetensors"))
        assert not torch.equal(a1["model.layers.0.self_attn.q_proj.weight"],
                               base_sd["model.layers.0.self_attn.q_proj.weight"]), "alpha=1 must shift base"
        print("  [PASS] apply --alpha 1 shifts base weights")

        # --- compose ---
        run("extract p1 (--rank 4 seed 3407)",
            ["extract", str(base), str(near), "--rank", "4", "--seed", "3407", "-o", str(tmp / "p1.safetensors")])
        run("extract p2 (--rank 4 seed 42)",
            ["extract", str(base), str(near), "--rank", "4", "--seed", "42", "-o", str(tmp / "p2.safetensors")])
        run("compose --op add",
            ["compose", str(base), str(tmp / "p1.safetensors"), str(tmp / "p2.safetensors"),
             "--op", "add", "-o", str(tmp / "c_add.safetensors")])
        run("compose --op ties",
            ["compose", str(base), str(tmp / "p1.safetensors"), str(tmp / "p2.safetensors"),
             "--op", "ties", "--density", "0.5", "-o", str(tmp / "c_ties.safetensors")])
        run("compose --op dare",
            ["compose", str(base), str(tmp / "p1.safetensors"), str(tmp / "p2.safetensors"),
             "--op", "dare", "--drop-p", "0.2", "--seed", "3407", "-o", str(tmp / "c_dare.safetensors")])
        for f in ("c_add.safetensors", "c_ties.safetensors", "c_dare.safetensors"):
            sd = load_file(str(tmp / f))
            assert set(sd) == set(base_sd), f"{f} key set preserved"
        print("  [PASS] compose add|ties|dare all preserve base key set")

        # equivalence: compose(single patch, add) == apply(alpha 1)
        run("compose --op add (single patch)",
            ["compose", str(base), str(tmp / "p1.safetensors"), "--op", "add", "-o", str(tmp / "c_add1.safetensors")])
        c_add1 = load_file(str(tmp / "c_add1.safetensors"))
        k0 = "model.layers.0.self_attn.q_proj.weight"
        assert torch.allclose(c_add1[k0], a1[k0], rtol=1e-5, atol=1e-6), "compose-add == apply-alpha1"
        print("  [PASS] compose single-patch add == apply --alpha 1")

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if FAILURES:
        print(f"\n*** UNIT TESTS: FAIL ({len(FAILURES)}) -> {FAILURES}")
        sys.exit(1)
    print("\n*** UNIT TESTS: PASS (all subcommands + refusals) ***")


if __name__ == "__main__":
    main()