#!/usr/bin/env python3
"""Comprehensive unit tests for ./phase9/scripts/wsp_patch.py (Schema v2.0).

Run with:
  python3 -m unittest discover -s ./phase9/tests -v
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

WSP_PATH = Path(__file__).resolve().parents[1] / "scripts" / "wsp_patch.py"
PY = sys.executable

HID = 32
LAYERS = 2
VOCAB = 64

BASE_CFG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "max_position_embeddings": 2048,
    "rope_theta": 10000.0,
    "rope_scaling": None,
    "vocab_size": VOCAB,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "hidden_size": HID,
    "intermediate_size": HID * 2,
    "num_hidden_layers": LAYERS,
    "num_loops": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
}

BASE_TOK_CFG = {
    "chat_template": "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}",
    "bos_token": "<s>",
    "eos_token": "</s>",
}

BASE_TOK_JSON = json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0}}})


def _read_all_streaming(path: Path) -> dict[str, torch.Tensor]:
    """Read tensors from a file or sharded/single directory using safe_open only."""
    if path.is_file():
        with safe_open(str(path), framework="pt", device="cpu") as f:
            return {k: f.get_tensor(k) for k in f.keys()}
    idx = path / "model.safetensors.index.json"
    if idx.exists():
        wmap = json.loads(idx.read_text())["weight_map"]
        out: dict[str, torch.Tensor] = {}
        for shard in sorted(set(wmap.values())):
            with safe_open(str(path / shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    out[k] = f.get_tensor(k)
        return out
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k) for k in f.keys()}


def _reconstruct_patch_deltas(patch_path: Path) -> dict[str, torch.Tensor]:
    sd = _read_all_streaming(patch_path)
    deltas: dict[str, torch.Tensor] = {}
    for k in sd:
        if k.endswith("::full"):
            deltas[k[:-6]] = sd[k].float()
        elif k.endswith("::US"):
            base_k = k[:-4]
            deltas[base_k] = sd[k].float() @ sd[f"{base_k}::Vh"].float()
    return deltas


def _reconstruct_lora_deltas(lora_dir: Path) -> dict[str, torch.Tensor]:
    cfg = json.loads((lora_dir / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = _read_all_streaming(lora_dir / "adapter_model.safetensors")
    deltas: dict[str, torch.Tensor] = {}
    for k in sd:
        if k.endswith(".lora_A.weight"):
            prefix = k[: -len(".lora_A.weight")]
            assert prefix.startswith("base_model.model."), f"Unexpected LoRA key: {k}"
            weight_key = prefix[len("base_model.model.") :] + ".weight"
            A = sd[k].float()
            B = sd[f"{prefix}.lora_B.weight"].float()
            deltas[weight_key] = (B @ A) * scale
    return deltas


def _build_sd(seed: int = 3407) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    sd: dict[str, torch.Tensor] = {}
    for L in range(LAYERS):
        sd[f"model.layers.{L}.self_attn.q_proj.weight"] = torch.randn((HID, HID), generator=g, dtype=torch.float32)
        sd[f"model.layers.{L}.self_attn.k_proj.weight"] = torch.randn((HID // 2, HID), generator=g, dtype=torch.float32)
        sd[f"model.layers.{L}.self_attn.v_proj.weight"] = torch.randn((HID // 2, HID), generator=g, dtype=torch.float32)
        sd[f"model.layers.{L}.self_attn.o_proj.weight"] = torch.randn((HID, HID), generator=g, dtype=torch.float32)
        sd[f"model.layers.{L}.mlp.gate_proj.weight"] = torch.randn((HID * 2, HID), generator=g, dtype=torch.float32)
        sd[f"model.layers.{L}.mlp.up_proj.weight"] = torch.randn((HID * 2, HID), generator=g, dtype=torch.float32)
        sd[f"model.layers.{L}.mlp.down_proj.weight"] = torch.randn((HID, HID * 2), generator=g, dtype=torch.float32)
        sd[f"model.layers.{L}.input_layernorm.weight"] = torch.randn((HID,), generator=g, dtype=torch.float32)
    sd["model.embed_tokens.weight"] = torch.randn((VOCAB, HID), generator=g, dtype=torch.float32)
    sd["lm_head.weight"] = torch.randn((VOCAB, HID), generator=g, dtype=torch.float32)
    return sd


def _write_checkpoint(
    d: Path,
    sd: dict[str, torch.Tensor],
    cfg: dict | None = None,
    tok_cfg: dict | None = None,
    tok_json: str | None = None,
    sharded: bool = False,
) -> None:
    d.mkdir(parents=True, exist_ok=True)
    if sharded:
        keys = sorted(sd.keys())
        mid = len(keys) // 2
        s1 = {k: sd[k].contiguous() for k in keys[:mid]}
        s2 = {k: sd[k].contiguous() for k in keys[mid:]}
        save_file(s1, str(d / "model-00001-of-00002.safetensors"))
        save_file(s2, str(d / "model-00002-of-00002.safetensors"))
        wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
        idx = {"metadata": {"total_size": 0}, "weight_map": wmap}
        (d / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))
    else:
        save_file({k: v.contiguous() for k, v in sd.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps(cfg if cfg is not None else BASE_CFG, indent=2))
    if tok_cfg is not None:
        (d / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2))
    if tok_json is not None:
        (d / "tokenizer.json").write_text(tok_json)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([PY, str(WSP_PATH), *args], capture_output=True, text=True)


class TestWspPatchV2(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="wsp_v2_test_"))
        self.base_sd = _build_sd(3407)
        g = torch.Generator().manual_seed(999)
        self.near_sd = {
            k: v + 0.02 * torch.randn(v.shape, generator=g, dtype=torch.float32)
            for k, v in self.base_sd.items()
        }
        # Second donor for multi-donor recipe tests
        g2 = torch.Generator().manual_seed(1234)
        self.ref2_sd = {
            k: v + 0.015 * torch.randn(v.shape, generator=g2, dtype=torch.float32)
            for k, v in self.base_sd.items()
        }
        # Small shift (<0.5%) and large shift (>5%)
        g3 = torch.Generator().manual_seed(555)
        self.tiny_sd = {
            k: v + 0.001 * torch.randn(v.shape, generator=g3, dtype=torch.float32)
            for k, v in self.base_sd.items()
        }
        self.far_sd = {k: v * 1.5 for k, v in self.base_sd.items()}

        # Default checkpoints: base sharded (2 shards), near single-file
        self.base = self.tmp / "base_sharded"
        self.near = self.tmp / "near_single"
        self.near_sharded = self.tmp / "near_sharded"
        self.ref2 = self.tmp / "ref2_single"
        self.tiny = self.tmp / "tiny_single"
        self.far = self.tmp / "far_single"
        _write_checkpoint(self.base, self.base_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON, sharded=True)
        _write_checkpoint(self.near, self.near_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON, sharded=False)
        _write_checkpoint(self.near_sharded, self.near_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON, sharded=True)
        _write_checkpoint(self.ref2, self.ref2_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON, sharded=False)
        _write_checkpoint(self.tiny, self.tiny_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON, sharded=False)
        _write_checkpoint(self.far, self.far_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON, sharded=False)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_no_load_file_used(self) -> None:
        src = WSP_PATH.read_text()
        self.assertNotIn("load_file", src, "wsp_patch.py must stream via safe_open and never call load_file")
        self.assertIn("safe_open", src)

    def test_census_regimes_bands_and_tokenizer_audit(self) -> None:
        for label, ref_dir, expected_regime in (
            ("tiny", self.tiny, "small_<0.5%"),
            ("near", self.near, "moderate_0.5_5%"),
            ("far", self.far, "large_>5%_check_basis_rotation"),
        ):
            out = self.tmp / f"cen_{label}.json"
            p = _run_cli("census", str(self.base), str(ref_dir), "--svd", "--device", "cpu", "-o", str(out))
            self.assertEqual(p.returncode, 0, msg=p.stderr)
            c = json.loads(out.read_text())
            self.assertEqual(c["schema_version"], "2.0")
            self.assertEqual(c["displacement_regime"], expected_regime)
            self.assertEqual(c["only_in_base"], [])
            self.assertEqual(c["only_in_ref"], [])
            self.assertEqual(c["shape_mismatches"], [])
            self.assertTrue(c["config_check"]["checked"])
            self.assertEqual(c["config_check"]["mismatches"], {})
            self.assertTrue(c["tokenizer_check"]["checked"])
            self.assertEqual(c["tokenizer_check"]["mismatches"], {})
            # Cumulative and disjoint energy band checks
            for key in ("mean_top1_energy", "mean_top4_energy", "mean_top8_energy",
                        "mean_top16_energy", "mean_top32_energy", "mean_top64_energy",
                        "mean_band_0_4_energy", "mean_band_4_16_energy",
                        "mean_band_16_32_energy", "mean_band_32_64_energy", "mean_band_64_plus_energy"):
                self.assertIn(key, c)
            disjoint_sum = (
                c["mean_band_0_4_energy"]
                + c["mean_band_4_16_energy"]
                + c["mean_band_16_32_energy"]
                + c["mean_band_32_64_energy"]
                + c["mean_band_64_plus_energy"]
            )
            self.assertAlmostEqual(disjoint_sum, 1.0, places=4)
            self.assertAlmostEqual(c["mean_top4_energy"], c["mean_band_0_4_energy"], places=5)
            self.assertAlmostEqual(
                c["mean_top16_energy"],
                c["mean_band_0_4_energy"] + c["mean_band_4_16_energy"],
                places=5,
            )

    def test_census_reports_missing_and_shape_mismatches(self) -> None:
        bad_sd = dict(self.near_sd)
        del bad_sd["model.layers.0.self_attn.q_proj.weight"]
        bad_sd["model.layers.0.extra_proj.weight"] = torch.randn(4, 4)
        bad_sd["model.layers.1.self_attn.q_proj.weight"] = torch.randn(HID, HID + 4)
        bad_dir = self.tmp / "bad_ref"
        _write_checkpoint(bad_dir, bad_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON)

        out = self.tmp / "cen_bad.json"
        p = _run_cli("census", str(self.base), str(bad_dir), "-o", str(out))
        self.assertEqual(p.returncode, 0, msg=p.stderr)
        c = json.loads(out.read_text())
        self.assertEqual(c["only_in_base"], ["model.layers.0.self_attn.q_proj.weight"])
        self.assertEqual(c["only_in_ref"], ["model.layers.0.extra_proj.weight"])
        self.assertEqual(
            c["shape_mismatches"],
            [{"key": "model.layers.1.self_attn.q_proj.weight", "base_shape": [HID, HID], "ref_shape": [HID, HID + 4]}],
        )

    def test_topk_plus_complement_exact_reconstruction(self) -> None:
        p_top = self.tmp / "top4.safetensors"
        p_comp = self.tmp / "comp4.safetensors"
        lora_top = self.tmp / "lora_top4"
        lora_comp = self.tmp / "lora_comp4"

        r1 = _run_cli(
            "extract", str(self.base), str(self.near),
            "--rank", "4", "--export-lora", str(lora_top), "--lora-dtype", "fp32",
            "-o", str(p_top),
        )
        self.assertEqual(r1.returncode, 0, msg=r1.stderr)
        r2 = _run_cli(
            "extract", str(self.base), str(self.near),
            "--rank", "4", "--complement", "--export-lora", str(lora_comp), "--lora-dtype", "fp32",
            "-o", str(p_comp),
        )
        self.assertEqual(r2.returncode, 0, msg=r2.stderr)

        d_top = _reconstruct_patch_deltas(p_top)
        d_comp = _reconstruct_patch_deltas(p_comp)
        d_lora_top = _reconstruct_lora_deltas(lora_top)
        d_lora_comp = _reconstruct_lora_deltas(lora_comp)

        self.assertEqual(set(d_top), set(d_comp))
        self.assertEqual(set(d_top), set(d_lora_top))
        self.assertEqual(set(d_comp), set(d_lora_comp))

        for k in d_top:
            exact = self.near_sd[k] - self.base_sd[k]
            err_sum = float((d_top[k] + d_comp[k] - exact).abs().max().item())
            err_lora_top = float((d_lora_top[k] - d_top[k]).abs().max().item())
            err_lora_comp = float((d_lora_comp[k] - d_comp[k]).abs().max().item())
            self.assertLess(err_sum, 1e-5, f"{k} top+comp err={err_sum}")
            self.assertLess(err_lora_top, 1e-5, f"{k} lora_top err={err_lora_top}")
            self.assertLess(err_lora_comp, 1e-5, f"{k} lora_comp err={err_lora_comp}")

        # Verify adapter_config.json invariants
        acfg = json.loads((lora_top / "adapter_config.json").read_text())
        self.assertEqual(acfg["peft_type"], "LORA")
        self.assertEqual(acfg["task_type"], "CAUSAL_LM")
        self.assertEqual(acfg["r"], 4)
        self.assertEqual(acfg["lora_alpha"], 4)
        self.assertEqual(acfg["bias"], "none")
        self.assertEqual(
            acfg["target_modules"],
            ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"],
        )
        self.assertTrue((lora_top / "wsp_metadata.json").exists())

    def test_disjoint_bands_sum_to_exact_delta(self) -> None:
        p0 = self.tmp / "b_0_2.safetensors"
        p1 = self.tmp / "b_2_4.safetensors"
        p2 = self.tmp / "b_4_end.safetensors"
        p2_alt = self.tmp / "b_4_open.safetensors"

        for sl, out in (("0:2", p0), ("2:4", p1), ("4:end", p2), ("4:", p2_alt)):
            r = _run_cli("extract", str(self.base), str(self.near_sharded), "--rank-slice", sl, "-o", str(out))
            self.assertEqual(r.returncode, 0, msg=r.stderr)

        d0 = _reconstruct_patch_deltas(p0)
        d1 = _reconstruct_patch_deltas(p1)
        d2 = _reconstruct_patch_deltas(p2)
        d2_alt = _reconstruct_patch_deltas(p2_alt)

        for k in d0:
            exact = self.near_sd[k] - self.base_sd[k]
            err = float((d0[k] + d1[k] + d2[k] - exact).abs().max().item())
            err_alt = float((d2[k] - d2_alt[k]).abs().max().item())
            self.assertLess(err, 1e-5, f"{k} band sum err={err}")
            self.assertLess(err_alt, 1e-6, f"{k} 4:end vs 4: err={err_alt}")

    def test_export_lora_alpha_scaling_and_energy_tau_padding(self) -> None:
        for alpha in ("0.5", "-0.5"):
            out_p = self.tmp / f"p_a{alpha}.safetensors"
            lora_d = self.tmp / f"lora_a{alpha}"
            r = _run_cli(
                "extract", str(self.base), str(self.near),
                "--rank", "6", "--alpha", alpha, "--scope", "attn", "--layers", "0",
                "--export-lora", str(lora_d), "--lora-dtype", "fp32",
                "-o", str(out_p),
            )
            self.assertEqual(r.returncode, 0, msg=r.stderr)
            dp = _reconstruct_patch_deltas(out_p)
            dl = _reconstruct_lora_deltas(lora_d)
            self.assertEqual(len(dp), 4)
            self.assertTrue(all("layers.0." in k and "self_attn" in k for k in dp))
            for k in dp:
                err = float((dl[k] - dp[k]).abs().max().item())
                self.assertLess(err, 1e-5, f"{k} alpha={alpha} err={err}")

        # Heterogeneous ranks via energy-tau -> zero-padded uniform r
        p_tau = self.tmp / "p_tau.safetensors"
        l_tau = self.tmp / "l_tau"
        r = _run_cli(
            "extract", str(self.base), str(self.near),
            "--energy-tau", "0.7", "--export-lora", str(l_tau), "--lora-dtype", "fp32",
            "-o", str(p_tau),
        )
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        dp = _reconstruct_patch_deltas(p_tau)
        dl = _reconstruct_lora_deltas(l_tau)
        for k in dp:
            err = float((dl[k] - dp[k]).abs().max().item())
            self.assertLess(err, 1e-5, f"{k} tau lora err={err}")

    def test_randctrl_orthogonality_spectrum_and_lora_export(self) -> None:
        out_p = self.tmp / "p_rc.safetensors"
        lora_d = self.tmp / "lora_rc"
        r = _run_cli(
            "extract", str(self.base), str(self.near),
            "--rank-slice", "2:6",
            "--with-randctrl", "3407,42,1337",
            "--alpha", "0.75",
            "--export-lora", str(lora_d), "--lora-dtype", "fp32",
            "-o", str(out_p),
        )
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        real_deltas = _reconstruct_patch_deltas(out_p)
        rc_deltas = {}
        for seed in (3407, 42, 1337):
            rp = self.tmp / f"p_rc_randctrl_s{seed}.safetensors"
            rl = self.tmp / f"lora_rc_randctrl_s{seed}"
            self.assertTrue(rp.exists(), f"missing {rp}")
            self.assertTrue((rl / "adapter_model.safetensors").exists(), f"missing {rl}")
            raw = _read_all_streaming(rp)
            d_rc = _reconstruct_patch_deltas(rp)
            d_rl = _reconstruct_lora_deltas(rl)
            rc_deltas[seed] = d_rc
            for k, real_d in real_deltas.items():
                # Exact Frobenius norm match
                real_fro = float(torch.linalg.norm(real_d).item())
                rc_fro = float(torch.linalg.norm(d_rc[k]).item())
                self.assertAlmostEqual(rc_fro, real_fro, places=4)
                # Exact singular spectrum match
                s_real = torch.linalg.svdvals(real_d)[:4]
                s_rc = torch.linalg.svdvals(d_rc[k])[:4]
                self.assertLess(float((s_real - s_rc).abs().max().item()), 1e-4)
                # Orthonormal Vh factor
                vh = raw[f"{k}::Vh"].float()
                eye = torch.eye(vh.shape[0])
                self.assertLess(float((vh @ vh.T - eye).abs().max().item()), 1e-5)
                # Exact LoRA export match
                self.assertLess(float((d_rl[k] - d_rc[k]).abs().max().item()), 1e-5)

        # Distinct across seeds
        k0 = "model.layers.0.self_attn.q_proj.weight"
        self.assertGreater(float((rc_deltas[3407][k0] - rc_deltas[42][k0]).abs().max().item()), 1e-3)
        self.assertGreater(float((rc_deltas[42][k0] - rc_deltas[1337][k0]).abs().max().item()), 1e-3)

    def test_cache_svd_and_compile_recipe_equivalence_and_multidonor(self) -> None:
        basis1 = self.tmp / "basis1"
        basis2 = self.tmp / "basis2"
        r1 = _run_cli("cache-svd", str(self.base), str(self.near), "--max-rank", "16", "-o", str(basis1))
        self.assertEqual(r1.returncode, 0, msg=r1.stderr)
        r2 = _run_cli("cache-svd", str(self.base), str(self.ref2), "--max-rank", "16", "-o", str(basis2))
        self.assertEqual(r2.returncode, 0, msg=r2.stderr)

        self.assertTrue((basis1 / "svd_basis.safetensors").exists())
        manifest1 = json.loads((basis1 / "manifest.json").read_text())
        self.assertEqual(manifest1["schema_version"], "2.0")
        self.assertEqual(manifest1["n_tensors"], 14)

        # Compare extract --rank-slice 0:4 --export-lora vs compile-recipe
        direct_patch = self.tmp / "direct.safetensors"
        direct_lora = self.tmp / "direct_lora"
        rd = _run_cli(
            "extract", str(self.base), str(self.near),
            "--rank-slice", "0:4", "--export-lora", str(direct_lora), "--lora-dtype", "fp32",
            "-o", str(direct_patch),
        )
        self.assertEqual(rd.returncode, 0, msg=rd.stderr)

        recipe = {
            "name": "match_direct_0_4",
            "global_alpha": 1.0,
            "band_weights": {"0:4": 1.0, "4:16": 0.0},
        }
        recipe_p = self.tmp / "recipe_match.json"
        recipe_p.write_text(json.dumps(recipe))
        comp_lora = self.tmp / "comp_lora"
        rc = _run_cli("compile-recipe", str(basis1), str(recipe_p), "--lora-dtype", "fp32", "-o", str(comp_lora))
        self.assertEqual(rc.returncode, 0, msg=rc.stderr)

        d_direct = _reconstruct_lora_deltas(direct_lora)
        d_comp = _reconstruct_lora_deltas(comp_lora)
        cfg_comp = json.loads((comp_lora / "adapter_config.json").read_text())
        self.assertEqual(cfg_comp["r"], 4)
        self.assertEqual(cfg_comp["lora_alpha"], 4)
        for k in d_direct:
            err = float((d_direct[k] - d_comp[k]).abs().max().item())
            self.assertLess(err, 1e-5, f"{k} cache+compile vs direct err={err}")

        # Weighted recipe with bands + layer + module + override
        recipe_w = {
            "name": "weighted_test",
            "global_alpha": 0.5,
            "band_weights": {"0:2": 1.0, "2:4": 0.5},
            "layer_weights": {"L0": 0.8, "L1": 0.0},
            "module_weights": {"q_proj": 1.5},
            "layer_module_overrides": {"L0.q_proj": 0.25},
        }
        rw_p = self.tmp / "recipe_w.json"
        rw_p.write_text(json.dumps(recipe_w))
        cw_lora = self.tmp / "cw_lora"
        rcw = _run_cli("compile-recipe", str(basis1), str(rw_p), "--lora-dtype", "fp32", "-o", str(cw_lora))
        self.assertEqual(rcw.returncode, 0, msg=rcw.stderr)
        dw = _reconstruct_lora_deltas(cw_lora)
        # Uniform (all_layers x target_modules) keys emitted for vLLM packed-module safety
        self.assertEqual(len(dw), 14)
        for k, t in dw.items():
            if "layers.1." in k:
                self.assertTrue(torch.equal(t, torch.zeros_like(t)), f"zeroed layer {k} must be exact zero")
        meta_cw = json.loads((cw_lora / "wsp_metadata.json").read_text())
        self.assertEqual(meta_cw["n_zero_emitted"], 7)
        # Verify exact value for L0.q_proj and L0.k_proj
        for k, mult in (
            ("model.layers.0.self_attn.q_proj.weight", 0.5 * 0.8 * 1.5 * 0.25),
            ("model.layers.0.self_attn.k_proj.weight", 0.5 * 0.8 * 1.0 * 1.0),
        ):
            U, S, Vh = torch.linalg.svd(self.near_sd[k] - self.base_sd[k], full_matrices=False)
            exp = mult * ((U[:, :2] * S[:2]) @ Vh[:2, :] + 0.5 * (U[:, 2:4] * S[2:4]) @ Vh[2:4, :])
            self.assertLess(float((dw[k] - exp).abs().max().item()), 1e-5)

        # Multi-donor recipe with QR+SVD rank compression (8 + 8 = 16 -> max_rank=12)
        md_recipe = {
            "name": "multi_donor_test",
            "max_rank": 12,
            "donors": [
                {"basis_dir": str(basis1), "weight": 0.6, "band_weights": {"0:8": 1.0}},
                {"basis_dir": str(basis2), "weight": 0.4, "band_weights": {"0:8": 1.0}},
            ],
        }
        md_p = self.tmp / "recipe_md.json"
        md_p.write_text(json.dumps(md_recipe))
        md_lora = self.tmp / "md_lora"
        rmd = _run_cli("compile-recipe", str(basis1), str(md_p), "--lora-dtype", "fp32", "-o", str(md_lora))
        self.assertEqual(rmd.returncode, 0, msg=rmd.stderr)
        cfg_md = json.loads((md_lora / "adapter_config.json").read_text())
        self.assertEqual(cfg_md["r"], 12)
        d_md = _reconstruct_lora_deltas(md_lora)
        # Check against exact truncated SVD of the combined sum
        k0 = "model.layers.0.self_attn.q_proj.weight"
        U1, S1, Vh1 = torch.linalg.svd(self.near_sd[k0] - self.base_sd[k0], full_matrices=False)
        U2, S2, Vh2 = torch.linalg.svd(self.ref2_sd[k0] - self.base_sd[k0], full_matrices=False)
        full_sum = 0.6 * (U1[:, :8] * S1[:8]) @ Vh1[:8, :] + 0.4 * (U2[:, :8] * S2[:8]) @ Vh2[:8, :]
        Uc, Sc, Vhc = torch.linalg.svd(full_sum, full_matrices=False)
        exp_c = (Uc[:, :12] * Sc[:12]) @ Vhc[:12, :]
        self.assertLess(float((d_md[k0] - exp_c).abs().max().item()), 1e-5)

    def test_fail_loud_parity_and_config_gates(self) -> None:
        # 1. Missing tensor on scoped key
        miss_sd = dict(self.near_sd)
        del miss_sd["model.layers.0.self_attn.q_proj.weight"]
        miss_dir = self.tmp / "miss_ref"
        _write_checkpoint(miss_dir, miss_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON)

        r = _run_cli("extract", str(self.base), str(miss_dir), "--rank", "4", "-o", str(self.tmp / "x.safetensors"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("only_in_base", r.stderr)

        r_ok = _run_cli(
            "extract", str(self.base), str(miss_dir),
            "--rank", "4", "--allow-partial", "-o", str(self.tmp / "x_partial.safetensors"),
        )
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stderr)
        self.assertIn("WARNING", r_ok.stderr)

        # 2. Shape mismatch on scoped key
        sh_sd = dict(self.near_sd)
        sh_sd["model.layers.0.self_attn.q_proj.weight"] = torch.randn(HID, HID + 2)
        sh_dir = self.tmp / "sh_ref"
        _write_checkpoint(sh_dir, sh_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON)

        r = _run_cli("cache-svd", str(self.base), str(sh_dir), "--max-rank", "4", "-o", str(self.tmp / "b_sh"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("shape_mismatches", r.stderr)

        # 3. Critical architectural mismatch (vocab_size / num_loops) — ALWAYS refused even with --allow-config-mismatch
        for crit_k, bad_val in (("vocab_size", VOCAB + 16), ("num_loops", 2)):
            bad_cfg = dict(BASE_CFG, **{crit_k: bad_val})
            c_dir = self.tmp / f"crit_{crit_k}"
            _write_checkpoint(c_dir, self.near_sd, bad_cfg, BASE_TOK_CFG, BASE_TOK_JSON)
            r = _run_cli(
                "extract", str(self.base), str(c_dir),
                "--rank", "4", "--allow-config-mismatch", "-o", str(self.tmp / f"xc_{crit_k}.safetensors"),
            )
            self.assertNotEqual(r.returncode, 0, f"{crit_k} must always be refused")
            self.assertIn("critical architecture mismatch", r.stderr)

        # 4. Runtime framing mismatch: rope_theta and chat_template
        rope_dir = self.tmp / "rope_ref"
        _write_checkpoint(rope_dir, self.near_sd, dict(BASE_CFG, rope_theta=1.2e8), BASE_TOK_CFG, BASE_TOK_JSON)
        r = _run_cli("extract", str(self.base), str(rope_dir), "--rank", "4", "-o", str(self.tmp / "xr.safetensors"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("rope_theta", r.stderr)
        r_ov = _run_cli(
            "extract", str(self.base), str(rope_dir),
            "--rank", "4", "--allow-config-mismatch", "-o", str(self.tmp / "xr_ok.safetensors"),
        )
        self.assertEqual(r_ov.returncode, 0, msg=r_ov.stderr)
        self.assertIn("WARNING", r_ov.stderr)
        self.assertIn("rope_theta", r_ov.stderr)

        ct_dir = self.tmp / "ct_ref"
        _write_checkpoint(
            ct_dir, self.near_sd, BASE_CFG,
            dict(BASE_TOK_CFG, chat_template="DIFFERENT TEMPLATE"), BASE_TOK_JSON,
        )
        r = _run_cli("cache-svd", str(self.base), str(ct_dir), "--max-rank", "4", "-o", str(self.tmp / "b_ct"))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("chat_template", r.stderr)
        r_ov = _run_cli(
            "cache-svd", str(self.base), str(ct_dir),
            "--max-rank", "4", "--allow-config-mismatch", "-o", str(self.tmp / "b_ct_ok"),
        )
        self.assertEqual(r_ov.returncode, 0, msg=r_ov.stderr)
        self.assertIn("WARNING", r_ov.stderr)
        self.assertIn("chat_template", r_ov.stderr)

        # 5. --complement + --with-randctrl refused
        r = _run_cli(
            "extract", str(self.base), str(self.near),
            "--rank", "4", "--complement", "--with-randctrl", "42",
            "-o", str(self.tmp / "x_bad.safetensors"),
        )
        self.assertNotEqual(r.returncode, 0)

    def test_streaming_apply_compose_sharded_and_single(self) -> None:
        p0 = self.tmp / "b0.safetensors"
        p1 = self.tmp / "b1.safetensors"
        _run_cli("extract", str(self.base), str(self.near), "--rank-slice", "0:4", "-o", str(p0))
        _run_cli("extract", str(self.base), str(self.near), "--rank-slice", "4:end", "-o", str(p1))

        # apply --alpha 0 reproduces base exactly
        a0 = self.tmp / "a0.safetensors"
        r = _run_cli("apply", str(self.base), str(p0), "--alpha", "0.0", "-o", str(a0))
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        a0_sd = _read_all_streaming(a0)
        self.assertEqual(set(a0_sd), set(self.base_sd))
        for k in self.base_sd:
            self.assertTrue(torch.equal(a0_sd[k], self.base_sd[k]))

        # compose sharded output dir preserves 2 shards + index + sidecars
        out_dir = self.tmp / "composed_sharded"
        rc = _run_cli("compose", str(self.base), str(p0), str(p1), "--op", "add", "-o", str(out_dir))
        self.assertEqual(rc.returncode, 0, msg=rc.stderr)
        self.assertTrue((out_dir / "model.safetensors.index.json").exists())
        self.assertTrue((out_dir / "model-00001-of-00002.safetensors").exists())
        self.assertTrue((out_dir / "model-00002-of-00002.safetensors").exists())
        self.assertTrue((out_dir / "config.json").exists())
        self.assertTrue((out_dir / "tokenizer_config.json").exists())
        comp_sd = _read_all_streaming(out_dir)
        self.assertEqual(set(comp_sd), set(self.base_sd))
        for k in self.base_sd:
            if "self_attn" in k or "mlp" in k:
                err = float((comp_sd[k] - self.near_sd[k]).abs().max().item())
                self.assertLess(err, 1e-5, f"{k} composed add err={err}")
            else:
                self.assertTrue(torch.equal(comp_sd[k], self.base_sd[k]))

        # compose --op ties and --op dare
        for op, extra in (("ties", ["--density", "0.5"]), ("dare", ["--drop-p", "0.2", "--seed", "3407"])):
            out_op = self.tmp / f"c_{op}.safetensors"
            rp = _run_cli("compose", str(self.base), str(p0), str(p1), "--op", op, *extra, "-o", str(out_op))
            self.assertEqual(rp.returncode, 0, msg=rp.stderr)
            op_sd = _read_all_streaming(out_op)
            self.assertEqual(set(op_sd), set(self.base_sd))

        # single-patch compose add == apply --alpha 1
        a1 = self.tmp / "a1.safetensors"
        c1 = self.tmp / "c1.safetensors"
        _run_cli("apply", str(self.base), str(p0), "--alpha", "1.0", "-o", str(a1))
        _run_cli("compose", str(self.base), str(p0), "--op", "add", "-o", str(c1))
        a1_sd = _read_all_streaming(a1)
        c1_sd = _read_all_streaming(c1)
        for k in self.base_sd:
            self.assertTrue(torch.allclose(a1_sd[k], c1_sd[k], atol=1e-6))

    def test_audit_subcommand(self) -> None:
        base_j = self.tmp / "base.jsonl"
        gen_j = self.tmp / "gen.jsonl"
        base_rows = [
            {"hit_eos": True, "hit_max_tokens": False, "is_looping": False, "prompt_len": 100, "gen_tokens": 50},
            {"hit_eos": True, "hit_max_tokens": False, "is_looping": False, "prompt_len": 100, "gen_tokens": 60},
        ]
        gen_rows = [
            {"hit_eos": True, "hit_max_tokens": False, "is_looping": False, "prompt_len": 100, "gen_tokens": 80},
            {"hit_eos": False, "hit_max_tokens": True, "is_looping": True, "prompt_len": 4000, "gen_tokens": 200},
        ]
        base_j.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n")
        gen_j.write_text("\n".join(json.dumps(r) for r in gen_rows) + "\n")
        r = _run_cli("audit", str(gen_j), "--baseline", str(base_j), "--max-ctx", "4096")
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        rep = json.loads(r.stdout)
        self.assertEqual(rep["gen"]["ctx_overruns"], 1)
        self.assertEqual(rep["gen"]["looping"], 1)
        self.assertEqual(rep["hit_max_jump_pp"], 50.0)
        self.assertEqual(rep["gen"]["median_gen_tokens"], 140.0)
        self.assertTrue(any("CTX_OVERRUN" in w for w in rep["warnings"]))
        self.assertTrue(any("TRUNCATION_SPIKE" in w for w in rep["warnings"]))

    def test_out_dtype_fp32_avoids_bf16_ulp_snapping(self) -> None:
        # Construct bf16 checkpoint pair where shift is ~0.0005 (far smaller than 1 bf16 ULP ~ 0.0078)
        g = torch.Generator().manual_seed(77)
        b_bf16 = {k: v.to(torch.bfloat16) for k, v in self.base_sd.items()}
        r_fp32 = {k: b_bf16[k].float() + 0.0005 * torch.randn(v.shape, generator=g) for k, v in b_bf16.items()}
        b_dir = self.tmp / "bf16_base"
        r_dir = self.tmp / "fp32_ref"
        _write_checkpoint(b_dir, b_bf16, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON)
        _write_checkpoint(r_dir, r_fp32, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON)

        p_comp = self.tmp / "small_comp.safetensors"
        re = _run_cli("extract", str(b_dir), str(r_dir), "--rank", "4", "--complement", "-o", str(p_comp))
        self.assertEqual(re.returncode, 0, msg=re.stderr)
        d_comp = _reconstruct_patch_deltas(p_comp)

        # Default (preserve bf16) loses nearly all of the small shift
        out_bf16 = self.tmp / "applied_bf16.safetensors"
        ra_bf = _run_cli("apply", str(b_dir), str(p_comp), "-o", str(out_bf16))
        self.assertEqual(ra_bf.returncode, 0, msg=ra_bf.stderr)
        sd_bf = _read_all_streaming(out_bf16)

        # --out-dtype fp32 preserves exact residual
        out_fp32 = self.tmp / "applied_fp32.safetensors"
        ra_f32 = _run_cli("apply", str(b_dir), str(p_comp), "--out-dtype", "fp32", "-o", str(out_fp32))
        self.assertEqual(ra_f32.returncode, 0, msg=ra_f32.stderr)
        sd_f32 = _read_all_streaming(out_fp32)

        k0 = "model.layers.0.self_attn.q_proj.weight"
        self.assertEqual(sd_bf[k0].dtype, torch.bfloat16)
        self.assertEqual(sd_f32[k0].dtype, torch.float32)
        self.assertEqual(sd_f32["model.embed_tokens.weight"].dtype, torch.float32)

        eff_bf = sd_bf[k0].float() - b_bf16[k0].float()
        eff_f32 = sd_f32[k0].float() - b_bf16[k0].float()
        true_d = d_comp[k0]
        frac_lost_bf = float(torch.linalg.norm(eff_bf - true_d) / torch.linalg.norm(true_d))
        err_f32 = float((eff_f32 - true_d).abs().max().item())
        self.assertGreater(frac_lost_bf, 0.5, f"expected bf16 ULP snapping loss, got {frac_lost_bf}")
        self.assertLess(err_f32, 1e-5, f"fp32 apply err={err_f32}")

        # compose --out-dtype fp32 also preserves exact residual
        comp_f32 = self.tmp / "composed_fp32.safetensors"
        rc = _run_cli("compose", str(b_dir), str(p_comp), "--op", "add", "--out-dtype", "fp32", "-o", str(comp_f32))
        self.assertEqual(rc.returncode, 0, msg=rc.stderr)
        sd_cf32 = _read_all_streaming(comp_f32)
        self.assertEqual(sd_cf32[k0].dtype, torch.float32)
        self.assertLess(float((sd_cf32[k0] - b_bf16[k0].float() - true_d).abs().max().item()), 1e-5)

    def test_compile_recipe_overlap_rejection_single_mod_zero_and_donor_guards(self) -> None:
        basis1 = self.tmp / "b_guard1"
        basis2 = self.tmp / "b_guard2"
        self.assertEqual(_run_cli("cache-svd", str(self.base), str(self.near), "--max-rank", "16", "-o", str(basis1)).returncode, 0)
        self.assertEqual(_run_cli("cache-svd", str(self.base), str(self.ref2), "--max-rank", "16", "-o", str(basis2)).returncode, 0)

        # 1. Overlapping band_weights (string-order trap + open-ended overlap)
        for bad_bands in ({"10:16": 1.0, "2:16": 0.3}, {"0:": 1.0, "4:8": 0.5}):
            rp = self.tmp / "bad_overlap.json"
            rp.write_text(json.dumps({"band_weights": bad_bands}))
            r = _run_cli("compile-recipe", str(basis1), str(rp), "-o", str(self.tmp / "out_ov"))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("Overlapping band_weights", r.stderr)

        # 2. Zeroing a single module inside a packed group (k_proj inside {q,k,v}_proj) still emits zero tensor
        rp_k0 = self.tmp / "zero_k.json"
        rp_k0.write_text(json.dumps({"band_weights": {"0:4": 1.0}, "layer_module_overrides": {"L0.k_proj": 0.0}}))
        out_k0 = self.tmp / "out_k0"
        rk = _run_cli("compile-recipe", str(basis1), str(rp_k0), "--lora-dtype", "fp32", "-o", str(out_k0))
        self.assertEqual(rk.returncode, 0, msg=rk.stderr)
        dk = _reconstruct_lora_deltas(out_k0)
        self.assertEqual(len(dk), 14)
        k_zero = "model.layers.0.self_attn.k_proj.weight"
        self.assertTrue(torch.equal(dk[k_zero], torch.zeros_like(dk[k_zero])))

        # 3. All-zero recipe is still refused
        rp_all0 = self.tmp / "all0.json"
        rp_all0.write_text(json.dumps({"global_alpha": 0.0}))
        r0 = _run_cli("compile-recipe", str(basis1), str(rp_all0), "-o", str(self.tmp / "out_all0"))
        self.assertNotEqual(r0.returncode, 0)
        self.assertIn("no non-zero LoRA factors", r0.stderr)

        # 4. max_rank < 1 refused
        rp_mr0 = self.tmp / "mr0.json"
        rp_mr0.write_text(json.dumps({"max_rank": 0}))
        rmr = _run_cli("compile-recipe", str(basis1), str(rp_mr0), "-o", str(self.tmp / "out_mr0"))
        self.assertNotEqual(rmr.returncode, 0)
        self.assertIn("max_rank must be >= 1", rmr.stderr)

        # 5. Mismatched donor base_config_sha256 refused
        m2_path = basis2 / "manifest.json"
        m2 = json.loads(m2_path.read_text())
        m2["config_check"]["base_config_sha256"] = "deadbeef" * 8
        m2_path.write_text(json.dumps(m2))
        rp_md = self.tmp / "md_mismatch.json"
        rp_md.write_text(json.dumps({"donors": [{"basis_dir": str(basis1)}, {"basis_dir": str(basis2)}]}))
        rmm = _run_cli("compile-recipe", str(basis1), str(rp_md), "-o", str(self.tmp / "out_md_mm"))
        self.assertNotEqual(rmm.returncode, 0)
        self.assertIn("base_config_sha256 mismatch", rmm.stderr)

    def test_apply_compose_base_config_sha_guard(self) -> None:
        patch = self.tmp / "p_sha.safetensors"
        self.assertEqual(_run_cli("extract", str(self.base), str(self.near), "--rank", "4", "-o", str(patch)).returncode, 0)
        other_base = self.tmp / "other_base"
        _write_checkpoint(other_base, self.base_sd, dict(BASE_CFG, rope_theta=50000.0), BASE_TOK_CFG, BASE_TOK_JSON)

        r_ap = _run_cli("apply", str(other_base), str(patch), "-o", str(self.tmp / "ap_mm.safetensors"))
        self.assertNotEqual(r_ap.returncode, 0)
        self.assertIn("base_config_sha256 mismatch", r_ap.stderr)
        r_ap_ok = _run_cli(
            "apply", str(other_base), str(patch), "--allow-config-mismatch",
            "-o", str(self.tmp / "ap_mm_ok.safetensors"),
        )
        self.assertEqual(r_ap_ok.returncode, 0, msg=r_ap_ok.stderr)
        self.assertIn("WARNING", r_ap_ok.stderr)

        r_co = _run_cli("compose", str(other_base), str(patch), "--op", "add", "-o", str(self.tmp / "co_mm.safetensors"))
        self.assertNotEqual(r_co.returncode, 0)
        self.assertIn("base_config_sha256 mismatch", r_co.stderr)
        r_co_ok = _run_cli(
            "compose", str(other_base), str(patch), "--op", "add", "--allow-config-mismatch",
            "-o", str(self.tmp / "co_mm_ok.safetensors"),
        )
        self.assertEqual(r_co_ok.returncode, 0, msg=r_co_ok.stderr)
        self.assertIn("WARNING", r_co_ok.stderr)

    def test_census_bias_reporting(self) -> None:
        b_sd = dict(self.base_sd)
        r_sd = dict(self.near_sd)
        b_sd["model.layers.0.self_attn.q_proj.bias"] = torch.ones((HID,), dtype=torch.float32)
        r_sd["model.layers.0.self_attn.q_proj.bias"] = torch.ones((HID,), dtype=torch.float32) * 1.1
        b_dir = self.tmp / "bias_base"
        r_dir = self.tmp / "bias_ref"
        _write_checkpoint(b_dir, b_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON)
        _write_checkpoint(r_dir, r_sd, BASE_CFG, BASE_TOK_CFG, BASE_TOK_JSON)

        out = self.tmp / "cen_bias.json"
        p = _run_cli("census", str(b_dir), str(r_dir), "-o", str(out))
        self.assertEqual(p.returncode, 0, msg=p.stderr)
        c = json.loads(out.read_text())
        self.assertAlmostEqual(c["bias_mean_rel_fro"], 0.1, places=5)
        self.assertAlmostEqual(c["bias_max_rel_fro"], 0.1, places=5)

    def test_fast_svd_helpers_192x128_and_128x192(self) -> None:
        sys.path.insert(0, str(WSP_PATH.parent))
        try:
            import wsp_patch
        finally:
            sys.path.remove(str(WSP_PATH.parent))

        g = torch.Generator().manual_seed(2026)
        for shape in ((192, 128), (128, 192)):
            # Use well-separated spectrum to check both S^2 and rank-k reconstruction
            d = torch.randn(shape, generator=g, dtype=torch.float32)
            U_ref, S_ref, Vh_ref = torch.linalg.svd(d, full_matrices=False)
            S2_fast = wsp_patch._fast_svd_s2(d)
            S2_ref = S_ref * S_ref
            rel_s2 = float(((S2_fast - S2_ref).abs() / S2_ref.clamp(min=1e-6)).max().item())
            self.assertLess(rel_s2, 1e-4, f"{shape} _fast_svd_s2 rel err={rel_s2}")

            k = 16
            Uk, Sk, Vhk, S2_all = wsp_patch._fast_topk_svd(d, k)
            self.assertEqual(tuple(Uk.shape), (shape[0], k))
            self.assertEqual(tuple(Sk.shape), (k,))
            self.assertEqual(tuple(Vhk.shape), (k, shape[1]))
            self.assertLess(float((Sk - S_ref[:k]).abs().max().item()), 1e-4)
            recon_fast = (Uk * Sk) @ Vhk
            recon_ref = (U_ref[:, :k] * S_ref[:k]) @ Vh_ref[:k, :]
            self.assertLess(float((recon_fast - recon_ref).abs().max().item()), 1e-4)
            self.assertLess(float(((S2_all - S2_ref).abs() / S2_ref.clamp(min=1e-6)).max().item()), 1e-4)

    def test_ties_kthvalue_exact_threshold(self) -> None:
        sys.path.insert(0, str(WSP_PATH.parent))
        try:
            import wsp_patch
        finally:
            sys.path.remove(str(WSP_PATH.parent))

        t1 = torch.arange(1, 11, dtype=torch.float32)
        t2 = torch.arange(1, 11, dtype=torch.float32) * 0.5
        out = wsp_patch._resolve_ties_single_key([t1, t2], density=0.4)
        # density=0.4 -> k_idx=round(0.6*10)=6 -> keeps elements >= 6 (6..10)
        for idx in range(5):
            self.assertEqual(float(out[idx].item()), 0.0)
        for idx in range(5, 10):
            expected = 0.5 * (float(t1[idx].item()) + float(t2[idx].item()))
            self.assertAlmostEqual(float(out[idx].item()), expected, places=5)


if __name__ == "__main__":
    unittest.main()
