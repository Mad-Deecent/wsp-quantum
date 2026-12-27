"""Seed cartridge recipe for OpenEvolve Multi-LoRA Distillery (WSP Phase 2).

Target base model: DeepSeek-R1-Distill-Qwen-1.5B (28 layers: L0..L27).
Modules per layer:
  - attn: q_proj, k_proj, v_proj, o_proj
  - mlp:  gate_proj, up_proj, down_proj

Pre-cached top-64 SVD donor bases (each rank <= 64, compiled to one PEFT LoRA
via `scripts/wsp_patch.py compile-recipe`):
  1. Nemotron   (`r1distill_15b_to_nemotron_r64`): strong STEM reasoning, verbose;
     high global alpha breaks HumanEval / JSON-ToolCall formatting.
  2. DLER       (`r1distill_15b_to_dler_r64`): length-penalized RL; preserves OOD
     formatting and cuts <think> bloat.
  3. DeepScaleR (`r1distill_15b_to_deepscaler_r64`): math RL donor whose signal
     lives in wider 0:8 / 0:16 spectral bands rather than 0:2.

Mutation levers available in the `wsp_patch.py compile-recipe` JSON schema:
  - `global_alpha`: overall scalar multiplier (keep within [-3.0, 3.0]).
  - `max_rank`: final QR+SVD-compressed LoRA rank (1 <= max_rank <= 64).
  - Per donor:
      * `weight`: donor multiplier in [-3.0, 3.0] (negative weights invert).
      * `band_weights`: disjoint spectral slices over [0, 64), e.g.
        {"0:2": 1.2, "2:8": 0.4, "8:16": 0.0, "16:32": 0.0, "32:64": 0.0}.
      * `layer_weights`: dict mapping "L0".."L27" (or "0".."27") to scalars.
      * `module_weights`: dict mapping proj names ("q_proj", "k_proj", "v_proj",
        "o_proj", "gate_proj", "up_proj", "down_proj") to scalars.
      * `layer_module_overrides`: optional fine-grained "L12.down_proj": 0.5.
      * `default_layer_weight`, `default_module_weight`: fallback scalars.
"""
from __future__ import annotations

import json
import os

BASES_ROOT = os.environ.get("WSP_BASES_ROOT", "./work/bases")
NEMOTRON_BASIS = f"{BASES_ROOT}/r1distill_15b_to_nemotron_r64"
DLER_BASIS = f"{BASES_ROOT}/r1distill_15b_to_dler_r64"
DEEPSCALER_BASIS = f"{BASES_ROOT}/r1distill_15b_to_deepscaler_r64"

NUM_LAYERS = 28
ATTN_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")


def layer_depth_weights(
    early: float = 1.0,
    middle: float = 1.0,
    late: float = 1.0,
    early_end: int = 9,
    mid_end: int = 20,
) -> dict[str, float]:
    """Assign multipliers to early (L0..L8), middle (L9..L19), and late (L20..L27) layers."""
    out: dict[str, float] = {}
    for i in range(NUM_LAYERS):
        if i < early_end:
            out[f"L{i}"] = float(early)
        elif i < mid_end:
            out[f"L{i}"] = float(middle)
        else:
            out[f"L{i}"] = float(late)
    return out


def module_class_weights(attn: float = 1.0, mlp: float = 1.0) -> dict[str, float]:
    """Assign separate multipliers to attention vs MLP projection modules."""
    out: dict[str, float] = {m: float(attn) for m in ATTN_MODULES}
    out.update({m: float(mlp) for m in MLP_MODULES})
    return out


def smooth_depth_ramp(start: float, end: float, lo: int = 0, hi: int = NUM_LAYERS - 1) -> dict[str, float]:
    """Linearly interpolate layer multipliers between layer indices `lo` and `hi`."""
    span = max(hi - lo, 1)
    out: dict[str, float] = {}
    for i in range(NUM_LAYERS):
        if i <= lo:
            val = start
        elif i >= hi:
            val = end
        else:
            val = start + (end - start) * ((i - lo) / span)
        out[f"L{i}"] = round(float(val), 4)
    return out


# EVOLVE-BLOCK-START
def build_recipe() -> dict:
    """Return a `wsp_patch.py compile-recipe` JSON dict over the 3 SVD donors.

    Seeded with the wsp-quantum human-designed baseline:
      - Nemotron:   weight=1.5, band 0:2 = 1.0
      - DLER:       weight=1.0, band 0:2 = 1.0
      - DeepScaleR: weight=0.0, band 0:8 = 1.0 (disabled in seed)
    """
    return {
        "name": "wsp_quantum_seed_compose_r2",
        "global_alpha": 1.0,
        "max_rank": 64,
        "donors": [
            {
                "basis_dir": NEMOTRON_BASIS,
                "weight": 1.5,
                "band_weights": {
                    "0:2": 1.0,
                },
                "layer_weights": layer_depth_weights(early=1.0, middle=1.0, late=1.0),
                "module_weights": module_class_weights(attn=1.0, mlp=1.0),
            },
            {
                "basis_dir": DLER_BASIS,
                "weight": 1.0,
                "band_weights": {
                    "0:2": 1.0,
                },
                "layer_weights": layer_depth_weights(early=1.0, middle=1.0, late=1.0),
                "module_weights": module_class_weights(attn=1.0, mlp=1.0),
            },
            {
                "basis_dir": DEEPSCALER_BASIS,
                "weight": 0.0,
                "band_weights": {
                    "0:8": 1.0,
                },
                "layer_weights": layer_depth_weights(early=1.0, middle=1.0, late=1.0),
                "module_weights": module_class_weights(attn=1.0, mlp=1.0),
            },
        ],
    }
# EVOLVE-BLOCK-END


if __name__ == "__main__":
    print(json.dumps(build_recipe(), indent=2))
