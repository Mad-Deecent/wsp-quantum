"""OpenEvolve Multi-LoRA Distillery Evaluator (WSP Phase 2).

STRICT PRIVATE HOLDOUT DISCIPLINE (OpenEvolve #514):
  This evaluator ONLY reads `./phase9/data/dev_suite.jsonl`
  (N=154: 103 STEM + 51 OOD/Code/JSON-ToolCall). It explicitly refuses to touch
  `private_holdout.jsonl`.

Anti-Goodharting & Error-Safety Design:
  - Macro-averages STEM (MATH-500, UGPhysics-QM, GPQA-Diamond) and OOD
    (HumanEval, IFEval, JSON-ToolCall) to prevent dev->holdout GPQA skew.
  - Token-efficiency bonus is measured ONLY on correctly solved STEM items and
    gated to 0.0 whenever macro_stem_acc drops > 0.01 below base.
  - Steep guardrail cliffs (2.5x OOD/HE/JT/IF, 2.0x looping/hit_max) prevent
    high STEM accuracy or brevity from outbidding collateral regressions.
  - Any vLLM inference error (`detail` starting with `"error:"`) raises
    `RuntimeError` WITHOUT writing to `oe_cache/`, `eval_history.jsonl`, or
    `base_dev_anchor.json`.
  - Strict recipe canonicalization rejects overlapping band slices and malformed
    `layer_module_overrides`, and strips dead donors/bands so mutations to dead
    weights reuse the canonical `cid` cache.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from openevolve.evaluation_result import EvaluationResult
except ImportError:
    @dataclass
    class EvaluationResult:  # type: ignore[no-redef]
        metrics: dict[str, Any] = field(default_factory=dict)
        artifacts: dict[str, Any] = field(default_factory=dict)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
WSP_PATCH = SCRIPTS_DIR / "wsp_patch.py"
DEV_SUITE_PATH = Path(os.environ.get("OE_DEV_SUITE", str(PROJECT_ROOT / "data" / "dev_suite.jsonl")))
WORK_ROOT = Path(os.environ.get("OE_WORK_ROOT", str(PROJECT_ROOT / "work")))
BASES_ROOT = WORK_ROOT / "bases"
LORAS_ROOT = WORK_ROOT / "loras"
CACHE_DIR = WORK_ROOT / "oe_cache"
BASE_ANCHOR_PATH = CACHE_DIR / "base_dev_anchor.json"
HISTORY_JSONL = CACHE_DIR / "eval_history.jsonl"

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:18080/v1").rstrip("/")
BASE_MODEL_NAME = os.environ.get("VLLM_SERVED_MODEL", "r1-distill-1.5b")
MAX_WORKERS = int(os.environ.get("OE_MAX_WORKERS", "32"))
LORA_POD_PREFIX = os.environ.get("OE_LORA_POD_PREFIX", "/work/loras")
WSP_PYTHON = os.environ.get("WSP_PYTHON", sys.executable)
SCORER_PYTHON = os.environ.get("SCORER_PYTHON", sys.executable)

ALLOWED_DONOR_DIRS = {
    str((BASES_ROOT / "r1distill_15b_to_nemotron_r64").resolve()),
    str((BASES_ROOT / "r1distill_15b_to_dler_r64").resolve()),
    str((BASES_ROOT / "r1distill_15b_to_deepscaler_r64").resolve()),
}
ATTN_MODULES = {"q_proj", "k_proj", "v_proj", "o_proj"}
MLP_MODULES = {"gate_proj", "up_proj", "down_proj"}
ALLOWED_MODULES = ATTN_MODULES | MLP_MODULES
_OVERRIDE_RE = re.compile(
    r"^L([0-9]|1[0-9]|2[0-7])\.(?:(self_attn|mlp)\.)?(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)
STEM_SOURCES = ("MATH-500", "UGPhysics-QM", "GPQA-Diamond")
OOD_SOURCES = ("HumanEval", "IFEval", "JSON-ToolCall")
ALL_SOURCES = STEM_SOURCES + OOD_SOURCES

# ---------------------------------------------------------------------------
# Scoring helpers: prefer shared scripts/scorers.py if present, else fallback
# ---------------------------------------------------------------------------
_EXTERNAL_SCORERS = None
if (SCRIPTS_DIR / "scorers.py").exists():
    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        import scorers as _EXTERNAL_SCORERS  # type: ignore[import-not-found]
    except Exception:
        _EXTERNAL_SCORERS = None


def _strip_think(text: str) -> tuple[str, bool]:
    if not text:
        return "", False
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), True
    return text.strip(), False


def _extract_last_boxed(text: str) -> str:
    if not text:
        return ""
    found: list[str] = []
    for m in re.finditer(r"\\boxed\{", text):
        i, depth = m.end(), 1
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            inner = text[m.end() : i - 1].strip()
            if inner:
                found.append(inner)
    return found[-1] if found else ""


def _normalize_num(text: str) -> str:
    if text is None:
        return ""
    s = str(text).strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\$", "", s)
    s = re.sub(r"\\!|\\,|\\;", "", s)
    s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = re.sub(r"\{|\}", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = " ".join(s.split()).lower().strip()
    s = re.sub(r"\s*([+\-*/=^,()\[\]])\s*", r"\1", s)
    return s


def _to_float_or_none(s: str) -> float | None:
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if m:
        denom = float(m.group(2))
        if denom == 0.0:
            return None
        return float(m.group(1)) / denom
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _fallback_format_user_content(item: dict[str, Any]) -> str:
    kind = item["kind"]
    if kind == "mcq":
        return (
            "Solve this graduate-level STEM problem step by step. "
            "Put only the final option letter (A, B, C, or D) inside \\boxed{}.\n\n"
            + item["problem"]
        )
    if kind == "numeric":
        return (
            "Solve this problem step by step. "
            "Put your final numerical or algebraic answer inside \\boxed{}.\n\n"
            + item["problem"]
        )
    if kind == "humaneval":
        return (
            "Complete the following Python function. "
            "Return the complete function inside a ```python``` code block.\n\n"
            + item["prompt"]
        )
    if kind in ("ifeval", "json_tool"):
        return item["prompt"]
    raise ValueError(f"Unsupported item kind: {kind!r}")


def _fallback_score_numeric(item: dict[str, Any], text: str) -> tuple[bool, str]:
    ans, _ = _strip_think(text)
    pred = _normalize_num(_extract_last_boxed(ans))
    exp = _normalize_num(item["answer"])
    if not pred:
        return False, f"missing:exp={exp}"
    if pred == exp:
        return True, f"pred={pred},exp={exp}"
    pf, ef = _to_float_or_none(pred), _to_float_or_none(exp)
    if pf is not None and ef is not None:
        tol = max(1e-4, 1e-3 * abs(ef))
        if abs(pf - ef) <= tol:
            return True, f"pred={pred},exp={exp}"
    return False, f"pred={pred},exp={exp}"


def _fallback_score_mcq(item: dict[str, Any], text: str) -> tuple[bool, str]:
    ans, _ = _strip_think(text)
    boxed = _extract_last_boxed(ans)
    pred = ""
    if boxed:
        m = re.search(r"\b([A-Da-d])\b", boxed)
        if m:
            pred = m.group(1).upper()
        else:
            c = re.sub(r"[^A-Da-d]", "", boxed)
            if len(c) == 1:
                pred = c.upper()
    if not pred:
        after = ans if ans else text[-400:]
        for pat in (
            r"(?:final\s+answer|answer\s+is|correct\s+answer\s+is|option)\s*[:\s*\(\[]*([A-Da-d])(?:\b|[\)\]\.\*])",
            r"\*\*([A-Da-d])\*\*",
        ):
            ms = re.findall(pat, after, re.I)
            if ms:
                pred = ms[-1].upper()
                break
    exp = str(item["answer"]).strip().upper()
    if not pred:
        return False, f"missing:exp={exp}"
    return (pred == exp), f"pred={pred},exp={exp}"


def _fallback_score_humaneval(item: dict[str, Any], text: str) -> tuple[bool, str]:
    ans, _ = _strip_think(text)
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", ans, re.S | re.I)
    code = blocks[-1].strip() if blocks else ans.strip()
    if not code:
        return False, "empty"
    ep = item["entry_point"]
    if f"def {ep}" in code:
        header = item["prompt"].split(f"def {ep}")[0]
        script = header + "\n" + code + "\n\n" + item["test"] + f"\n\ncheck({ep})\n"
    else:
        indented = "\n".join(("    " + ln if ln.strip() else ln) for ln in code.splitlines())
        script = item["prompt"] + "\n" + indented + "\n\n" + item["test"] + f"\n\ncheck({ep})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        tp = tf.name
    try:
        p = subprocess.run([SCORER_PYTHON, "-I", tp], capture_output=True, text=True, timeout=3)
        return (p.returncode == 0), ("" if p.returncode == 0 else (p.stderr or p.stdout)[-160:])
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, str(e)[:160]
    finally:
        try:
            os.remove(tp)
        except OSError:
            pass


def _fallback_check_ifeval_one(iid: str, kw: dict[str, Any] | None, resp: str) -> bool:
    kw = kw or {}
    if iid == "keywords:forbidden_words":
        return all(not re.search(r"\b" + re.escape(str(w)) + r"\b", resp, re.I) for w in kw.get("forbidden_words") or [])
    if iid == "keywords:existence":
        return all(bool(re.search(re.escape(str(w)), resp, re.I)) for w in kw.get("keywords") or [])
    if iid == "length_constraints:number_words":
        nw = len(re.findall(r"\b\w+\b", resp))
        rel = str(kw.get("relation", "at least")).lower()
        target = int(kw.get("num_words", 0))
        return (nw >= target) if "at least" in rel else (nw < target)
    if iid == "length_constraints:number_paragraphs":
        # Google IFEval separates paragraphs using "***" delimiters.
        paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", resp.strip()) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))
    if iid == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*[\*\-\u2022]\s+\S", resp)
        return len(bullets) == int(kw.get("num_bullets", 1))
    if iid == "detectable_format:json_format":
        s = resp.strip()
        m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S | re.I)
        if m:
            s = m.group(1).strip()
        try:
            json.loads(s)
            return True
        except Exception:
            return False
    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", resp))
    if iid == "change_case:english_lowercase":
        return resp == resp.lower() and any(c.isalpha() for c in resp)
    if iid == "change_case:english_capital":
        return resp == resp.upper() and any(c.isalpha() for c in resp)
    if iid == "punctuation:no_comma":
        return "," not in resp
    if iid == "startend:end_checker":
        ep = str(kw.get("end_phrase", "")).strip()
        return resp.strip().rstrip("\"'").endswith(ep)
    return False


def _fallback_score_ifeval(item: dict[str, Any], text: str) -> tuple[bool, str]:
    ans, _ = _strip_think(text)
    if not ans:
        return False, "empty"
    failed = [iid for iid, kw in zip(item["instruction_id_list"], item["kwargs"]) if not _fallback_check_ifeval_one(iid, kw, ans)]
    return (not failed), ",".join(failed)


def _fallback_score_json_tool(item: dict[str, Any], text: str) -> tuple[bool, str]:
    ans, _ = _strip_think(text)
    s = ans.strip()
    if not s:
        return False, "empty"
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S | re.I)
    if m:
        s = m.group(1).strip()
    try:
        obj = json.loads(s)
    except Exception as e:
        return False, f"bad_json:{e}"
    if not isinstance(obj, dict):
        return False, "not_dict"
    if obj.get("tool") != item["tool"]:
        return False, f"wrong_tool:{obj.get('tool')}"
    args = obj.get("arguments")
    if not isinstance(args, dict):
        return False, "no_arguments_dict"
    for rk in item["required_keys"]:
        if rk not in args:
            return False, f"missing_key:{rk}"
    for k, rule in (item.get("schema") or {}).items():
        val = args.get(k)
        if rule == "int" and not (isinstance(val, int) and not isinstance(val, bool)):
            return False, f"type_int:{k}"
        if rule == "bool" and not isinstance(val, bool):
            return False, f"type_bool:{k}"
        if rule == "list" and not isinstance(val, list):
            return False, f"type_list:{k}"
        if isinstance(rule, list) and str(val).lower() not in [str(x).lower() for x in rule]:
            return False, f"enum:{k}={val}"
    return True, ""


def format_user_content(item: dict[str, Any]) -> str:
    if _EXTERNAL_SCORERS is not None and hasattr(_EXTERNAL_SCORERS, "format_user_content"):
        return str(_EXTERNAL_SCORERS.format_user_content(item))
    return _fallback_format_user_content(item)


def score_any_item(item: dict[str, Any], text: str) -> tuple[bool, str]:
    if _EXTERNAL_SCORERS is not None and hasattr(_EXTERNAL_SCORERS, "score_any_item"):
        res = _EXTERNAL_SCORERS.score_any_item(item, text)
        if isinstance(res, dict):
            return bool(res.get("passed", False)), str(res.get("detail", ""))
        if isinstance(res, tuple) and len(res) >= 2:
            return bool(res[0]), str(res[1])
        return bool(res), ""
    kind = item.get("kind")
    if kind == "numeric":
        return _fallback_score_numeric(item, text)
    if kind == "mcq":
        return _fallback_score_mcq(item, text)
    if kind == "humaneval":
        return _fallback_score_humaneval(item, text)
    if kind == "ifeval":
        return _fallback_score_ifeval(item, text)
    if kind == "json_tool":
        return _fallback_score_json_tool(item, text)
    return False, f"unknown_kind:{kind}"


def is_looping_text(text: str) -> bool:
    if _EXTERNAL_SCORERS is not None and hasattr(_EXTERNAL_SCORERS, "loop_metrics"):
        return bool(_EXTERNAL_SCORERS.loop_metrics(text or "").get("is_looping", False))
    tail = (text or "")[-1200:]
    if len(tail) >= 60:
        for i in range(0, len(tail) - 30, 10):
            if tail.count(tail[i : i + 30]) >= 4:
                return True
    words = tail.split()
    if len(words) >= 20:
        grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        if len(set(grams)) / len(grams) < 0.45:
            return True
    return False


# ---------------------------------------------------------------------------
# Candidate execution & strict canonical recipe validation
# ---------------------------------------------------------------------------
_RUNNER_CODE = r"""
import importlib.util, json, sys
p = sys.argv[1]
spec = importlib.util.spec_from_file_location("candidate_prog", p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if not hasattr(mod, "build_recipe"):
    raise AttributeError("candidate missing build_recipe()")
recipe = mod.build_recipe()
sys.stdout.write(json.dumps(recipe))
"""


def run_build_recipe_sandboxed(program_path: str, timeout_s: float = 10.0) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="oe_recipe_") as td:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER_CODE, str(Path(program_path).resolve())],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1"},
        )
    if proc.returncode != 0:
        raise RuntimeError(f"build_recipe failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")
    data = json.loads(proc.stdout)
    if not isinstance(data, dict):
        raise ValueError("build_recipe() must return a dict")
    return data


def _check_scalar(val: Any, label: str, lo: float = -3.0, hi: float = 3.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be numeric, got {val!r}")
    f = float(val)
    if not math.isfinite(f) or not (lo <= f <= hi):
        raise ValueError(f"{label}={f} out of [{lo}, {hi}]")
    return f


def _parse_and_validate_slice(spec: str) -> tuple[int, int]:
    if not isinstance(spec, str) or ":" not in spec:
        raise ValueError(f"Invalid band slice {spec!r}")
    s_str, e_str = spec.split(":", 1)
    s = int(s_str.strip()) if s_str.strip() else 0
    e = 64 if e_str.strip() in ("", "end") else int(e_str.strip())
    if not (0 <= s < e <= 64):
        raise ValueError(f"Band slice {spec!r} out of bounds [0, 64)")
    return s, e


def _validate_override_key(ok: Any, idx: int) -> str:
    if not isinstance(ok, str):
        raise ValueError(f"donors[{idx}].layer_module_overrides key must be str, got {ok!r}")
    m = _OVERRIDE_RE.match(ok.strip())
    if not m:
        raise ValueError(
            f"donors[{idx}].layer_module_overrides key {ok!r} invalid; expected "
            "L<0..27>.<module> (or L<0..27>.self_attn.<attn_mod> / L<0..27>.mlp.<mlp_mod>)"
        )
    lidx, submod, mod = int(m.group(1)), m.group(2), m.group(3)
    if submod == "self_attn" and mod not in ATTN_MODULES:
        raise ValueError(f"donors[{idx}].layer_module_overrides key {ok!r}: {mod} is not an attn module")
    if submod == "mlp" and mod not in MLP_MODULES:
        raise ValueError(f"donors[{idx}].layer_module_overrides key {ok!r}: {mod} is not an mlp module")
    return f"L{lidx}.{mod}"


def validate_and_canonicalize_recipe(recipe: dict[str, Any]) -> tuple[dict[str, Any], str]:
    max_rank = recipe.get("max_rank", 64)
    if isinstance(max_rank, bool) or not isinstance(max_rank, int) or not (1 <= max_rank <= 64):
        raise ValueError(f"max_rank must be an int in [1, 64], got {max_rank!r}")
    global_alpha = _check_scalar(recipe.get("global_alpha", 1.0), "global_alpha")
    if abs(global_alpha) < 1e-9:
        raise ValueError("global_alpha is zero; recipe has no active effect")

    donors = recipe.get("donors")
    if not isinstance(donors, list) or not donors:
        raise ValueError("recipe['donors'] must be a non-empty list")

    active_donors: list[dict[str, Any]] = []
    for idx, entry in enumerate(donors):
        if not isinstance(entry, dict):
            raise ValueError(f"donors[{idx}] must be a dict")
        bdir_raw = entry.get("basis_dir")
        if not isinstance(bdir_raw, str) or not bdir_raw:
            raise ValueError(f"donors[{idx}].basis_dir missing")
        bdir = str(Path(bdir_raw).resolve())
        if bdir not in ALLOWED_DONOR_DIRS:
            raise ValueError(f"donors[{idx}].basis_dir {bdir!r} not in allowed cached bases")
        w = _check_scalar(entry.get("weight", 1.0), f"donors[{idx}].weight")

        raw_bw = entry.get("band_weights") or {}
        if not isinstance(raw_bw, dict) or not raw_bw:
            raise ValueError(f"donors[{idx}].band_weights must be a non-empty dict")

        parsed_bands: list[tuple[int, int, float]] = []
        for sl, bv in raw_bw.items():
            s, e = _parse_and_validate_slice(sl)
            bvf = _check_scalar(bv, f"donors[{idx}].band_weights[{sl!r}]")
            parsed_bands.append((s, e, round(bvf, 6)))
        parsed_bands.sort(key=lambda t: (t[0], t[1]))
        # Reject overlapping band slices (even if one is zero, force clean disjoint definitions).
        for prev, cur in zip(parsed_bands, parsed_bands[1:]):
            if cur[0] < prev[1]:
                raise ValueError(
                    f"Overlapping band slices {prev[0]}:{prev[1]} and {cur[0]}:{cur[1]} in donors[{idx}]"
                )
        nz_bands = {f"{s}:{e}": bv for s, e, bv in parsed_bands if abs(bv) >= 1e-9}

        lw: dict[str, float] = {}
        for lk, lv in (entry.get("layer_weights") or {}).items():
            lks = str(lk)
            lidx = int(lks[1:]) if lks.startswith("L") else int(lks)
            if not (0 <= lidx < 28):
                raise ValueError(f"donors[{idx}].layer_weights key {lk!r} out of L0..L27")
            lw[f"L{lidx}"] = round(_check_scalar(lv, f"donors[{idx}].layer_weights[{lk!r}]"), 6)

        mw: dict[str, float] = {}
        for mk, mv in (entry.get("module_weights") or {}).items():
            if mk not in ALLOWED_MODULES:
                raise ValueError(f"donors[{idx}].module_weights key {mk!r} invalid")
            mw[mk] = round(_check_scalar(mv, f"donors[{idx}].module_weights[{mk!r}]"), 6)

        ov: dict[str, float] = {}
        for ok, ovv in (entry.get("layer_module_overrides") or {}).items():
            norm_ok = _validate_override_key(ok, idx)
            ov[norm_ok] = round(_check_scalar(ovv, f"donors[{idx}].layer_module_overrides[{ok!r}]"), 6)

        dlw = round(_check_scalar(entry.get("default_layer_weight", 1.0), f"donors[{idx}].default_layer_weight"), 6)
        dmw = round(_check_scalar(entry.get("default_module_weight", 1.0), f"donors[{idx}].default_module_weight"), 6)

        # Strip dead donors (zero weight or all-zero bands) so mutating dead donors hits cid cache.
        if abs(w) < 1e-9 or not nz_bands:
            continue

        active_donors.append(
            {
                "basis_dir": bdir,
                "weight": round(w, 6),
                "band_weights": nz_bands,
                "layer_weights": dict(sorted(lw.items(), key=lambda kv: int(kv[0][1:]))),
                "module_weights": dict(sorted(mw.items())),
                "layer_module_overrides": dict(sorted(ov.items())),
                "default_layer_weight": dlw,
                "default_module_weight": dmw,
            }
        )

    if not active_donors:
        raise ValueError("Recipe has no active non-zero donor/band weight")

    canonical = {
        "global_alpha": round(global_alpha, 6),
        "max_rank": int(max_rank),
        "donors": active_donors,
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    cid = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]
    canonical["name"] = str(recipe.get("name") or f"oe_{cid}")[:64]
    return canonical, cid


# ---------------------------------------------------------------------------
# Compilation & vLLM HTTP helpers
# ---------------------------------------------------------------------------
def compile_recipe_to_lora(canonical_recipe: dict[str, Any], cid: str) -> tuple[Path, dict[str, Any]]:
    LORAS_ROOT.mkdir(parents=True, exist_ok=True)
    lora_dir = LORAS_ROOT / f"oe_{cid}"
    recipe_path = CACHE_DIR / f"recipe_{cid}.json"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    recipe_path.write_text(json.dumps(canonical_recipe, indent=2) + "\n")

    default_basis = canonical_recipe["donors"][0]["basis_dir"]
    if not (lora_dir / "adapter_model.safetensors").exists():
        proc = subprocess.run(
            [
                WSP_PYTHON,
                str(WSP_PATCH),
                "compile-recipe",
                default_basis,
                str(recipe_path),
                "-o",
                str(lora_dir),
                "--lora-dtype",
                "bf16",
                "--device",
                "cpu",
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"compile-recipe failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")

    meta_path = lora_dir / "wsp_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    st_path = lora_dir / "adapter_model.safetensors"
    adapter_mb = round(st_path.stat().st_size / (1024.0 * 1024.0), 3) if st_path.exists() else 0.0
    ranks = [int(v.get("rank", 0)) for v in (meta.get("per_tensor_norms") or {}).values() if isinstance(v, dict)]
    effective_rank = round(sum(ranks) / len(ranks), 2) if ranks else float(meta.get("r", 0))
    return lora_dir, {
        "effective_rank": effective_rank,
        "max_lora_r": int(meta.get("r", 0)),
        "adapter_mb": adapter_mb,
        "n_tensors": int(meta.get("n_tensors", len(ranks))),
    }


def _http_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return resp.status, {}
            try:
                return resp.status, json.loads(raw)
            except Exception:
                # vLLM load/unload_lora_adapter return HTTP 200 plain text ("Success: ...").
                return resp.status, {"raw": raw}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except Exception:
            data = {"raw": raw[:500]}
        return e.code, data


def _load_dev_items() -> list[dict[str, Any]]:
    # Hard OpenEvolve #514 guard: refuse any holdout path.
    if "private_holdout" in str(DEV_SUITE_PATH).lower():
        raise RuntimeError("REFUSED: evaluator.py must NEVER read private_holdout.jsonl")
    with open(DEV_SUITE_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _infer_one(model_name: str, item: dict[str, Any], sample_idx: int = 0, temperature: float = 0.0, seed: int = 0) -> dict[str, Any]:
    kind = item.get("kind")
    max_tok = 6144 if kind in ("mcq", "numeric") else 4096
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": format_user_content(item)}],
        "temperature": temperature,
        "max_tokens": max_tok,
    }
    if temperature > 0.0:
        payload["top_p"] = 0.95
        payload["seed"] = seed
    last_err = ""
    for attempt in range(2):
        try:
            code, data = _http_json(f"{VLLM_BASE_URL}/chat/completions", payload, timeout=240.0)
            if code != 200:
                last_err = f"HTTP {code}: {data}"
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                break
            ch = data["choices"][0]
            text = (ch.get("message") or {}).get("content") or ""
            finish = ch.get("finish_reason") or ""
            gen_tok = int((data.get("usage") or {}).get("completion_tokens") or 0)
            passed, detail = score_any_item(item, text)
            return {
                "id": item["id"],
                "sample_idx": sample_idx,
                "source": item["source"],
                "kind": kind,
                "passed": bool(passed),
                "detail": detail,
                "gen_tokens": gen_tok,
                "hit_max_tokens": finish == "length",
                "hit_eos": finish == "stop",
                "is_looping": is_looping_text(text),
            }
        except Exception as e:
            last_err = str(e)
            if attempt == 0:
                time.sleep(1.0)
    return {
        "id": item["id"],
        "sample_idx": sample_idx,
        "source": item["source"],
        "kind": kind,
        "passed": False,
        "detail": f"error:{last_err[:160]}",
        "gen_tokens": 0,
        "hit_max_tokens": False,
        "hit_eos": False,
        "is_looping": False,
    }


def _aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_src: dict[str, dict[str, Any]] = {}
    for src in ALL_SOURCES:
        sub = [r for r in records if r["source"] == src]
        ok = sum(1 for r in sub if r["passed"])
        by_src[src] = {
            "correct": ok,
            "n": len(sub),
            "acc": round(ok / len(sub), 4) if sub else 0.0,
        }
    stem = [r for r in records if r["source"] in STEM_SOURCES]
    ood = [r for r in records if r["source"] in OOD_SOURCES]
    jt = [r for r in records if r["source"] == "JSON-ToolCall"]
    he = [r for r in records if r["source"] == "HumanEval"]
    ifv = [r for r in records if r["source"] == "IFEval"]
    stem_toks = [float(r["gen_tokens"]) for r in stem]
    solved_stem_toks = [float(r["gen_tokens"]) for r in stem if r["passed"]]
    n_all = len(records)
    n_errors = sum(1 for r in records if str(r.get("detail", "")).startswith("error:"))
    macro_stem = sum(by_src[s]["acc"] for s in STEM_SOURCES) / len(STEM_SOURCES)
    macro_ood = sum(by_src[s]["acc"] for s in OOD_SOURCES) / len(OOD_SOURCES)
    return {
        "macro_stem_acc": round(macro_stem, 4),
        "macro_ood_acc": round(macro_ood, 4),
        "stem_acc": round(sum(1 for r in stem if r["passed"]) / max(len(stem), 1), 4),
        "ood_acc": round(sum(1 for r in ood if r["passed"]) / max(len(ood), 1), 4),
        "json_tool_acc": round(sum(1 for r in jt if r["passed"]) / max(len(jt), 1), 4),
        "humaneval_acc": round(sum(1 for r in he if r["passed"]) / max(len(he), 1), 4),
        "ifeval_acc": round(sum(1 for r in ifv if r["passed"]) / max(len(ifv), 1), 4),
        "solved_stem_count": len(solved_stem_toks),
        "solved_stem_med_tokens": round(statistics.median(solved_stem_toks), 1) if solved_stem_toks else None,
        "median_stem_tokens": round(statistics.median(stem_toks), 1) if stem_toks else 0.0,
        "p90_stem_tokens": round(sorted(stem_toks)[int(0.9 * (len(stem_toks) - 1))], 1) if stem_toks else 0.0,
        "hit_max_tokens": round(sum(1 for r in records if r["hit_max_tokens"]) / max(n_all, 1), 4),
        "hit_eos": round(sum(1 for r in records if r["hit_eos"]) / max(n_all, 1), 4),
        "looping_rate": round(sum(1 for r in records if r["is_looping"]) / max(n_all, 1), 4),
        "n_errors": n_errors,
        "by_source": by_src,
        "n_total": n_all,
    }


def _eval_model_on_dev(model_name: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.monotonic()
    records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(_infer_one, model_name, it) for it in items]
        for fut in concurrent.futures.as_completed(futs):
            records.append(fut.result())
    n_errors = sum(1 for r in records if str(r.get("detail", "")).startswith("error:"))
    if n_errors > 0:
        sample_errs = [r["detail"] for r in records if str(r.get("detail", "")).startswith("error:")][:3]
        raise RuntimeError(f"vLLM inference failed on {n_errors}/{len(records)} items (sample: {sample_errs})")
    agg = _aggregate(records)
    agg["eval_seconds"] = round(time.monotonic() - t0, 2)
    agg["total_gen_tokens"] = sum(int(r["gen_tokens"]) for r in records)
    return agg


def _get_or_create_base_anchor(items: list[dict[str, Any]]) -> dict[str, Any]:
    if BASE_ANCHOR_PATH.exists():
        data = json.loads(BASE_ANCHOR_PATH.read_text())
        if int(data.get("n_errors", 0)) == 0 and "macro_stem_acc" in data:
            return data
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    agg = _eval_model_on_dev(BASE_MODEL_NAME, items)
    BASE_ANCHOR_PATH.write_text(json.dumps(agg, indent=2) + "\n")
    return agg


def _score_fitness(cand: dict[str, Any], base: dict[str, Any]) -> dict[str, float]:
    macro_stem = float(cand["macro_stem_acc"])
    macro_ood = float(cand["macro_ood_acc"])
    he_acc = float(cand["humaneval_acc"])
    jt_acc = float(cand["json_tool_acc"])
    if_acc = float(cand["ifeval_acc"])
    cand_loop = float(cand["looping_rate"])
    cand_hm = float(cand["hit_max_tokens"])

    base_macro_stem = float(base["macro_stem_acc"])
    base_macro_ood = float(base["macro_ood_acc"])
    base_he = float(base["humaneval_acc"])
    base_jt = float(base["json_tool_acc"])
    base_if = float(base["ifeval_acc"])
    base_loop = float(base["looping_rate"])
    base_hm = float(base["hit_max_tokens"])

    base_solved_med = max(float(base.get("solved_stem_med_tokens") or base.get("median_stem_tokens") or 1.0), 1.0)
    cand_solved_med = (
        float(cand["solved_stem_med_tokens"])
        if cand.get("solved_stem_med_tokens") is not None
        else base_solved_med
    )
    raw_saving = max(0.0, min(0.50, (base_solved_med - cand_solved_med) / base_solved_med))
    tok_saving = raw_saving if macro_stem >= base_macro_stem - 0.01 else 0.0

    penalty = (
        2.5 * max(0.0, (base_macro_ood - 0.03) - macro_ood)
        + 2.5 * max(0.0, (base_he - 0.05) - he_acc)
        + 2.5 * max(0.0, (base_jt - 0.05) - jt_acc)
        + 2.5 * max(0.0, (base_if - 0.05) - if_acc)
        + 2.0 * max(0.0, cand_loop - base_loop - 0.03)
        + 2.0 * max(0.0, cand_hm - base_hm - 0.05)
    )
    combined = 0.70 * macro_stem + 0.22 * macro_ood + 0.08 * tok_saving - penalty
    return {
        "combined_score": round(combined, 6),
        "raw_tok_saving": round(raw_saving, 4),
        "tok_saving": round(tok_saving, 4),
        "tok_efficiency": round(raw_saving, 3),
        "guardrail_penalty": round(penalty, 6),
    }


def _format_artifacts(
    cid: str,
    agg: dict[str, Any],
    base: dict[str, Any],
    fit: dict[str, float],
    lora_info: dict[str, Any],
) -> dict[str, Any]:
    lines = [
        f"cid={cid} combined={fit['combined_score']:.4f} penalty={fit['guardrail_penalty']:.4f} "
        f"tok_saving={fit['tok_saving']:.3f} (raw={fit['raw_tok_saving']:.3f}) "
        f"eff_rank={lora_info.get('effective_rank')} size={lora_info.get('adapter_mb')}MB "
        f"eval={agg.get('eval_seconds')}s",
        f"macro_STEM={agg['macro_stem_acc']:.4f} (base {base['macro_stem_acc']:.4f}, micro {agg['stem_acc']:.4f}) | "
        f"macro_OOD={agg['macro_ood_acc']:.4f} (base {base['macro_ood_acc']:.4f}, micro {agg['ood_acc']:.4f})",
        f"solved_stem_med_tok={agg['solved_stem_med_tokens']} (base {base.get('solved_stem_med_tokens')}, n={agg['solved_stem_count']}) | "
        f"all_med={agg['median_stem_tokens']} p90={agg['p90_stem_tokens']} "
        f"hit_max={agg['hit_max_tokens']:.3f} (base {base['hit_max_tokens']:.3f}) "
        f"loop={agg['looping_rate']:.3f} (base {base['looping_rate']:.3f})",
    ]
    for src in ALL_SOURCES:
        cs = agg["by_source"][src]
        bs = base["by_source"][src]
        lines.append(f"  {src:14s}: {cs['correct']:2d}/{cs['n']:2d} ({cs['acc']:.3f}) vs base {bs['acc']:.3f}")
    return {
        "summary": "\n".join(lines),
        "cid": cid,
        "by_source": json.dumps(agg["by_source"]),
        "effective_rank": str(lora_info.get("effective_rank")),
        "adapter_mb": str(lora_info.get("adapter_mb")),
        "solved_stem_med_tokens": str(agg["solved_stem_med_tokens"]),
        "median_stem_tokens": str(agg["median_stem_tokens"]),
        "hit_max_tokens": str(agg["hit_max_tokens"]),
        "looping_rate": str(agg["looping_rate"]),
    }


def _append_history(entry: dict[str, Any]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def evaluate(program_path: str) -> EvaluationResult:
    t0 = time.monotonic()
    try:
        raw_recipe = run_build_recipe_sandboxed(program_path, timeout_s=10.0)
        canonical, cid = validate_and_canonicalize_recipe(raw_recipe)
    except Exception as e:
        return EvaluationResult(
            metrics={"combined_score": 0.0, "macro_stem_acc": 0.0, "tok_efficiency": 0.0, "error": str(e)},
            artifacts={"error_type": type(e).__name__, "traceback": traceback.format_exc()[-1500:]},
        )

    cache_path = CACHE_DIR / f"{cid}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if int((cached.get("agg") or {}).get("n_errors", 0)) == 0 and "macro_stem_acc" in (cached.get("metrics") or {}):
            return EvaluationResult(metrics=cached["metrics"], artifacts=cached["artifacts"])

    try:
        items = _load_dev_items()
        base = _get_or_create_base_anchor(items)
        _, lora_info = compile_recipe_to_lora(canonical, cid)
        lora_name = f"oe_{cid}"
        lora_pod_path = f"{LORA_POD_PREFIX}/{lora_name}"

        code, load_resp = _http_json(
            f"{VLLM_BASE_URL}/load_lora_adapter",
            {"lora_name": lora_name, "lora_path": lora_pod_path, "load_inplace": True},
            timeout=60.0,
        )
        if code != 200:
            raise RuntimeError(f"load_lora_adapter failed (HTTP {code}): {load_resp}")
        try:
            agg = _eval_model_on_dev(lora_name, items)
        finally:
            _http_json(f"{VLLM_BASE_URL}/unload_lora_adapter", {"lora_name": lora_name}, timeout=30.0)

        fit = _score_fitness(agg, base)
        metrics = {
            "combined_score": fit["combined_score"],
            "macro_stem_acc": agg["macro_stem_acc"],
            "macro_ood_acc": agg["macro_ood_acc"],
            "stem_acc": agg["stem_acc"],
            "ood_acc": agg["ood_acc"],
            "json_tool_acc": agg["json_tool_acc"],
            "humaneval_acc": agg["humaneval_acc"],
            "ifeval_acc": agg["ifeval_acc"],
            "tok_efficiency": fit["tok_efficiency"],
            "tok_saving": fit["tok_saving"],
            "raw_tok_saving": fit["raw_tok_saving"],
            "guardrail_penalty": fit["guardrail_penalty"],
            "solved_stem_med_tokens": agg["solved_stem_med_tokens"],
            "median_stem_tokens": agg["median_stem_tokens"],
            "hit_max_tokens": agg["hit_max_tokens"],
            "looping_rate": agg["looping_rate"],
            "effective_rank": lora_info["effective_rank"],
            "adapter_mb": lora_info["adapter_mb"],
            "eval_seconds": round(time.monotonic() - t0, 2),
        }
        artifacts = _format_artifacts(cid, agg, base, fit, lora_info)
        cache_path.write_text(
            json.dumps(
                {
                    "cid": cid,
                    "recipe": canonical,
                    "lora_info": lora_info,
                    "agg": agg,
                    "metrics": metrics,
                    "artifacts": artifacts,
                },
                indent=2,
            )
            + "\n"
        )
        _append_history(
            {
                "cid": cid,
                "name": canonical["name"],
                "combined_score": fit["combined_score"],
                "macro_stem_acc": agg["macro_stem_acc"],
                "macro_ood_acc": agg["macro_ood_acc"],
                "stem_acc": agg["stem_acc"],
                "ood_acc": agg["ood_acc"],
                "json_tool_acc": agg["json_tool_acc"],
                "humaneval_acc": agg["humaneval_acc"],
                "ifeval_acc": agg["ifeval_acc"],
                "solved_stem_med_tokens": agg["solved_stem_med_tokens"],
                "median_stem_tokens": agg["median_stem_tokens"],
                "hit_max_tokens": agg["hit_max_tokens"],
                "looping_rate": agg["looping_rate"],
                "effective_rank": lora_info["effective_rank"],
                "guardrail_penalty": fit["guardrail_penalty"],
            }
        )
        return EvaluationResult(metrics=metrics, artifacts=artifacts)
    except Exception as e:
        return EvaluationResult(
            metrics={"combined_score": 0.0, "macro_stem_acc": 0.0, "tok_efficiency": 0.0, "error": str(e)},
            artifacts={"cid": cid, "error_type": type(e).__name__, "traceback": traceback.format_exc()[-1500:]},
        )
