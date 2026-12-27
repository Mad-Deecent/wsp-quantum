"""Standalone deterministic scoring and cluster-aware statistical inference library.

Supports all item kinds in data/*.jsonl:
  - mcq       (e.g., GPQA-Diamond)
  - numeric   (e.g., MATH-500, UGPhysics-QM)
  - humaneval (sandboxed Python unit-test execution)
  - ifeval    (deterministic instruction-following checks)
  - json_tool (structured JSON tool-call schema validation)

Statistical functions account for within-problem dependence across k sampled
attempts by aggregating per-problem metrics before permutation/bootstrap resampling.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from typing import Any, Sequence


def format_user_content(item: dict[str, Any]) -> str:
    """Build the unified user prompt content string for any item kind."""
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


def strip_think(text: str) -> tuple[str, bool]:
    """Strip reasoning trace before </think> if present.

    Returns (post_think_text, closed_think).
    """
    if not text:
        return "", False
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), True
    return text.strip(), False


def normalize_num(text: str) -> str:
    """Normalize LaTeX/text numerical or algebraic answer string."""
    if text is None:
        return ""
    s = str(text).strip()
    s = re.sub(r"\\left|\\right", "", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\$", "", s)
    s = re.sub(r"\\!|\\,|\\;", "", s)
    s = re.sub(r"\\[td]frac\b", r"\\frac", s)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = re.sub(r"\{|\}", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    s = " ".join(s.split()).lower().strip()
    s = re.sub(r"\s*\\pm\s*", r"\\pm", s)
    s = re.sub(r"\s*([+\-*/=^,()\[\]])\s*", r"\1", s)
    return s


def extract_last_boxed(text: str) -> str:
    """Extract the inner content of the last balanced \\boxed{...} expression."""
    if not text:
        return ""
    found: list[str] = []
    for m in re.finditer(r"\\boxed\{", text):
        start = m.end()
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            inner = text[start : i - 1].strip()
            if inner:
                found.append(inner)
    return found[-1] if found else ""


def extract_mcq_letter(text: str) -> str:
    """Extract final A/B/C/D answer from last \\boxed{...} or explicit final-answer cue."""
    boxed = extract_last_boxed(text)
    if boxed:
        m = re.search(r"\b([A-Da-d])\b", boxed)
        if m:
            return m.group(1).upper()
        c = re.sub(r"[^A-Da-d]", "", boxed)
        if len(c) == 1:
            return c.upper()
    if "<think>" in text and "</think>" not in text:
        return ""
    after = text.split("</think>")[-1] if "</think>" in text else text[-400:]
    for pat in (
        r"(?:final\s+answer|answer\s+is|correct\s+answer\s+is|option)\s*[:\s*\(\[]*([A-Da-d])(?:\b|[\)\]\.\*])",
        r"\*\*([A-Da-d])\*\*",
    ):
        ms = re.findall(pat, after, re.IGNORECASE)
        if ms:
            return ms[-1].upper()
    return ""


def loop_metrics(text: str) -> dict[str, Any]:
    """Detect repetitive tail-looping via 30-char substring repeats and 4-gram diversity."""
    tail = (text or "")[-1200:]
    max_rep30 = 0
    if len(tail) >= 60:
        for i in range(0, len(tail) - 30, 10):
            c = tail.count(tail[i : i + 30])
            if c > max_rep30:
                max_rep30 = c
    words = tail.split()
    uniq_4gram = 1.0
    if len(words) >= 20:
        grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        uniq_4gram = round(len(set(grams)) / len(grams), 3)
    return {
        "max_30char_repeats_tail": max_rep30,
        "uniq_4gram_ratio_tail": uniq_4gram,
        "is_looping": bool(max_rep30 >= 4 or uniq_4gram < 0.45),
    }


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


def score_mcq(item: dict[str, Any], ans: str) -> tuple[str, str]:
    pred = extract_mcq_letter(ans)
    exp = str(item["answer"]).strip().upper()
    if not pred:
        return "missing", f"exp={exp}"
    if pred == exp:
        return "correct", f"pred={pred},exp={exp}"
    return "wrong", f"pred={pred},exp={exp}"


def score_numeric(item: dict[str, Any], ans: str) -> tuple[str, str]:
    pred = normalize_num(extract_last_boxed(ans))
    exp = normalize_num(item["answer"])
    if not pred:
        return "missing", f"exp={exp}"
    if pred == exp:
        return "correct", f"pred={pred},exp={exp}"
    pf = _to_float_or_none(pred)
    ef = _to_float_or_none(exp)
    if pf is not None and ef is not None:
        tol = max(1e-4, 1e-3 * abs(ef))
        if abs(pf - ef) <= tol:
            return "correct", f"pred={pred},exp={exp}"
    return "wrong", f"pred={pred},exp={exp}"


def score_humaneval(item: dict[str, Any], text: str, timeout_s: float = 3.0) -> tuple[bool, str]:
    ans, _ = strip_think(text)
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", ans, re.S | re.I)
    ep = item["entry_point"]
    if blocks:
        def_blocks = [b.strip() for b in blocks if f"def {ep}" in b and b.strip()]
        code = def_blocks[-1] if def_blocks else blocks[-1].strip()
    else:
        code = ans.strip()
    if not code:
        return False, "empty"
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
        p = subprocess.run(
            [sys.executable, "-I", tp],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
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


def check_ifeval_one(iid: str, kw: dict[str, Any] | None, resp: str) -> bool:
    kw = kw or {}
    if iid == "keywords:forbidden_words":
        for w in kw.get("forbidden_words") or []:
            if re.search(r"\b" + re.escape(str(w)) + r"\b", resp, re.I):
                return False
        return True
    if iid == "keywords:existence":
        for w in kw.get("keywords") or []:
            if not re.search(re.escape(str(w)), resp, re.I):
                return False
        return True
    if iid == "length_constraints:number_words":
        nw = len(re.findall(r"\b\w+\b", resp))
        rel = str(kw.get("relation", "at least")).lower()
        target = int(kw.get("num_words", 0))
        return (nw >= target) if "at least" in rel else (nw < target)
    if iid == "length_constraints:number_paragraphs":
        parts = [p.strip() for p in re.split(r"\s*\*\*\*\s*", resp.strip()) if p.strip()]
        return len(parts) == int(kw.get("num_paragraphs", 1))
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
        return resp.strip().rstrip('"\'').endswith(ep)
    return False


def score_ifeval(item: dict[str, Any], text: str) -> tuple[bool, str]:
    ans, _ = strip_think(text)
    if not ans:
        return False, "empty"
    ids = item["instruction_id_list"]
    kws = item["kwargs"]
    ok_all = True
    failed: list[str] = []
    for iid, kw in zip(ids, kws):
        if not check_ifeval_one(iid, kw, ans):
            ok_all = False
            failed.append(iid)
    return ok_all, ",".join(failed)


def score_json_tool(item: dict[str, Any], text: str) -> tuple[bool, str]:
    ans, _ = strip_think(text)
    s = ans.strip()
    if not s:
        return False, "empty"
    blocks = re.findall(r"```(?:json)?\s*(.*?)```", s, re.S | re.I)
    if blocks:
        s = blocks[-1].strip()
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


def score_any_item(item: dict[str, Any], text: str) -> dict[str, Any]:
    """Score a generated response against any supported item kind.

    Returns:
        {
          "passed": bool,
          "verdict": "correct" | "wrong" | "missing",
          "detail": str,
          "closed_think": bool,
          "is_looping": bool,
        }
    """
    raw = text or ""
    ans, closed_think = strip_think(raw)
    is_looping = loop_metrics(raw)["is_looping"]
    kind = item["kind"]

    if kind == "mcq":
        verdict, detail = score_mcq(item, ans)
        passed = verdict == "correct"
    elif kind == "numeric":
        verdict, detail = score_numeric(item, ans)
        passed = verdict == "correct"
    elif kind == "humaneval":
        passed, detail = score_humaneval(item, raw)
        verdict = "correct" if passed else ("missing" if detail == "empty" else "wrong")
    elif kind == "ifeval":
        passed, detail = score_ifeval(item, raw)
        verdict = "correct" if passed else ("missing" if detail == "empty" else "wrong")
    elif kind == "json_tool":
        passed, detail = score_json_tool(item, raw)
        verdict = "correct" if passed else ("missing" if detail == "empty" else "wrong")
    else:
        raise ValueError(f"Unsupported item kind: {kind!r}")

    return {
        "passed": bool(passed),
        "verdict": verdict,
        "detail": detail,
        "closed_think": bool(closed_think),
        "is_looping": bool(is_looping),
    }


def _group_by_problem(recs: Sequence[dict[str, Any]]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for r in recs:
        grouped[str(r["id"])].append(1 if r["passed"] else 0)
    return grouped


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _sign_flip_perm_p(diffs: Sequence[float], n_perm: int, rng: random.Random) -> float:
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = sum(diffs) / n
    if abs(obs) < 1e-15:
        return 1.0
    nonzero = [d for d in diffs if abs(d) > 1e-15]
    if not nonzero:
        return 1.0
    abs_obs_sum = abs(sum(nonzero))
    # Monte Carlo two-sided sign-flip permutation test
    ge_count = 0
    for _ in range(n_perm):
        s = 0.0
        for d in nonzero:
            s += d if (rng.getrandbits(1)) else -d
        if abs(s) >= abs_obs_sum - 1e-12:
            ge_count += 1
    return (ge_count + 1) / (n_perm + 1)


def _paired_bootstrap_ci(
    diffs: Sequence[float],
    n_boot: int,
    rng: random.Random,
    alpha: float = 0.05,
) -> list[float]:
    n = len(diffs)
    if n == 0:
        return [0.0, 0.0]
    if all(abs(d - diffs[0]) < 1e-15 for d in diffs):
        v = round(float(diffs[0]), 6)
        return [v, v]
    means: list[float] = []
    inv_n = 1.0 / n
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s * inv_n)
    means.sort()
    lo = _percentile(means, alpha / 2.0)
    hi = _percentile(means, 1.0 - alpha / 2.0)
    return [round(lo, 6), round(hi, 6)]


def mcnemar_exact(
    recs_a: Sequence[dict[str, Any]],
    recs_b: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes (per-problem pass@k)."""
    ga = _group_by_problem(recs_a)
    gb = _group_by_problem(recs_b)
    common = sorted(set(ga.keys()) & set(gb.keys()))
    rescues = 0
    regressions = 0
    for pid in common:
        pa = any(ga[pid])
        pb = any(gb[pid])
        if (not pa) and pb:
            rescues += 1
        elif pa and (not pb):
            regressions += 1
    n = rescues + regressions
    k = min(rescues, regressions)
    p = min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) * (0.5 ** n)) if n else 1.0
    return {
        "n_problems": len(common),
        "rescues": rescues,
        "regressions": regressions,
        "net": rescues - regressions,
        "mcnemar_p": round(p, 6),
    }


def paired_problem_permutation_test(
    recs_a: Sequence[dict[str, Any]],
    recs_b: Sequence[dict[str, Any]],
    n_perm: int = 20000,
    n_boot: int = 5000,
    seed: int = 3407,
) -> dict[str, Any]:
    """Cluster-aware paired comparison (B - A) grouped by item['id'].

    Computes:
      - avg@k per-problem mean pass rates, delta = mean(y_i,B - y_i,A),
        two-sided sign-flip permutation p-value, and paired bootstrap 95% CI.
      - pass@k per-problem any-pass rates, delta, two-sided sign-flip
        permutation p-value, paired bootstrap 95% CI, and exact McNemar p-value.
    """
    ga = _group_by_problem(recs_a)
    gb = _group_by_problem(recs_b)
    common = sorted(set(ga.keys()) & set(gb.keys()))
    n = len(common)
    if n == 0:
        return {
            "n_problems": 0,
            "avg_a": 0.0,
            "avg_b": 0.0,
            "delta_avg": 0.0,
            "perm_p": 1.0,
            "ci95": [0.0, 0.0],
            "pass_k_a": 0.0,
            "pass_k_b": 0.0,
            "delta_pass_k": 0.0,
            "pass_k_perm_p": 1.0,
            "pass_k_ci95": [0.0, 0.0],
            "mcnemar": mcnemar_exact([], []),
        }

    means_a = [sum(ga[pid]) / len(ga[pid]) for pid in common]
    means_b = [sum(gb[pid]) / len(gb[pid]) for pid in common]
    diffs_avg = [b - a for a, b in zip(means_a, means_b)]

    pass_a = [1.0 if any(ga[pid]) else 0.0 for pid in common]
    pass_b = [1.0 if any(gb[pid]) else 0.0 for pid in common]
    diffs_pass = [b - a for a, b in zip(pass_a, pass_b)]

    rng_perm = random.Random(seed)
    rng_boot = random.Random(seed + 1)
    rng_pass_perm = random.Random(seed + 2)
    rng_pass_boot = random.Random(seed + 3)

    avg_p = _sign_flip_perm_p(diffs_avg, n_perm=n_perm, rng=rng_perm)
    avg_ci = _paired_bootstrap_ci(diffs_avg, n_boot=n_boot, rng=rng_boot)
    pass_p = _sign_flip_perm_p(diffs_pass, n_perm=n_perm, rng=rng_pass_perm)
    pass_ci = _paired_bootstrap_ci(diffs_pass, n_boot=n_boot, rng=rng_pass_boot)
    mc = mcnemar_exact(recs_a, recs_b)

    return {
        "n_problems": n,
        "k_a": round(sum(len(ga[pid]) for pid in common) / n, 3),
        "k_b": round(sum(len(gb[pid]) for pid in common) / n, 3),
        "avg_a": round(sum(means_a) / n, 6),
        "avg_b": round(sum(means_b) / n, 6),
        "delta_avg": round(sum(diffs_avg) / n, 6),
        "perm_p": round(avg_p, 6),
        "ci95": avg_ci,
        "pass_k_a": round(sum(pass_a) / n, 6),
        "pass_k_b": round(sum(pass_b) / n, 6),
        "delta_pass_k": round(sum(diffs_pass) / n, 6),
        "pass_k_perm_p": round(pass_p, 6),
        "pass_k_ci95": pass_ci,
        "mcnemar": mc,
    }


def paired_per_problem_means_test(
    means_a_by_id: dict[str, float],
    means_b_by_id: dict[str, float],
    pass_a_by_id: dict[str, float] | None = None,
    pass_b_by_id: dict[str, float] | None = None,
    n_perm: int = 20000,
    n_boot: int = 5000,
    seed: int = 3407,
) -> dict[str, Any]:
    """Paired cluster test directly on pre-aggregated per-problem values.

    Useful when comparing a treatment arm against a multi-seed control mean
    (e.g., mean across 3 random orthogonal LoRA seeds per problem).
    """
    common = sorted(set(means_a_by_id.keys()) & set(means_b_by_id.keys()))
    n = len(common)
    if n == 0:
        return {
            "n_problems": 0,
            "avg_a": 0.0,
            "avg_b": 0.0,
            "delta_avg": 0.0,
            "perm_p": 1.0,
            "ci95": [0.0, 0.0],
        }
    ma = [float(means_a_by_id[pid]) for pid in common]
    mb = [float(means_b_by_id[pid]) for pid in common]
    diffs = [b - a for a, b in zip(ma, mb)]

    rng_perm = random.Random(seed)
    rng_boot = random.Random(seed + 1)
    out: dict[str, Any] = {
        "n_problems": n,
        "avg_a": round(sum(ma) / n, 6),
        "avg_b": round(sum(mb) / n, 6),
        "delta_avg": round(sum(diffs) / n, 6),
        "perm_p": round(_sign_flip_perm_p(diffs, n_perm=n_perm, rng=rng_perm), 6),
        "ci95": _paired_bootstrap_ci(diffs, n_boot=n_boot, rng=rng_boot),
    }
    if pass_a_by_id is not None and pass_b_by_id is not None:
        pa = [float(pass_a_by_id[pid]) for pid in common]
        pb = [float(pass_b_by_id[pid]) for pid in common]
        dp = [b - a for a, b in zip(pa, pb)]
        out["pass_k_a"] = round(sum(pa) / n, 6)
        out["pass_k_b"] = round(sum(pb) / n, 6)
        out["delta_pass_k"] = round(sum(dp) / n, 6)
        out["pass_k_perm_p"] = round(_sign_flip_perm_p(dp, n_perm=n_perm, rng=random.Random(seed + 2)), 6)
        out["pass_k_ci95"] = _paired_bootstrap_ci(dp, n_boot=n_boot, rng=random.Random(seed + 3))
    return out
