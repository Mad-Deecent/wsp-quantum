"""Lean 4 / Mathlib v4.9.0 verifier for miniF2F-lean4 proofs (Stage 7 V1.5-SFT -> RL).

Enforces strict soundness & reproducibility rules aligned with Nyx:
1. Canonical generation prompt prefix matches DeepSeek-Prover-V1.5 training format
   (incl. `import Mathlib`, `import Aesop`, `set_option maxHeartbeats 0`, `open ... Rat`).
2. Verification uses a FINITE heartbeat budget (`maxHeartbeats 200000` default) and
   per-proof subprocess timeout (60s default) so verification stays deadline-bounded.
3. Explicitly rejects `sorry`, `admit`, `axiom `, `unsafe `, `implemented_by`, `extern`,
   AND appends `#print axioms <theorem_name>` to verify ONLY standard Lean axioms
   {`propext`, `Classical.choice`, `Quot.sound`} are used (explicitly rejecting `sorryAx`
   and any custom axiom).
4. Prevents theorem-signature spoofing by stripping the model's code after the theorem header
   and splicing ONLY the proof body onto the frozen ground-truth theorem statement from JSONL.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import tempfile
from pathlib import Path

CANONICAL_GEN_HEADER = (
    "import Mathlib\n"
    "import Aesop\n"
    "\n"
    "set_option maxHeartbeats 0\n"
    "\n"
    "open BigOperators Real Nat Topology Rat"
)

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

FORBIDDEN_TOKENS_RE = re.compile(
    r"\b(sorry|admit|axiom|unsafe|implemented_by|extern|native_decide|Lean\.ofReduceBool|Lean\.trustCompiler)\b"
)


def _normalize_statement(formal_statement: str) -> str:
    stmt = formal_statement.strip()
    if stmt.endswith("sorry"):
        stmt = stmt[: -len("sorry")].rstrip()
    if not stmt.endswith(":= by"):
        stmt = stmt + (" by" if stmt.endswith(":=") else " := by")
    # In Mathlib v4.9.0 with `import Mathlib` + `open Real`, bare `π` can be ambiguous
    # with other notations; disambiguate to `Real.pi` (sound, definitionally identical).
    stmt = re.sub(r"(?<![\w.])π(?![\w])", "Real.pi", stmt)
    return stmt


def make_prover_v15_prompt(item: dict) -> str:
    """Build canonical DeepSeek-Prover-V1.5 whole-proof prompt ending with `:= by`."""
    stmt = _normalize_statement(item["formal_statement"])
    informal = (item.get("informal_stmt") or "").strip()
    comment = f"/-- {informal} -/\n" if informal else ""
    return (
        "Complete the following Lean 4 code:\n\n"
        "```lean4\n"
        f"{CANONICAL_GEN_HEADER}\n\n"
        f"{comment}{stmt}\n"
    )


def extract_proof_body(completion: str, theorem_id: str) -> str:
    """Extract only the proof body after `:= by`, handling optional leading markdown fence."""
    text = completion or ""
    # Strip a single leading opening fence (e.g. ```lean4\n or ```\n) so we don't truncate to empty
    text = re.sub(r"^\s*```(?:lean4?|lean)?\s*\n", "", text, count=1, flags=re.I)
    if "```" in text:
        text = text.split("```", 1)[0]
    # If the model repeated the theorem header, take text after the last `:= by`
    if f"theorem {theorem_id}" in text and ":= by" in text:
        text = text.rsplit(":= by", 1)[1]
    elif text.lstrip().startswith("by\n") or text.lstrip().startswith("by "):
        text = text.lstrip()[2:]
    return text.strip("\r\n")


def _build_verify_source(
    item: dict,
    proof_body: str,
    max_heartbeats: int = 200000,
    use_aesop: bool = True,
) -> str:
    header_stmt = _normalize_statement(item["formal_statement"])
    # Indent proof body strictly under `:= by` so it cannot terminate early and introduce new top-level decls
    indented = "\n".join(("  " + ln if ln.strip() else "") for ln in proof_body.splitlines())
    aesop_line = "import Aesop\n" if use_aesop else ""
    return (
        f"import Mathlib\n"
        f"{aesop_line}"
        f"set_option maxHeartbeats {max_heartbeats}\n"
        f"open BigOperators Real Nat Topology Rat\n\n"
        f"{header_stmt}\n"
        f"{indented}\n\n"
        f"#print axioms {item['id']}\n"
    )


def verify_proof(
    item: dict,
    proof_body: str,
    lean_dir: Path | str = "./work/lean_minif2f",
    lake_bin: str = os.environ.get("WSP_LAKE_BIN", str(Path.home() / ".elan" / "bin" / "lake")),
    timeout_s: int = 60,
    max_heartbeats: int = 200000,
    use_aesop: bool = True,
) -> dict:
    """Verify a proof body under Lean v4.9.0 with finite heartbeats and strict axiom checking."""
    tid = item["id"]
    if not proof_body or not proof_body.strip():
        return {"id": tid, "valid": False, "reason": "empty_proof", "axioms": []}

    # Strip line/block comments before scanning forbidden tokens (keep raw body for Lean)
    stripped = re.sub(r"/-.*?-/", " ", proof_body, flags=re.S)
    stripped = re.sub(r"--[^\n]*", " ", stripped)
    m = FORBIDDEN_TOKENS_RE.search(stripped)
    if m:
        return {"id": tid, "valid": False, "reason": f"forbidden_token:{m.group(1)}", "axioms": []}

    src = _build_verify_source(item, proof_body, max_heartbeats=max_heartbeats, use_aesop=use_aesop)
    lean_dir = Path(lean_dir)
    fd, tmp_path = tempfile.mkstemp(prefix=f"_v_{tid}_", suffix=".lean", dir=lean_dir)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(src)
        proc = subprocess.Popen(
            [lake_bin, "env", "lean", os.path.basename(tmp_path)],
            cwd=lean_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            # Kill the whole process group so `lake`'s child `lean` process is never orphaned
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return {"id": tid, "valid": False, "reason": f"timeout_{timeout_s}s", "axioms": []}
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    out = (stdout or "") + "\n" + (stderr or "")
    if proc.returncode != 0:
        err_lines = [ln.strip() for ln in out.splitlines() if "error:" in ln][:3]
        return {
            "id": tid,
            "valid": False,
            "reason": "compile_error",
            "detail": " | ".join(err_lines)[:300],
            "axioms": [],
        }

    # Check #print axioms output
    ax_match = re.search(rf"'{re.escape(tid)}'\s+depends on axioms:\s*\[([^\]]*)\]", out)
    if re.search(rf"'{re.escape(tid)}'\s+does not depend on any axioms", out):
        axioms: list[str] = []
    elif ax_match:
        axioms = [a.strip() for a in ax_match.group(1).split(",") if a.strip()]
    else:
        return {
            "id": tid,
            "valid": False,
            "reason": "missing_axioms_output",
            "detail": out[-300:],
            "axioms": [],
        }

    if "sorryAx" in axioms:
        return {"id": tid, "valid": False, "reason": "sorryAx_used", "axioms": axioms}
    bad = [a for a in axioms if a not in ALLOWED_AXIOMS]
    if bad:
        return {"id": tid, "valid": False, "reason": f"disallowed_axioms:{','.join(bad)}", "axioms": axioms}

    # Also fail on any declaration-uses-sorry warning even if somehow missed
    if "uses 'sorry'" in out:
        return {"id": tid, "valid": False, "reason": "uses_sorry_warning", "axioms": axioms}

    return {"id": tid, "valid": True, "reason": "ok", "axioms": axioms}


def self_test(lean_dir: Path | str = "./work/lean_minif2f") -> None:
    """Offline sanity tests for verifier soundness (valid proof, sorry, admit, custom axiom, wrong proof)."""
    toy = {
        "id": "_verifier_selftest_add",
        "formal_statement": "theorem _verifier_selftest_add (a b : Nat) : a + b = b + a := sorry",
        "informal_stmt": "Addition on Nat is commutative.",
    }
    cases = [
        ("valid", "omega", True, "ok"),
        ("sorry", "sorry", False, "forbidden_token:sorry"),
        ("admit", "admit", False, "forbidden_token:admit"),
        ("wrong", "rfl", False, "compile_error"),
        ("spoof_top_level", "exact absurd rfl (by decide)\naxiom fake : False", False, "forbidden_token:axiom"),
    ]
    # Pure-Python extraction check for leading markdown fence
    extracted = extract_proof_body("```lean4\nomega\n```", toy["id"])
    assert extracted == "omega", f"Leading fence extraction failed: {extracted!r}"
    print(f"  [leading_fence   ] extracted={extracted!r} -> PASS")
    # Timeout path check (1s timeout kills lake+lean process group cleanly)
    t_res = verify_proof(toy, "omega", lean_dir=lean_dir, timeout_s=1)
    assert (not t_res["valid"]) and t_res["reason"] == "timeout_1s", f"Timeout test failed: {t_res}"
    print(f"  [timeout_killpg  ] valid={t_res['valid']} reason={t_res['reason']} -> PASS")
    print("Prompt sample:\n" + make_prover_v15_prompt(toy))
    for label, body, expect_valid, expect_prefix in cases:
        res = verify_proof(toy, body, lean_dir=lean_dir, timeout_s=60)
        ok = (res["valid"] == expect_valid) and res["reason"].startswith(expect_prefix)
        print(f"  [{label:16s}] valid={res['valid']} reason={res['reason']} axioms={res['axioms']} -> {'PASS' if ok else 'FAIL'}")
        assert ok, f"Self-test failed for {label}: {res}"
    print("ALL VERIFIER SELF-TESTS PASSED")


if __name__ == "__main__":
    self_test()
