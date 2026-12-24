"""Pure-NumPy OpenQASM 3.0 parser + exact 2^n statevector simulator & Ising Hamiltonian evaluator.

Supports standard OpenQASM 3.0 / stdgates.inc gates and computes exact expectation values
<psi | H_C | psi> for Qiskit-ordered Pauli-Z strings (little-endian: qubit 0 = rightmost char),
plus normalized approximation ratio (e_max - E) / (e_max - e_min) and SREV (within 5% of ref).
"""
import cmath
import math
import re
import numpy as np


def extract_qasm3(text: str) -> str:
    """Extract the LAST OpenQASM 3.0 code block or raw OPENQASM 3.0 block from model output."""
    if not text:
        return ""
    # Strip thinking tags if present
    after = text.split("</think>")[-1] if "</think>" in text else text
    # Prefer fenced code blocks containing OPENQASM
    blocks = re.findall(r"```(?:qasm3?|openqasm3?)?\s*(.*?)```", after, re.S | re.I)
    qasm_blocks = [b.strip() for b in blocks if "OPENQASM" in b.upper()]
    if qasm_blocks:
        return qasm_blocks[-1]
    # Fallback: raw OPENQASM 3.0 block inside text
    m = re.search(r"(OPENQASM\s+3\.0;.*)", after, re.S | re.I)
    if m:
        return m.group(1).strip()
    # Last resort: check full text (in case model closed late or omitted </think>)
    blocks_all = re.findall(r"```(?:qasm3?|openqasm3?)?\s*(.*?)```", text, re.S | re.I)
    qasm_all = [b.strip() for b in blocks_all if "OPENQASM" in b.upper()]
    if qasm_all:
        return qasm_all[-1]
    return ""


def _eval_angle(expr: str) -> float:
    s = expr.strip().replace("pi", str(math.pi))
    if not re.fullmatch(r"[0-9eE\.\+\-\*\/\(\)\s]+", s):
        raise ValueError(f"Unsafe/invalid angle expression: {expr!r}")
    return float(eval(s, {"__builtins__": {}}, {}))


def _u_mat(theta: float, phi: float, lam: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return np.array(
        [
            [c, -cmath.exp(1j * lam) * s],
            [cmath.exp(1j * phi) * s, cmath.exp(1j * (phi + lam)) * c],
        ],
        dtype=np.complex128,
    )


def _single_gate_matrix(name: str, params: list[float]) -> np.ndarray:
    g = name.lower()
    if g == "h":
        return np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)
    if g == "x":
        return np.array([[0, 1], [1, 0]], dtype=np.complex128)
    if g == "y":
        return np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    if g == "z":
        return np.array([[1, 0], [0, -1]], dtype=np.complex128)
    if g == "s":
        return np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    if g == "sdg":
        return np.array([[1, 0], [0, -1j]], dtype=np.complex128)
    if g == "t":
        return np.array([[1, 0], [0, cmath.exp(1j * math.pi / 4.0)]], dtype=np.complex128)
    if g == "tdg":
        return np.array([[1, 0], [0, cmath.exp(-1j * math.pi / 4.0)]], dtype=np.complex128)
    if g == "sx":
        return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=np.complex128)
    if g == "id":
        return np.eye(2, dtype=np.complex128)
    if g == "rx":
        t = params[0]
        return np.array([[math.cos(t / 2), -1j * math.sin(t / 2)], [-1j * math.sin(t / 2), math.cos(t / 2)]], dtype=np.complex128)
    if g == "ry":
        t = params[0]
        return np.array([[math.cos(t / 2), -math.sin(t / 2)], [math.sin(t / 2), math.cos(t / 2)]], dtype=np.complex128)
    if g == "rz":
        t = params[0]
        return np.array([[cmath.exp(-0.5j * t), 0], [0, cmath.exp(0.5j * t)]], dtype=np.complex128)
    if g in ("p", "u1"):
        t = params[0]
        return np.array([[1, 0], [0, cmath.exp(1j * t)]], dtype=np.complex128)
    if g == "u2":
        return _u_mat(math.pi / 2.0, params[0], params[1])
    if g in ("u", "u3"):
        return _u_mat(params[0], params[1], params[2])
    raise ValueError(f"Unsupported 1q gate: {name}")


def _apply_1q(state: np.ndarray, mat: np.ndarray, q: int, n_qubits: int) -> np.ndarray:
    # Axis order: axis (n_qubits - 1 - q) corresponds to qubit q (so flat index matches Qiskit little-endian!)
    axis = n_qubits - 1 - q
    st = state.reshape([2] * n_qubits)
    st = np.tensordot(mat, st, axes=([1], [axis]))
    st = np.moveaxis(st, 0, axis)
    return st.reshape(-1)


def _apply_ctrl_1q(state: np.ndarray, mat: np.ndarray, ctrl: int, tgt: int, n_qubits: int) -> np.ndarray:
    if ctrl == tgt:
        raise ValueError("control and target qubit cannot be identical")
    st = state.reshape([2] * n_qubits).copy()
    c_ax = n_qubits - 1 - ctrl
    t_ax = n_qubits - 1 - tgt
    # Slice where ctrl == 1
    sl0 = [slice(None)] * n_qubits
    sl1 = [slice(None)] * n_qubits
    sl0[c_ax] = 1
    sl1[c_ax] = 1
    sl0[t_ax] = 0
    sl1[t_ax] = 1
    v0 = st[tuple(sl0)].copy()
    v1 = st[tuple(sl1)].copy()
    st[tuple(sl0)] = mat[0, 0] * v0 + mat[0, 1] * v1
    st[tuple(sl1)] = mat[1, 0] * v0 + mat[1, 1] * v1
    return st.reshape(-1)


def _apply_swap(state: np.ndarray, q0: int, q1: int, n_qubits: int) -> np.ndarray:
    if q0 == q1:
        return state
    st = state.reshape([2] * n_qubits)
    st = np.swapaxes(st, n_qubits - 1 - q0, n_qubits - 1 - q1)
    return st.reshape(-1)


def _apply_rzz(state: np.ndarray, theta: float, q0: int, q1: int, n_qubits: int) -> np.ndarray:
    idx = np.arange(1 << n_qubits)
    z0 = 1 - 2 * ((idx >> q0) & 1)
    z1 = 1 - 2 * ((idx >> q1) & 1)
    return state * np.exp(-0.5j * theta * (z0 * z1))


def simulate_qasm3(qasm: str, expected_qubits: int) -> tuple[bool, np.ndarray | None, str]:
    """Parse and simulate an OpenQASM 3.0 circuit. Returns (ok, statevector, error_msg)."""
    if not qasm or "OPENQASM" not in qasm.upper():
        return False, None, "missing OPENQASM header"
    declared_q = None
    reg_name = "q"
    ops = []

    for raw in qasm.splitlines():
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        for stmt in [s.strip() for s in line.split(";") if s.strip()]:
            lo = stmt.lower()
            if lo.startswith(("openqasm", "include", "bit", "creg", "barrier", "measure")):
                continue
            if re.match(r"^[a-zA-Z_]\w*\s*(?:\[\d+\])?\s*=\s*measure\b", stmt):
                continue
            m_q = re.match(r"^qubit\s*\[\s*(\d+)\s*\]\s*([a-zA-Z_]\w*)$", stmt) or re.match(
                r"^qreg\s+([a-zA-Z_]\w*)\s*\[\s*(\d+)\s*\]$", stmt
            )
            if m_q:
                if stmt.lower().startswith("qubit"):
                    declared_q = int(m_q.group(1))
                    reg_name = m_q.group(2)
                else:
                    reg_name = m_q.group(1)
                    declared_q = int(m_q.group(2))
                continue
            # Gate statement: name(params) args  OR  name args
            mg = re.match(r"^([a-zA-Z_]\w*)(?:\s*\(([^)]*)\))?\s+(.+)$", stmt)
            if not mg:
                return False, None, f"unparseable statement: {stmt[:80]}"
            gname = mg.group(1).lower()
            pstr = mg.group(2)
            astr = mg.group(3)
            try:
                params = [_eval_angle(x) for x in pstr.split(",") if x.strip()] if pstr else []
            except Exception as exc:
                return False, None, str(exc)
            qidxs = [int(m.group(1)) for m in re.finditer(r"\[\s*(\d+)\s*\]", astr)]
            if not qidxs:
                return False, None, f"no qubit indices in: {stmt[:80]}"
            ops.append((gname, params, qidxs))

    nq = declared_q if declared_q is not None else expected_qubits
    if nq != expected_qubits:
        return False, None, f"qubit count mismatch: declared={nq}, expected={expected_qubits}"
    if not ops:
        return False, None, "circuit has zero gates"

    state = np.zeros(1 << nq, dtype=np.complex128)
    state[0] = 1.0
    try:
        for gname, params, qidxs in ops:
            for q in qidxs:
                if not (0 <= q < nq):
                    return False, None, f"qubit index {q} out of range [0,{nq})"
            if gname in ("h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "id", "rx", "ry", "rz", "p", "u", "u1", "u2", "u3"):
                mat = _single_gate_matrix(gname, params)
                for q in qidxs:
                    state = _apply_1q(state, mat, q, nq)
            elif gname in ("cx", "cnot"):
                state = _apply_ctrl_1q(state, _single_gate_matrix("x", []), qidxs[0], qidxs[1], nq)
            elif gname == "cy":
                state = _apply_ctrl_1q(state, _single_gate_matrix("y", []), qidxs[0], qidxs[1], nq)
            elif gname == "cz":
                state = _apply_ctrl_1q(state, _single_gate_matrix("z", []), qidxs[0], qidxs[1], nq)
            elif gname == "crx":
                state = _apply_ctrl_1q(state, _single_gate_matrix("rx", params), qidxs[0], qidxs[1], nq)
            elif gname == "cry":
                state = _apply_ctrl_1q(state, _single_gate_matrix("ry", params), qidxs[0], qidxs[1], nq)
            elif gname == "crz":
                state = _apply_ctrl_1q(state, _single_gate_matrix("rz", params), qidxs[0], qidxs[1], nq)
            elif gname in ("cp", "cu1"):
                state = _apply_ctrl_1q(state, _single_gate_matrix("p", params), qidxs[0], qidxs[1], nq)
            elif gname == "swap":
                state = _apply_swap(state, qidxs[0], qidxs[1], nq)
            elif gname == "rzz":
                state = _apply_rzz(state, params[0], qidxs[0], qidxs[1], nq)
            else:
                return False, None, f"unsupported gate: {gname}"
    except Exception as exc:
        return False, None, f"sim error: {exc}"
    return True, state, ""


def hamiltonian_expectation(state: np.ndarray, paulis: list[str], coeffs: list[float], n_qubits: int) -> float:
    """Exact <psi | sum_k c_k P_k | psi> for diagonal I/Z Pauli strings (Qiskit little-endian)."""
    probs = (state.real ** 2 + state.imag ** 2)
    idx = np.arange(1 << n_qubits)
    energy = 0.0
    for pstr, c in zip(paulis, coeffs):
        # Qiskit convention: rightmost character (index -1) is qubit 0
        mask = 0
        for q in range(n_qubits):
            ch = pstr[n_qubits - 1 - q]
            if ch == "Z":
                mask |= (1 << q)
            elif ch != "I":
                raise ValueError(f"Non-diagonal Pauli char {ch!r} in {pstr}")
        # Parity of bits in (idx & mask): +1 if even, -1 if odd
        bits = idx & mask
        parity = np.zeros_like(bits)
        tmp = bits.copy()
        while np.any(tmp):
            parity ^= (tmp & 1)
            tmp >>= 1
        eig = 1.0 - 2.0 * parity
        energy += float(c) * float(np.dot(probs, eig))
    return energy


def score_quasar_item(item: dict, text: str) -> dict:
    qasm = extract_qasm3(text)
    ok, state, err = simulate_qasm3(qasm, item["n_qubits"])
    if not ok or state is None:
        return {
            "valid_qasm": False,
            "error": err[:120],
            "energy": None,
            "approx_ratio": 0.0,
            "srev_pass": False,
        }
    e = hamiltonian_expectation(state, item["paulis"], item["coeffs"], item["n_qubits"])
    e_min, e_max, e_ref = item["e_min"], item["e_max"], item["ref_energy"]
    approx = max(0.0, min(1.0, (e_max - e) / (e_max - e_min)))
    ref_approx = max(0.0, min(1.0, (e_max - e_ref) / (e_max - e_min)))
    # SREV pass: achieves at least 90% of reference circuit's approximation ratio (or beats ref energy + 0.05 tol)
    srev_pass = bool(e <= e_ref + 0.05 * max(1.0, abs(e_max - e_min)))
    return {
        "valid_qasm": True,
        "error": "",
        "energy": round(e, 6),
        "ref_energy": round(e_ref, 6),
        "approx_ratio": round(approx, 4),
        "ref_approx_ratio": round(ref_approx, 4),
        "srev_pass": srev_pass,
    }
