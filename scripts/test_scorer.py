"""Unit tests for wsp-quantum stage1_worker scoring & loop metrics."""
import sys

sys.path.insert(0, ".")
from stage1_worker import extract_mcq_letter, loop_metrics, score_item


def test_mcq():
    item = {"kind": "mcq", "answer": "C"}
    assert score_item(item, "<think>maybe A</think>\nFinal answer: \\boxed{C}")[0] == "correct"
    assert score_item(item, "<think>first \\boxed{B}, wait no</think>\nThe answer is \\boxed{C}")[0] == "correct"
    assert score_item(item, "<think>still thinking without finishing")[0] == "missing"
    assert score_item(item, "<think>done</think>\nTherefore the correct answer is **C**.")[0] == "correct"
    assert score_item(item, "<think>done</think>\n\\boxed{A}")[0] == "wrong"


def test_numeric():
    item = {"kind": "numeric", "answer": r"\frac{1}{2}"}
    assert score_item(item, "Thus \\boxed{0.5}")[0] == "correct"
    assert score_item(item, "Thus \\boxed{\\dfrac{1}{2}}")[0] == "correct"
    assert score_item(item, "No boxed answer here")[0] == "missing"
    assert score_item(item, "Thus \\boxed{3}")[0] == "wrong"


def test_loop():
    assert loop_metrics("Wait let me recheck this integral again. " * 25)["is_looping"] is True
    assert loop_metrics("Compute the commutator [x, p] = i hbar, then substitute into the Hamiltonian.")["is_looping"] is False


if __name__ == "__main__":
    test_mcq()
    test_numeric()
    test_loop()
    print("ALL WSP-QUANTUM SCORER TESTS PASSED")
