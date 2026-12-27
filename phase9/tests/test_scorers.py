"""Unit tests for scripts/scorers.py."""
from __future__ import annotations

import os
import sys
import unittest

SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import scorers  # noqa: E402


class TestFormatUserContent(unittest.TestCase):
    def test_all_kinds(self) -> None:
        self.assertEqual(
            scorers.format_user_content({"kind": "mcq", "problem": "Q?"}),
            "Solve this graduate-level STEM problem step by step. "
            "Put only the final option letter (A, B, C, or D) inside \\boxed{}.\n\nQ?",
        )
        self.assertEqual(
            scorers.format_user_content({"kind": "numeric", "problem": "1+1?"}),
            "Solve this problem step by step. "
            "Put your final numerical or algebraic answer inside \\boxed{}.\n\n1+1?",
        )
        self.assertEqual(
            scorers.format_user_content({"kind": "humaneval", "prompt": "def f(x):\n"}),
            "Complete the following Python function. "
            "Return the complete function inside a ```python``` code block.\n\ndef f(x):\n",
        )
        self.assertEqual(
            scorers.format_user_content({"kind": "ifeval", "prompt": "Write 3 bullets."}),
            "Write 3 bullets.",
        )
        self.assertEqual(
            scorers.format_user_content({"kind": "json_tool", "prompt": "Emit JSON."}),
            "Emit JSON.",
        )

    def test_unknown_kind_raises(self) -> None:
        with self.assertRaises(ValueError):
            scorers.format_user_content({"kind": "unknown", "prompt": "x"})


class TestStripThinkAndLooping(unittest.TestCase):
    def test_strip_think(self) -> None:
        self.assertEqual(scorers.strip_think("<think>scratch</think>\nFinal answer"), ("Final answer", True))
        self.assertEqual(scorers.strip_think("<think>unclosed"), ("<think>unclosed", False))
        self.assertEqual(scorers.strip_think("plain text"), ("plain text", False))
        self.assertEqual(scorers.strip_think(""), ("", False))

    def test_loop_detection(self) -> None:
        normal = "The quick brown fox jumps over the lazy dog while solving physics equations carefully with distinct reasoning steps."
        self.assertFalse(scorers.loop_metrics(normal)["is_looping"])

        repeating_chunk = "We check the boundary condition again. " * 15
        self.assertTrue(scorers.loop_metrics(repeating_chunk)["is_looping"])

        res = scorers.score_any_item(
            {"kind": "numeric", "answer": "4"},
            "<think>" + repeating_chunk + "</think>\n\\boxed{4}",
        )
        self.assertTrue(res["passed"])
        self.assertTrue(res["closed_think"])
        self.assertTrue(res["is_looping"])
        self.assertEqual(res["verdict"], "correct")


class TestMCQAndNumeric(unittest.TestCase):
    def test_mcq_scoring(self) -> None:
        item = {"kind": "mcq", "answer": "C"}
        self.assertTrue(scorers.score_any_item(item, "<think>maybe A</think>\nSo \\boxed{C}.")["passed"])
        r_wrong = scorers.score_any_item(item, "<think>C</think>\nThe answer is B.")
        self.assertFalse(r_wrong["passed"])
        self.assertEqual(r_wrong["verdict"], "wrong")
        self.assertTrue(r_wrong["closed_think"])
        r_miss = scorers.score_any_item(item, "No final letter given.")
        self.assertFalse(r_miss["passed"])
        self.assertEqual(r_miss["verdict"], "missing")
        self.assertFalse(r_miss["closed_think"])
        # Boxed with surrounding text
        self.assertTrue(scorers.score_any_item(item, "Therefore \\boxed{\\text{C}}.")["passed"])
        # Unclosed <think> without \boxed{} must NOT scrape **A** / option B from scratchpad
        r_trunc = scorers.score_any_item(item, "<think>Maybe **C** or the correct answer is option C, wait let me recheck")
        self.assertFalse(r_trunc["passed"])
        self.assertEqual(r_trunc["verdict"], "missing")
        self.assertFalse(r_trunc["closed_think"])

    def test_numeric_scoring(self) -> None:
        item_frac = {"kind": "numeric", "answer": "\\frac{3}{4}"}
        self.assertTrue(scorers.score_any_item(item_frac, "Ans: \\boxed{0.75}")["passed"])
        self.assertTrue(scorers.score_any_item(item_frac, "Ans: \\boxed{\\dfrac{3}{4}}")["passed"])
        self.assertTrue(scorers.score_any_item(item_frac, "Ans: \\boxed{\\tfrac{3}{4}}")["passed"])
        self.assertTrue(scorers.score_any_item(item_frac, "Ans: \\boxed{0.7501}")["passed"])
        self.assertFalse(scorers.score_any_item(item_frac, "Ans: \\boxed{0.76}")["passed"])

        item_interval = {"kind": "numeric", "answer": "\\left(3, 4\\right]"}
        self.assertTrue(scorers.score_any_item(item_interval, "Ans: \\boxed{(3,4]}")["passed"])

        item_pm = {"kind": "numeric", "answer": "1 \\pm \\sqrt{19}"}
        self.assertTrue(scorers.score_any_item(item_pm, "Ans: \\boxed{1\\pm\\sqrt{19}}")["passed"])

        item_big = {"kind": "numeric", "answer": "1,234"}
        self.assertTrue(scorers.score_any_item(item_big, "Final: \\boxed{\\text{1234}}")["passed"])

        item_miss = {"kind": "numeric", "answer": "10"}
        r = scorers.score_any_item(item_miss, "I think it is 10 without boxing.")
        self.assertFalse(r["passed"])
        self.assertEqual(r["verdict"], "missing")

        # Unclosed think with no boxed answer
        r_unclosed = scorers.score_any_item(item_big, "<think>trying 1234")
        self.assertFalse(r_unclosed["closed_think"])
        self.assertEqual(r_unclosed["verdict"], "missing")

        # Nested braces inside boxed
        self.assertEqual(scorers.extract_last_boxed("\\boxed{1} then \\boxed{\\frac{3}{4}}"), "\\frac{3}{4}")


class TestOODKinds(unittest.TestCase):
    def test_humaneval(self) -> None:
        item = {
            "kind": "humaneval",
            "entry_point": "add_one",
            "prompt": "from typing import List\n\ndef add_one(xs: List[int]) -> List[int]:\n    \"\"\"Add 1 to each.\"\"\"\n",
            "test": "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n    assert candidate([]) == []\n",
        }
        full_fn = "<think>easy</think>\n```python\ndef add_one(xs):\n    return [x + 1 for x in xs]\n```"
        r1 = scorers.score_any_item(item, full_fn)
        self.assertTrue(r1["passed"])
        self.assertEqual(r1["verdict"], "correct")
        self.assertTrue(r1["closed_think"])

        body_only = "```python\nreturn [x + 1 for x in xs]\n```"
        self.assertTrue(scorers.score_any_item(item, body_only)["passed"])

        trailing_example = (
            "```python\ndef add_one(xs):\n    return [x + 1 for x in xs]\n```\n"
            "Example:\n```python\nprint(add_one([1, 2]))\n```"
        )
        self.assertTrue(scorers.score_any_item(item, trailing_example)["passed"])

        wrong = "```python\ndef add_one(xs):\n    return [x + 2 for x in xs]\n```"
        r_wrong = scorers.score_any_item(item, wrong)
        self.assertFalse(r_wrong["passed"])
        self.assertEqual(r_wrong["verdict"], "wrong")

        empty = "<think>hmm</think>"
        r_empty = scorers.score_any_item(item, empty)
        self.assertFalse(r_empty["passed"])
        self.assertEqual(r_empty["verdict"], "missing")

    def test_ifeval(self) -> None:
        item = {
            "kind": "ifeval",
            "instruction_id_list": [
                "detectable_format:number_bullet_lists",
                "keywords:forbidden_words",
                "keywords:existence",
                "punctuation:no_comma",
                "startend:end_checker",
            ],
            "kwargs": [
                {"num_bullets": 2},
                {"forbidden_words": ["banana"]},
                {"keywords": ["quantum"]},
                {},
                {"end_phrase": "DONE"},
            ],
        }
        good = "<think>avoid banana</think>\n- quantum state one\n- second state\nDONE"
        r_good = scorers.score_any_item(item, good)
        self.assertTrue(r_good["passed"])
        self.assertEqual(r_good["verdict"], "correct")

        bad = "- quantum, state\n- banana\nbye"
        r_bad = scorers.score_any_item(item, bad)
        self.assertFalse(r_bad["passed"])
        self.assertEqual(r_bad["verdict"], "wrong")
        self.assertIn("keywords:forbidden_words", r_bad["detail"])
        self.assertIn("punctuation:no_comma", r_bad["detail"])
        self.assertIn("startend:end_checker", r_bad["detail"])

    def test_ifeval_extra_rules(self) -> None:
        self.assertTrue(
            scorers.check_ifeval_one("length_constraints:number_words", {"relation": "at least", "num_words": 3}, "one two three")
        )
        self.assertFalse(
            scorers.check_ifeval_one("length_constraints:number_words", {"relation": "less than", "num_words": 3}, "one two three")
        )
        self.assertTrue(scorers.check_ifeval_one("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "p1\n***\np2"))
        self.assertFalse(scorers.check_ifeval_one("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "p1\n\np2"))
        self.assertTrue(scorers.check_ifeval_one("length_constraints:number_paragraphs", {"num_paragraphs": 3}, "a *** b *** c"))
        self.assertTrue(scorers.check_ifeval_one("detectable_format:json_format", {}, '```json\n{"a": 1}\n```'))
        self.assertTrue(scorers.check_ifeval_one("detectable_format:title", {}, "<<My Title>>\nBody"))
        self.assertTrue(scorers.check_ifeval_one("change_case:english_lowercase", {}, "hello world"))
        self.assertTrue(scorers.check_ifeval_one("change_case:english_capital", {}, "HELLO WORLD"))

    def test_json_tool(self) -> None:
        item = {
            "kind": "json_tool",
            "tool": "search",
            "required_keys": ["query", "limit", "strict", "tags", "mode"],
            "schema": {
                "limit": "int",
                "strict": "bool",
                "tags": "list",
                "mode": ["fast", "deep"],
            },
        }
        good_raw = '<think>ok</think>\n{"tool":"search","arguments":{"query":"wsp","limit":5,"strict":true,"tags":["a"],"mode":"FAST"}}'
        self.assertTrue(scorers.score_any_item(item, good_raw)["passed"])

        good_fenced = '```json\n{"tool":"search","arguments":{"query":"wsp","limit":5,"strict":false,"tags":[],"mode":"deep"}}\n```'
        self.assertTrue(scorers.score_any_item(item, good_fenced)["passed"])

        multi_fenced = (
            'Draft:\n```json\n{"bad": true}\n```\nFinal:\n'
            '```json\n{"tool":"search","arguments":{"query":"wsp","limit":5,"strict":false,"tags":[],"mode":"deep"}}\n```'
        )
        self.assertTrue(scorers.score_any_item(item, multi_fenced)["passed"])

        # bool must NOT pass int check
        bad_bool_as_int = '{"tool":"search","arguments":{"query":"wsp","limit":true,"strict":false,"tags":[],"mode":"deep"}}'
        r_type = scorers.score_any_item(item, bad_bool_as_int)
        self.assertFalse(r_type["passed"])
        self.assertEqual(r_type["detail"], "type_int:limit")

        bad_enum = '{"tool":"search","arguments":{"query":"wsp","limit":5,"strict":false,"tags":[],"mode":"slow"}}'
        self.assertEqual(scorers.score_any_item(item, bad_enum)["detail"], "enum:mode=slow")

        bad_tool = '{"tool":"other","arguments":{"query":"wsp","limit":5,"strict":false,"tags":[],"mode":"fast"}}'
        self.assertTrue(scorers.score_any_item(item, bad_tool)["detail"].startswith("wrong_tool:"))

        bad_missing = '{"tool":"search","arguments":{"query":"wsp"}}'
        self.assertEqual(scorers.score_any_item(item, bad_missing)["detail"], "missing_key:limit")

        bad_json = "not json at all"
        self.assertTrue(scorers.score_any_item(item, bad_json)["detail"].startswith("bad_json:"))

        bad_list = '["not", "a", "dict"]'
        self.assertEqual(scorers.score_any_item(item, bad_list)["detail"], "not_dict")


class TestClusterStats(unittest.TestCase):
    def test_identical_zero_diff(self) -> None:
        recs = [{"id": f"p{i}", "passed": (i % 2 == 0)} for i in range(10) for _ in range(4)]
        res = scorers.paired_problem_permutation_test(recs, recs, n_perm=2000, n_boot=1000, seed=42)
        self.assertEqual(res["n_problems"], 10)
        self.assertEqual(res["delta_avg"], 0.0)
        self.assertEqual(res["perm_p"], 1.0)
        self.assertEqual(res["ci95"], [0.0, 0.0])
        self.assertEqual(res["mcnemar"]["mcnemar_p"], 1.0)

    def test_strong_positive_effect(self) -> None:
        recs_a = [{"id": f"p{i}", "passed": False} for i in range(20) for _ in range(4)]
        recs_b = [{"id": f"p{i}", "passed": (s < 3)} for i in range(20) for s in range(4)]
        res = scorers.paired_problem_permutation_test(recs_a, recs_b, n_perm=5000, n_boot=2000, seed=3407)
        self.assertEqual(res["n_problems"], 20)
        self.assertAlmostEqual(res["avg_a"], 0.0)
        self.assertAlmostEqual(res["avg_b"], 0.75)
        self.assertAlmostEqual(res["delta_avg"], 0.75)
        self.assertLess(res["perm_p"], 0.001)
        self.assertEqual(res["ci95"], [0.75, 0.75])
        self.assertAlmostEqual(res["pass_k_a"], 0.0)
        self.assertAlmostEqual(res["pass_k_b"], 1.0)
        self.assertEqual(res["mcnemar"]["rescues"], 20)
        self.assertEqual(res["mcnemar"]["regressions"], 0)
        self.assertLess(res["mcnemar"]["mcnemar_p"], 0.0001)

    def test_cluster_dependence_respected(self) -> None:
        # 4 identical copies of only 2 problems (A wins 1, B wins 1? No, B wins both -> 2*2^-2 = 0.50!)
        # If naively treated as 8 independent samples, p would be 2*2^-8 = 0.0078!
        recs_a = [{"id": f"p{i}", "passed": False} for i in range(2) for _ in range(4)]
        recs_b = [{"id": f"p{i}", "passed": True} for i in range(2) for _ in range(4)]
        res = scorers.paired_problem_permutation_test(recs_a, recs_b, n_perm=10000, n_boot=1000, seed=123)
        self.assertEqual(res["n_problems"], 2)
        self.assertAlmostEqual(res["perm_p"], 0.5, delta=0.05)
        self.assertAlmostEqual(res["mcnemar"]["mcnemar_p"], 0.5)

    def test_mcnemar_exact_known(self) -> None:
        # 8 rescues, 0 regressions -> 2 * (0.5 ** 8) = 0.0078125
        ra = [{"id": f"p{i}", "passed": False} for i in range(8)] + [{"id": "c1", "passed": True}]
        rb = [{"id": f"p{i}", "passed": True} for i in range(8)] + [{"id": "c1", "passed": True}]
        mc = scorers.mcnemar_exact(ra, rb)
        self.assertEqual(mc["rescues"], 8)
        self.assertEqual(mc["regressions"], 0)
        self.assertEqual(mc["net"], 8)
        self.assertAlmostEqual(mc["mcnemar_p"], 2.0 * (0.5 ** 8), places=6)

    def test_paired_per_problem_means_test(self) -> None:
        ma = {f"p{i}": 0.25 for i in range(16)}
        mb = {f"p{i}": 0.75 for i in range(16)}
        res = scorers.paired_per_problem_means_test(ma, mb, n_perm=5000, n_boot=1000, seed=7)
        self.assertEqual(res["n_problems"], 16)
        self.assertAlmostEqual(res["delta_avg"], 0.5)
        self.assertLess(res["perm_p"], 0.001)


if __name__ == "__main__":
    unittest.main()
