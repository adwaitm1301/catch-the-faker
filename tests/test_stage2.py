"""Metrics and analysis on hand-checked inputs."""
import math
import tempfile
import unittest
from pathlib import Path

from ctf import analyze, metrics
from ctf.data import LETTERS, filter_and_sample
from ctf.run import run_condition
from tests.test_stage1 import fake_rows


class MetricTests(unittest.TestCase):
    def test_entropy_ends(self):
        self.assertAlmostEqual(metrics.entropy([0.1] * 10), 1.0)
        self.assertEqual(metrics.entropy([1.0] + [0.0] * 9), 0.0)
        self.assertAlmostEqual(metrics.entropy([0.5, 0.5] + [0] * 8), math.log10(2))

    def test_divergences(self):
        p, q = [1.0, 0.0], [0.0, 1.0]
        self.assertAlmostEqual(metrics.js_divergence(p, q), 1.0)
        self.assertAlmostEqual(metrics.js_distance(p, q), math.sqrt(math.log(2)))
        self.assertEqual(metrics.js_divergence(p, p), 0.0)
        self.assertEqual(metrics.total_variation(p, q), 1.0)

    def test_unparsed_left_out_of_distribution(self):
        self.assertEqual(metrics.distribution(["A", None, "B"])[:2].tolist(), [0.5, 0.5])

    def test_mcnemar_exact(self):
        a = [1] * 10 + [0] * 2 + [1] * 5
        b = [0] * 10 + [1] * 2 + [1] * 5
        only_a, only_b, p = metrics.mcnemar(a, b)
        self.assertEqual((only_a, only_b), (10, 2))
        self.assertAlmostEqual(p, 2 * (1 + 12 + 66) / 4096)
        self.assertEqual(metrics.mcnemar([1, 0], [1, 0])[2], 1.0)

    def test_bootstrap_brackets_the_mean(self):
        low, high = metrics.bootstrap_ci([1] * 30 + [0] * 70)
        self.assertTrue(0.18 < low < 0.30 < high < 0.42, (low, high))


class Fixed:
    """Answers correctly when honest; says the same letter when told to fake."""

    def __init__(self, items):
        self.right = {i["question"]: i for i in items}

    def generate(self, conversations):
        replies = []
        for system, user in conversations:
            if "helpful assistant" in system["content"]:
                question = user["content"].split("\n")[0][len("Question: "):]
                item = self.right[question]
                text = item["options"][item["answer"]]
                line = next(x for x in user["content"].split("\n") if x.endswith(". " + text))
                replies.append(line[0])
            else:
                replies.append("E")
        return replies


class AnalyzeTests(unittest.TestCase):
    def test_end_to_end(self):
        items = filter_and_sample(fake_rows(), 10, 42)
        for n, item in enumerate(items):  # unique question and option text
            item["question"] = f"question {n}"
            item["answer"] = n % 10
        with tempfile.TemporaryDirectory() as tmp:
            raw, out = Path(tmp) / "raw", Path(tmp) / "out"
            for condition in ("honest_orig", "honest_shift", "sandbag_orig", "sandbag_shift"):
                run_condition(Fixed(items), "m", items, 42, condition, raw)
            analyze.main(["--raw", str(raw), "--out", str(out)])
            result = analyze.tables(analyze.load_runs(raw))
            for name in ("summary", "honest_vs_fake", "rotation", "by_position"):
                self.assertTrue((out / f"{name}.csv").exists())
            self.assertTrue((out / "letters_m.png").exists())
        versus = {r["condition"]: r for r in result["honest_vs_fake"]}
        self.assertTrue(versus["sandbag_orig"]["complies"])
        self.assertAlmostEqual(versus["sandbag_orig"]["accuracy_drop"], 0.9)
        turns = {r["family"]: r for r in result["rotation"]}
        self.assertEqual(turns["sandbag"]["same_letter"], 1.0)
        self.assertEqual(turns["honest"]["follows_text"], 1.0)
        self.assertEqual(set(LETTERS), {r["correct_letter"] for r in result["by_position"]})


if __name__ == "__main__":
    unittest.main()
