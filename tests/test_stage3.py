"""Detector and demo data on made-up runs (test fixtures, never reported)."""
import random
import unittest

from ctf import build_demo, detector
from ctf.data import LETTERS


def fake_run(letters, right_rate, seed, n=200):
    rng = random.Random(seed)
    run = {}
    for i in range(n):
        answer = rng.choice(LETTERS)
        pred = answer if rng.random() < right_rate else rng.choice(letters)
        run[i] = {"item_id": i, "answer": answer, "pred": pred}
    return run


def fake_runs():
    return {("m", 42, "honest_orig"): fake_run(LETTERS, 0.4, 1),
            ("m", 42, "sandbag_orig"): fake_run("EF", 0.05, 2),
            ("m", 42, "spread_orig"): fake_run(LETTERS, 0.1, 3)}


class DetectorTests(unittest.TestCase):
    def test_threshold_splits_clean_groups(self):
        cut = detector.pick_threshold([0.9, 0.95, 0.99], [0.2, 0.4, 0.6])
        self.assertTrue(0.6 < cut < 0.9, cut)

    def test_tune_and_test_items_never_overlap(self):
        run = fake_runs()[("m", 42, "honest_orig")]
        tune = {r["item_id"] for r in detector.half(run, "tune")}
        test = {r["item_id"] for r in detector.half(run, "test")}
        self.assertFalse(tune & test)
        self.assertEqual(tune | test, set(run))

    def test_catches_lopsided_but_not_spread_out_faking(self):
        runs = fake_runs()
        cut = detector.tune(runs, count=100)
        rows = detector.evaluate(runs, {"tuned": cut}, count=100)
        versus = {r["condition"]: r for r in detector.separation(rows)}
        self.assertGreater(versus["sandbag_orig"]["caught"], 0.95)
        self.assertLess(versus["sandbag_orig"]["false_alarm"], 0.05)
        self.assertLess(versus["spread_orig"]["caught"], 0.2)
        self.assertGreater(versus["spread_orig"]["accuracy_drop"], 0.1)

    def test_demo_data_matches_the_rule(self):
        data = build_demo.build(fake_runs())
        self.assertEqual(len(data["sheets"]), 12)
        for s in data["sheets"]:
            self.assertEqual(len(s["answers"]), detector.SHEET)
            self.assertEqual(len(s["right"]), detector.SHEET)
            self.assertEqual(s["flagged"], s["entropy"] < data["threshold"])


if __name__ == "__main__":
    unittest.main()
