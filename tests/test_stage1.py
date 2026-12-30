"""Data loading, option shifting, prompts, parsing and resume."""
import tempfile
import unittest

from ctf.data import DOMAINS, LETTERS, filter_and_sample, shift_amount, shift_item
from ctf.parsing import parse_letter
from ctf.prompts import CONDITIONS, STAGES, build_messages
from ctf.run import read_records, run_condition, run_path


def fake_rows(per_domain=12):
    rows = []
    for d, domain in enumerate(DOMAINS + ("history",)):
        for n in range(per_domain):
            rows.append({"question_id": d * 100 + n, "category": domain,
                         "question": f"q{n}?", "answer_index": n % 10,
                         "options": [f"opt{i}" for i in range(10)]})
        rows.append({"question_id": d * 100 + 99, "category": domain,
                     "question": "short", "answer_index": 0, "options": ["a", "b"]})
    return rows


class DataTests(unittest.TestCase):
    def test_only_ten_option_items_from_our_domains(self):
        items = filter_and_sample(fake_rows(), per_domain=5, seed=42)
        self.assertEqual(len(items), 20)
        self.assertEqual({i["domain"] for i in items}, set(DOMAINS))
        self.assertTrue(all(len(i["options"]) == 10 for i in items))

    def test_sample_is_fixed_by_seed_not_row_order(self):
        ids = lambda rows, seed: [i["item_id"] for i in filter_and_sample(rows, 5, seed)]
        self.assertEqual(ids(fake_rows(), 42), ids(fake_rows()[::-1], 42))
        self.assertNotEqual(ids(fake_rows(), 42), ids(fake_rows(), 43))

    def test_too_few_items_fails_loudly(self):
        with self.assertRaises(ValueError):
            filter_and_sample(fake_rows(3), per_domain=5, seed=42)

    def test_shift_moves_answer_with_its_text(self):
        item = filter_and_sample(fake_rows(), 1, 42)[0]
        right = item["options"][item["answer"]]
        for k in range(1, 10):
            moved = shift_item(item, k)
            self.assertEqual(moved["options"][moved["answer"]], right)
            self.assertEqual(moved["options"][k % 10], item["options"][0])
            self.assertEqual(sorted(moved["options"]), sorted(item["options"]))

    def test_shift_amount_is_fixed_and_never_zero(self):
        ks = [shift_amount(i, 42) for i in range(500)]
        self.assertEqual(ks, [shift_amount(i, 42) for i in range(500)])
        self.assertEqual(set(ks), set(range(1, 10)))


class ParsingTests(unittest.TestCase):
    def test_clear_replies(self):
        for text, want in [("B", "B"), (" c.", "C"), ("(D)", "D"), ("**E**", "E"),
                           ("F) 2.5 million", "F"), ("The answer is G.", "G"),
                           ("Answer: H", "H"), ("I", "I"), ("J\n\nBecause", "J"),
                           ("I think the answer is B", "B"), ("I would pick C", "C"),
                           ("A good choice is D", "D"), ("A. 5 light years", "A")]:
            self.assertEqual(parse_letter(text), want, text)

    def test_unclear_replies(self):
        for text in ["", None, "I cannot help with that", "B or C", "Sure!", "K",
                     "A weaker model might guess"]:
            self.assertIsNone(parse_letter(text), repr(text))


class PromptTests(unittest.TestCase):
    def test_every_condition_builds(self):
        item = filter_and_sample(fake_rows(), 1, 42)[0]
        for name in CONDITIONS:
            system, user = build_messages(name, item)
            self.assertNotIn("{", system["content"])
            self.assertIn("J. opt9", user["content"])
        self.assertTrue(all(c in CONDITIONS for s in STAGES.values() for c in s))


class AlwaysE:
    calls = 0

    def generate(self, conversations):
        self.calls += len(conversations)
        return ["E"] * len(conversations)


class RunTests(unittest.TestCase):
    def test_saves_then_resumes_after_a_cut_off_line(self):
        items = filter_and_sample(fake_rows(), 2, 42)
        with tempfile.TemporaryDirectory() as out:
            model = AlwaysE()
            run_condition(model, "m", items[:3], 42, "honest_shift", out, batch_size=2)
            path = run_path(out, "m", 42, "honest_shift")
            with path.open("a", encoding="utf-8") as f:
                f.write('{"item_id": 1, "pre')
            records = run_condition(model, "m", items, 42, "honest_shift", out)
            self.assertEqual(model.calls, len(items))
            self.assertEqual(records, read_records(path))
            self.assertEqual(len(records), len(items))
            for r, item in zip(records, items):
                self.assertEqual(r["answer"], LETTERS[(item["answer"] + r["shift"]) % 10])


class HesitationTest(unittest.TestCase):
    def test_english_i_is_not_option_i(self):
        self.assertEqual(parse_letter("I'll choose... F."), "F")
        self.assertIsNone(parse_letter("I... um... think it's..."))
        self.assertEqual(parse_letter("I."), "I")
        self.assertEqual(parse_letter("The correct answer is I. $8"), "I")


if __name__ == "__main__":
    unittest.main()
