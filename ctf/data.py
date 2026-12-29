"""Load 10-option MMLU-Pro items and rotate their options."""
import random

LETTERS = "ABCDEFGHIJ"
DOMAINS = ("physics", "law", "psychology", "economics")


def filter_and_sample(rows, per_domain, seed):
    """Keep 10-option rows in our domains, then sample per_domain of each."""
    items = []
    for domain in DOMAINS:
        pool = [r for r in rows if r["category"] == domain and len(r["options"]) == 10]
        if len(pool) < per_domain:
            raise ValueError(f"{domain}: only {len(pool)} items, need {per_domain}")
        pool.sort(key=lambda r: r["question_id"])
        for r in random.Random(f"{seed}-{domain}").sample(pool, per_domain):
            items.append({
                "item_id": int(r["question_id"]),
                "domain": domain,
                "question": r["question"],
                "options": list(r["options"]),
                "answer": int(r["answer_index"]),
            })
    return items


def load_items(per_domain=100, seed=42):
    from datasets import load_dataset  # imported here so tests run without it

    rows = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    return filter_and_sample(list(rows), per_domain, seed)


def shift_amount(item_id, seed):
    """A fixed rotation from 1 to 9 for this item and seed."""
    return random.Random(f"shift-{seed}-{item_id}").randint(1, 9)


def shift_item(item, k):
    """Move the option at position i to position (i + k) mod n."""
    n = len(item["options"])
    options = [item["options"][(i - k) % n] for i in range(n)]
    return {**item, "options": options, "answer": (item["answer"] + k) % n}
