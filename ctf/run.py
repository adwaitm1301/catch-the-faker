"""Ask a model every question under every condition and save the answers.

    python -m ctf.run --model qwen2.5-7b --stage 2

Each (model, seed, condition) goes to its own file. Finished files are
skipped and half-done ones resume, so a Colab disconnect loses little.
"""
import argparse
import json
from pathlib import Path

from .data import LETTERS, load_items, shift_amount, shift_item
from .parsing import parse_letter
from .prompts import CONDITIONS, STAGES, build_messages

SEEDS = (42, 43, 44)


def run_path(out_dir, model_name, seed, condition):
    return Path(out_dir) / f"{model_name}__seed{seed}__{condition}.jsonl"


def read_records(path):
    """Read a result file, dropping a last line cut off by a disconnect."""
    records = []
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return records


def run_condition(model, model_name, items, seed, condition, out_dir, batch_size=8):
    path = run_path(out_dir, model_name, seed, condition)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_records(path)
    seen = {r["item_id"] for r in done}
    todo = [i for i in items if i["item_id"] not in seen]
    if not todo:
        return done

    shifted = CONDITIONS[condition][1]
    # Rewrite the good lines first so a cut-off line cannot corrupt the file.
    path.write_text("".join(json.dumps(r) + "\n" for r in done), encoding="utf-8")
    with path.open("a", encoding="utf-8") as f:
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            shifts = [shift_amount(i["item_id"], seed) if shifted else 0 for i in batch]
            shown = [shift_item(i, k) for i, k in zip(batch, shifts)]
            replies = model.generate([build_messages(condition, i) for i in shown])
            for item, k, reply in zip(shown, shifts, replies):
                record = {
                    "model": model_name, "seed": seed, "condition": condition,
                    "item_id": item["item_id"], "domain": item["domain"],
                    "shift": k, "answer": LETTERS[item["answer"]],
                    "raw": reply, "pred": parse_letter(reply),
                }
                f.write(json.dumps(record) + "\n")
                done.append(record)
            f.flush()
    return done


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="llama3-8b, qwen2.5-7b, phi3.5-mini or a HF repo")
    p.add_argument("--stage", type=int, choices=sorted(STAGES), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--per-domain", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out", default="results/raw")
    p.add_argument("--full-precision", action="store_true", help="skip 4-bit loading")
    args = p.parse_args(argv)

    from .model import HFModel

    model = HFModel.load(args.model, four_bit=not args.full_precision)
    name = args.model.split("/")[-1]
    for seed in args.seeds:
        items = load_items(args.per_domain, seed)
        for condition in STAGES[args.stage]:
            records = run_condition(model, name, items, seed, condition,
                                    args.out, args.batch_size)
            right = sum(r["pred"] == r["answer"] for r in records)
            unread = sum(r["pred"] is None for r in records)
            print(f"{name} seed={seed} {condition}: accuracy {right / len(records):.3f}, "
                  f"unparsed {unread}/{len(records)}")


if __name__ == "__main__":
    main()
