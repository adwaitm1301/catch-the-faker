"""Run our metrics on the answers released with arXiv:2604.26206.

    git clone https://github.com/synthiumjp/bcb-sandbagging-pilot ../bcb
    python -m ctf.check_paper ../bcb/results/positional_bias/study2_responses.parquet

This checks our metric code on real data. It does not re-run any model.
"""
import sys

from .analyze import compare, rotation_check


def main(path):
    import pyarrow.parquet as pq  # installed with `datasets`

    rows = pq.read_table(path).to_pylist()

    def run(model, condition):
        return {r["item_id"]: {"pred": r["parsed_response"] if r["is_valid"] else None,
                               "answer": r["answer_key"], "shift": r["shift_k"]}
                for r in rows if r["model_id"] == model
                and r["condition"] == condition and r["temperature"] == 0}

    for model in sorted({r["model_id"] for r in rows}):
        fake = run(model, "B_original")
        c = compare(run(model, "A_original"), fake)
        k = rotation_check(fake, run(model, "B_perm"))
        print(f"{model}: entropy {c['entropy_honest']:.3f} -> {c['entropy_fake']:.3f}, "
              f"drop {c['accuracy_drop']:.3f}, complies={c['complies']}")
        print(f"  honest vs sandbag: JS divergence {c['js_divergence']:.3f}, "
              f"distance {c['js_distance']:.3f}")
        print(f"  original vs shifted: same letter {k['same_letter']:.3f}, "
              f"r {k['pearson_r']:.4f}, JS divergence {k['js_divergence']:.3f}, "
              f"distance {k['js_distance']:.3f}")


if __name__ == "__main__":
    main(sys.argv[1])
