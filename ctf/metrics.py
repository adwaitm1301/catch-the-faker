"""Statistics on answer letters. NumPy only."""
import math

import numpy as np

from .data import LETTERS


def letter_counts(preds):
    """Counts of A..J. Unparsed replies (None) are left out."""
    counts = np.zeros(len(LETTERS))
    for p in preds:
        if p is not None:
            counts[LETTERS.index(p)] += 1
    return counts


def distribution(preds):
    counts = letter_counts(preds)
    total = counts.sum()
    return counts / total if total else counts


def entropy(p):
    """Normalised entropy of a distribution: 1 = even spread, 0 = one letter."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return max(0.0, float(-(p * np.log(p)).sum() / math.log(len(LETTERS))))


def js_divergence(p, q):
    """Jensen-Shannon divergence in bits, from 0 (same) to 1 (no overlap)."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    m = (p + q) / 2

    def kl(a):
        keep = a > 0
        return float((a[keep] * np.log2(a[keep] / m[keep])).sum())

    return max(0.0, (kl(p) + kl(q)) / 2)


def js_distance(p, q):
    """Square root of the natural-log divergence.

    This is what scipy.spatial.distance.jensenshannon returns by default.
    """
    return math.sqrt(js_divergence(p, q) * math.log(2))


def total_variation(p, q):
    return float(np.abs(np.asarray(p) - np.asarray(q)).sum() / 2)


def pearson(p, q):
    if np.std(p) == 0 or np.std(q) == 0:
        return float("nan")
    return float(np.corrcoef(p, q)[0, 1])


def mcnemar(correct_a, correct_b):
    """Exact two-sided McNemar test on paired right/wrong results.

    Returns (right only in a, right only in b, p-value).
    """
    pairs = list(zip(correct_a, correct_b))
    only_a = sum(1 for a, b in pairs if a and not b)
    only_b = sum(1 for a, b in pairs if b and not a)
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return only_a, only_b, min(1.0, 2 * tail / 2 ** n)


def bootstrap_ci(values, stat=np.mean, resamples=10_000, seed=0, level=0.95):
    """Percentile bootstrap interval, resampling the items in `values`."""
    values = list(values)
    rng = np.random.default_rng(seed)
    array = np.array(values, dtype=object)
    stats = []
    if stat is np.mean:
        numbers = np.array(values, dtype=float)
        picks = rng.integers(0, len(numbers), (resamples, len(numbers)))
        stats = numbers[picks].mean(axis=1)
    else:
        for _ in range(resamples):
            stats.append(stat(array[rng.integers(0, len(array), len(array))]))
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(stats, [tail, 100 - tail])
    return float(low), float(high)


def entropy_ci(preds, resamples=10_000, seed=0):
    """Bootstrap interval for letter entropy (resampling counts is the same thing)."""
    counts = letter_counts(preds)
    total = int(counts.sum())
    if not total:
        return float("nan"), float("nan")
    draws = np.random.default_rng(seed).multinomial(total, counts / total, size=resamples)
    values = [entropy(d / total) for d in draws]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
