# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import math

N_FOLDS = 5


def fold_configs(base_config, n_folds=N_FOLDS):
    """['matching', 'matching_1', ..., 'matching_4'] (fold 0 == base config)."""
    return [base_config] + [f"{base_config}_{i}" for i in range(1, n_folds)]


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (center - half, center + half)


def summarize_folds(fold_rows):
    """fold_rows: list of {config, n, correct, acc}. Returns mean/std/sem/min/max
    over the per-fold accuracies (sample std, ddof=1)."""
    accs = [r["acc"] for r in fold_rows]
    k = len(accs)
    mean = sum(accs) / k if k else 0.0
    if k > 1:
        var = sum((a - mean) ** 2 for a in accs) / (k - 1)
        std = math.sqrt(var)
        sem = std / math.sqrt(k)
    else:
        std = sem = 0.0
    return {"k": k, "mean": mean, "std": std, "sem": sem,
            "min": min(accs) if accs else 0.0, "max": max(accs) if accs else 0.0}


def pooled_from_hits(hit_by_iid):
    """Pool over the UNION of fold test items (deduped by instance_id). For a
    zero-shot model the same item gives the same hit in any fold, so dedup is
    safe and avoids double-counting overlapping folds."""
    n = len(hit_by_iid)
    correct = sum(1 for v in hit_by_iid.values() if v)
    acc = correct / n if n else 0.0
    lo, hi = wilson_ci(correct, n)
    return {"n": n, "correct": correct, "acc": acc, "wilson95_lo": lo, "wilson95_hi": hi}


def print_cv_report(title, fold_rows, hit_by_iid, references=None):
    stats = summarize_folds(fold_rows)
    pooled = pooled_from_hits(hit_by_iid)
    print("\n" + "=" * 64)
    print(f"  {title}")
    print("  " + "-" * 60)
    print(f"  {'fold':<28}{'n':>6}{'acc':>10}")
    for r in fold_rows:
        print(f"  {r['config']:<28}{r['n']:>6}{r['acc']*100:>9.2f}%")
    print("  " + "-" * 60)
    print(f"  mean ± std (across {stats['k']} folds): "
          f"{stats['mean']*100:.2f}% ± {stats['std']*100:.2f}%   "
          f"(min {stats['min']*100:.2f}%, max {stats['max']*100:.2f}%)")
    print(f"  pooled (union, n={pooled['n']}): {pooled['acc']*100:.2f}%   "
          f"95% Wilson CI [{pooled['wilson95_lo']*100:.2f}%, {pooled['wilson95_hi']*100:.2f}%]")
    if references:
        print(f"  Reference: {references}")
    print("=" * 64)
    return {"folds": fold_rows, "summary": stats, "pooled": pooled}
