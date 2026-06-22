# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import argparse
import json
import math


def load_correct(path):
    """Return the per-item correctness vector (in file order)."""
    hits = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            # prefer the explicit 'correct' flag; fall back to pred==label
            if "correct" in r:
                hits.append(bool(r["correct"]))
            else:
                hits.append(r.get("pred") is not None and r.get("pred") == r.get("label"))
    return hits


def mcnemar_exact(base_correct, var_correct):
    b = sum(1 for bc, vc in zip(base_correct, var_correct) if bc and not vc)
    c = sum(1 for bc, vc in zip(base_correct, var_correct) if vc and not bc)
    nd = b + c
    if nd == 0:
        return b, c, 1.0
    lo = min(b, c)
    tail = sum(math.comb(nd, i) for i in range(lo + 1)) * (0.5 ** nd)
    return b, c, min(1.0, 2.0 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file_a")
    ap.add_argument("file_b")
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    args = ap.parse_args()

    a = load_correct(args.file_a)
    b = load_correct(args.file_b)
    if len(a) != len(b):
        print(f"WARNING: length mismatch ({len(a)} vs {len(b)}); truncating to min.")
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]

    la, lb = args.labels
    acc_a, acc_b = sum(a) / n, sum(b) / n
    bb, cc, p = mcnemar_exact(a, b)  # base = A, var = B

    print("=" * 60)
    print(f"  Paired McNemar  ({la} vs {lb})   n={n}")
    print(f"  {la:>10}: {acc_a*100:6.2f}%  ({sum(a)}/{n})")
    print(f"  {lb:>10}: {acc_b*100:6.2f}%  ({sum(b)}/{n})")
    print(f"  delta:       {(acc_b-acc_a)*100:+6.2f}pp")
    print(f"  discordant: {lb} fixed (+{cc}) / {lb} broke (-{bb})  [vs {la}]")
    print(f"  exact two-sided p = {p:.4f}  {'(significant)' if p < 0.05 else '(n.s.)'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
