# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import argparse
import json
import os

from datasets import load_dataset

LETTERS = ["A", "B", "C", "D", "E"]


def load_jsonl(path):
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def index_by(rows, key):
    out = {}
    for r in rows:
        if key in r and r[key] is not None:
            out[r[key]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contest", type=int, default=None,
                    help="force a specific contest number")
    ap.add_argument("--n", type=int, default=2,
                    help="how many auto-selected hard items to print")
    ap.add_argument("--split", default="test")
    ap.add_argument("--gpt-file", default="results/results_gpt_gpt-5_0shot.jsonl")
    ap.add_argument("--gemini-file",
                    default="results/results_gemini_gemini-3-5-flash_0shot.jsonl")
    ap.add_argument("--v38-file", default="runs/v38_reason/predictions_image.jsonl")
    ap.add_argument("--v35-file", default="runs/v35_clip_repro/test_predictions.jsonl")
    ap.add_argument("--v33-file", default=None,
                    help="optional v3.3 per-item jsonl (instance_id|contest_number, pred, gold)")
    args = ap.parse_args()

    # ── dataset: the matching test split defines frontier row order ──
    ds_m = load_dataset("jmhessel/newyorker_caption_contest", "matching")[args.split]
    # matching_from_pixels: maps contest -> fine-tuned-CLIP instance_id
    ds_fp = load_dataset("jmhessel/newyorker_caption_contest",
                         "matching_from_pixels")[args.split]
    contest_to_fp_iid = {ex["contest_number"]: ex["instance_id"] for ex in ds_fp}

    gpt = load_jsonl(args.gpt_file)
    gem = load_jsonl(args.gemini_file)
    v38 = index_by(load_jsonl(args.v38_file), "instance_id")          # zero-shot CLIP
    v35 = index_by(load_jsonl(args.v35_file), "instance_id")          # fine-tuned CLIP
    v33_rows = load_jsonl(args.v33_file) if args.v33_file else []
    v33 = index_by(v33_rows, "instance_id") or index_by(v33_rows, "contest_number")

    # ── frontier alignment sanity: row i must match ds_m[i]'s gold letter ──
    def aligned(rows):
        if len(rows) != len(ds_m):
            return False
        return all(rows[i].get("label") == ds_m[i]["label"]
                   for i in range(min(50, len(rows))))
    gpt_ok, gem_ok = aligned(gpt), aligned(gem)
    print(f"frontier alignment — gpt:{'OK' if gpt_ok else 'MISMATCH'} "
          f"gemini:{'OK' if gem_ok else 'MISMATCH'}  (n_test={len(ds_m)})\n")

    # ── build joined records ──
    recs = []
    for i, ex in enumerate(ds_m):
        contest = ex["contest_number"]
        iid_m = ex["instance_id"]
        iid_fp = contest_to_fp_iid.get(contest)
        rec = {
            "idx": i, "contest": contest, "captions": ex["caption_choices"],
            "gold": ex["label"],
            "zsclip": v38.get(iid_m, {}).get("pred_caption"),
            "ftclip": (v35.get(iid_fp) or {}).get("pred"),
            "gpt": gpt[i]["pred"] if gpt_ok else None,
            "gemini": gem[i]["pred"] if gem_ok else None,
            "v33": (v33.get(iid_m) or v33.get(contest) or {}).get("pred"),
        }
        recs.append(rec)

    def fmt(rec):
        g = rec["gold"]
        lines = [f"\nContest #{rec['contest']}   (gold = {g})"]
        for j, cap in enumerate(rec["captions"]):
            star = " ★winner" if LETTERS[j] == g else ""
            lines.append(f"   {LETTERS[j]}) {cap}{star}")
        picks = [("zero-shot CLIP", rec["zsclip"]),
                 ("fine-tuned CLIP (v3.5)", rec["ftclip"]),
                 ("v3.3 (ours)", rec["v33"]),
                 ("GPT-5", rec["gpt"]),
                 ("Gemini 3.5 Flash", rec["gemini"])]
        lines.append("   model picks:")
        for name, p in picks:
            if p is None:
                continue
            mark = "✓" if p == g else "✗"
            lines.append(f"     {name:<24} {p} {mark}")
        return "\n".join(lines)

    # ── pick items ──
    if args.contest is not None:
        hits = [r for r in recs if r["contest"] == args.contest]
        if not hits:
            print(f"Contest #{args.contest} is NOT in the {args.split} split.\n")
        for r in hits:
            print(fmt(r))
        if hits:
            return

    # auto-select: both CLIP variants miss, frontier (Gemini) hits — the clean pattern
    def pattern(r):
        reps = [r["zsclip"], r["ftclip"]]
        reps = [p for p in reps if p is not None]
        rep_all_wrong = reps and all(p != r["gold"] for p in reps)
        gem_right = (r["gemini"] == r["gold"])
        return rep_all_wrong and gem_right
    cands = [r for r in recs if pattern(r)]
    print(f"auto-selected {len(cands)} items where representation models miss "
          f"but Gemini hits; showing {min(args.n, len(cands))}:")

    # ── v3.3 behavior on the hard cohort (the §5.6 headline stat) ──
    v33_present = [r for r in cands if r["v33"] is not None]
    if v33_present:
        v33_miss = [r for r in v33_present if r["v33"] != r["gold"]]
        n, m = len(v33_present), len(v33_miss)
        print(f"\n[§5.6] On these {n} 'CLIP-miss / frontier-hit' items, our v3.3 "
              f"cross-attention model ALSO misses {m} ({100*m/n:.1f}%) "
              f"and recovers only {n-m} ({100*(n-m)/n:.1f}%).")

    for r in cands[:args.n]:
        print(fmt(r))
    if not cands:
        print("No item matched the strict pattern; loosen criteria in pattern().")


if __name__ == "__main__":
    main()
