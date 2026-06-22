# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import argparse
import json
import math
import os
import time

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from cv_utils import fold_configs, print_cv_report

LETTER2IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
IDX2LETTER = {v: k for k, v in LETTER2IDX.items()}

EMBED_MODEL = "gemini-embedding-2"

# gemini-embedding-2 has no task_type field; for text the docs recommend an
# inline task instruction. Matching a caption to a cartoon is symmetric semantic
# similarity, so we keep the caption bare by default and expose an optional
# prefix to ablate whether a task instruction helps.
DEFAULT_CAPTION_PREFIX = ""


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (center - half, center + half)


def mcnemar_exact(base_correct, var_correct):
    """Exact two-sided McNemar for two PAIRED classifiers on the same items.
      b = base right, variant wrong;  c = base wrong, variant right.
    Under H0 the helped/hurt split ~ Binomial(b+c, .5). Returns (b, c, p)."""
    b = sum(1 for bc, vc in zip(base_correct, var_correct) if bc and not vc)
    c = sum(1 for bc, vc in zip(base_correct, var_correct) if vc and not bc)
    nd = b + c
    if nd == 0:
        return b, c, 1.0
    lo = min(b, c)
    tail = sum(math.comb(nd, i) for i in range(lo + 1)) * (0.5 ** nd)
    return b, c, min(1.0, 2.0 * tail)


def load_clip_caption_hits(path):
    """Read v3.8 CLIP From-Pixels predictions -> {instance_id: caption-correct?}.
    The caption variant is CLIP's frozen zero-shot baseline, the natural paired
    reference for the Gemini-embedding encoder swap."""
    hits = {}
    if not path or not os.path.exists(path):
        return hits
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            iid = r.get("instance_id")
            if iid is None or "pred_caption" not in r:
                continue
            hits[iid] = (r["pred_caption"] == r["gold"])
    return hits


def _should_retry_api_error(exc):
    msg = str(exc).lower()
    if any(k in msg for k in ("insufficient_quota", "invalid_api_key", "authentication",
                              "permission")):
        return False
    if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError", "BadRequestError"):
        return False
    return True


def image_to_png_bytes(img, max_side=768):
    """Encode a PIL/np image to PNG bytes, optionally downscaling the long side
    (Gemini ingests its own resolution; downscale just trims upload size)."""
    import io
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    img = img.convert("RGB")
    if max_side:
        w, h = img.size
        if max(w, h) > max_side:
            s = max_side / max(w, h)
            img = img.resize((int(w * s), int(h * s)))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def blank_png_bytes():
    return image_to_png_bytes(Image.new("RGB", (224, 224), (128, 128, 128)), max_side=None)


def l2_normalize(vec):
    n = math.sqrt(sum(v * v for v in vec))
    return [v / n for v in vec] if n > 0 else vec


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def concat_both(caption, expansion):
    return (caption + ". " + expansion).strip()


# Score-level fusion grid for the reasoning arm (mirrors v3.8): a=0 == Gemini
# caption baseline, a=1 == expansion-only.
FUSE_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


class GeminiEmbedder:
    """Thin wrapper over client.models.embed_content for gemini-embedding-2."""
    def __init__(self, model=EMBED_MODEL, dim=768, max_retries=5):
        from google import genai
        from google.genai import types
        self.client = genai.Client()          # reads GEMINI_API_KEY / GOOGLE_API_KEY
        self.types = types
        self.model = model
        self.dim = dim
        self.max_retries = max_retries

    def _config(self):
        # output_dimensionality is auto-renormalized for non-default dims (per docs);
        # we L2-normalize again downstream regardless.
        return self.types.EmbedContentConfig(output_dimensionality=self.dim)

    def _embed(self, contents):
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                r = self.client.models.embed_content(
                    model=self.model, contents=contents, config=self._config())
                return l2_normalize(list(r.embeddings[0].values))
            except Exception as e:
                if not _should_retry_api_error(e) or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        return None

    def embed_text(self, text):
        return self._embed(text)

    def embed_image_bytes(self, png_bytes):
        part = self.types.Part.from_bytes(data=png_bytes, mime_type="image/png")
        return self._embed([part])


def build_cache(ds, embedder, cache_path, caption_prefix, limit=None):
    """Embed each cartoon image and its 5 captions once; persist to JSON so
    matching and every sanity probe reuse the vectors at zero extra API cost."""
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    n_new = 0
    for idx, ex in enumerate(tqdm(ds, desc=f"embed-{embedder.dim}d")):
        if limit and idx >= limit:
            break
        iid = ex.get("instance_id", str(idx))
        caps = ex["caption_choices"]
        if iid in cache and len(cache[iid].get("caption_emb", [])) == len(caps):
            continue
        cap_texts = [(caption_prefix + c).strip() if caption_prefix else c for c in caps]
        cache[iid] = {
            "image_emb": embedder.embed_image_bytes(image_to_png_bytes(ex["image"])),
            "caption_emb": [embedder.embed_text(t) for t in cap_texts],
            "label": ex["label"],
        }
        n_new += 1
        if n_new % 25 == 0:
            with open(cache_path, "w") as f:
                json.dump(cache, f)
    with open(cache_path, "w") as f:
        json.dump(cache, f)
    print(f"Embeddings cached: {len(cache)} items ({n_new} new) -> {cache_path}")
    return cache


def _match_core(ds, cache, embedder, sanity="none", limit=None):
    """Shared zero-shot matching loop -> (correct, n, records, hit_by_iid).
    Used by both single-split run_match and the 5-fold run_cv."""
    # Query image per sanity mode: real / constant blank / previous item's image.
    blank_q = embedder.embed_image_bytes(blank_png_bytes()) if sanity == "blank" else None
    iids = [ex.get("instance_id", str(i)) for i, ex in enumerate(ds)
            if not (limit and i >= limit)]

    correct = 0
    n = 0
    records = []
    hit_by_iid = {}
    for idx, ex in enumerate(tqdm(ds, desc=f"match-{sanity}")):
        if limit and idx >= limit:
            break
        iid = ex.get("instance_id", str(idx))
        if iid not in cache:
            continue
        gold = LETTER2IDX[ex["label"]]
        cap_emb = cache[iid]["caption_emb"]

        if sanity == "blank":
            query = blank_q
        elif sanity == "shuffle":
            prev = iids[(idx - 1) % len(iids)]
            query = cache.get(prev, cache[iid])["image_emb"]   # wrong cartoon
        else:
            query = cache[iid]["image_emb"]

        sims = [cosine(query, ce) for ce in cap_emb]
        pred = max(range(len(sims)), key=lambda i: sims[i])
        is_corr = (pred == gold)
        correct += int(is_corr)
        n += 1
        hit_by_iid[iid] = is_corr
        records.append({"instance_id": iid, "gold": ex["label"], "pred": IDX2LETTER[pred]})
    return correct, n, records, hit_by_iid


def run_match(ds, cache, embedder, out_dir, split, sanity="none", limit=None,
              clip_preds=None):
    correct, n, records, hit_by_iid = _match_core(ds, cache, embedder, sanity, limit)

    acc = correct / n if n else 0.0
    lo, hi = wilson_ci(correct, n)
    summary = {"model": embedder.model, "dim": embedder.dim, "split": split,
               "sanity": sanity, "n": n, "correct": correct, "acc": acc,
               "wilson95_lo": lo, "wilson95_hi": hi}

    # Paired McNemar vs the CLIP frozen caption baseline (real-image runs only;
    # the comparison is meaningless once the image is blanked/shuffled).
    mc_line = None
    if sanity == "none":
        clip_hits = load_clip_caption_hits(clip_preds)
        shared = [i for i in hit_by_iid if i in clip_hits]
        if shared:
            base = [clip_hits[i] for i in shared]          # CLIP caption baseline
            var = [hit_by_iid[i] for i in shared]          # Gemini embedding
            b, c, p = mcnemar_exact(base, var)
            clip_acc = sum(base) / len(base)
            summary["mcnemar_vs_clip"] = {"n_shared": len(shared), "clip_acc": clip_acc,
                                          "b": b, "c": c, "p": p}
            sig = "*" if p < 0.05 else ""
            mc_line = (f"  vs CLIP caption ({clip_acc*100:.2f}%, n={len(shared)}): "
                       f"embed +{c} / -{b}  McNemar p={p:.4f}{sig}")

    print("\n" + "=" * 60)
    print(f"  Gemini Embedding 2 — match (n={n})   dim={embedder.dim}   sanity={sanity}")
    print(f"  Accuracy: {acc*100:.2f}%   95% Wilson CI [{lo*100:.2f}%, {hi*100:.2f}%]")
    print(f"  Reference: CLIP zero-shot ~48.7% | CLIP fine-tuned ~61.2% | "
          f"Gemini 3.5 Flash CoT 93.56%")
    if mc_line:
        print(mc_line)
    print("=" * 60)

    os.makedirs(out_dir, exist_ok=True)
    suffix = "" if sanity == "none" else f"_{sanity}"
    with open(os.path.join(out_dir, f"results_{split}{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, f"predictions_{split}{suffix}.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return summary


def run_cv(embedder, out_dir, base_config, split, caption_prefix, limit=None):
    """5-fold CV: zero-shot Gemini-embedding match on each fold's split; report
    mean ± std and a pooled estimate over the union of fold test items. Per-fold
    embeddings are cached so re-runs cost no extra API."""
    fold_rows, pooled_hits = [], {}
    for fold in fold_configs(base_config):
        print(f"\n### Fold: {fold}")
        ds = load_dataset("jmhessel/newyorker_caption_contest", fold)[split]
        cache_path = os.path.join(out_dir, f"emb_cache_{fold}_{split}_{embedder.dim}.json")
        cache = build_cache(ds, embedder, cache_path, caption_prefix, limit=limit)
        correct, n, records, hits = _match_core(ds, cache, embedder, sanity="none", limit=limit)
        acc = correct / n if n else 0.0
        fold_rows.append({"config": fold, "n": n, "correct": correct, "acc": acc})
        pooled_hits.update(hits)
        with open(os.path.join(out_dir, f"predictions_{split}_{fold}.jsonl"), "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    report = print_cv_report(
        f"Gemini Embedding 2 ({embedder.model}) — 5-fold CV (zero-shot match, {split})",
        fold_rows, pooled_hits,
        references="CLIP zero-shot ~48.7% | CLIP fine-tuned ~61.2% | GME-2B ~48.9%")
    report.update({"model": embedder.model, "dim": embedder.dim,
                   "base_config": base_config, "split": split})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"results_cv_{split}.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


# ──────────────────────────────────────────────────────────────────────────
# Reasoning-fusion mode: stack the v3.8 LLM caption expansion on the Gemini
# encoder. Tests whether representation (v3.9) and reasoning (v3.8) COMPOUND
# above the 61% ceiling. Reuses the cached v3.8 expansions and (if present) the
# cached Gemini image/caption embeddings; only the expansion + concat strings
# are newly embedded.
# ──────────────────────────────────────────────────────────────────────────
def build_reason_cache(ds, embedder, plain_cache, reason_cache_path, v38_path, limit=None):
    with open(v38_path) as f:
        v38 = json.load(f)
    cache = {}
    if os.path.exists(reason_cache_path):
        with open(reason_cache_path) as f:
            cache = json.load(f)
    n_new = 0
    for idx, ex in enumerate(tqdm(ds, desc=f"embed-reason-{embedder.dim}d")):
        if limit and idx >= limit:
            break
        iid = ex.get("instance_id", str(idx))
        caps = ex["caption_choices"]
        if iid not in v38:
            continue
        if (iid in cache and len(cache[iid].get("expansion_emb", [])) == len(caps)
                and len(cache[iid].get("concat_emb", [])) == len(caps)):
            continue
        expansions = v38[iid]["expansions"]
        base = plain_cache.get(iid, {})
        image_emb = base.get("image_emb") or embedder.embed_image_bytes(
            image_to_png_bytes(ex["image"]))
        caption_emb = base.get("caption_emb") or [embedder.embed_text(c) for c in caps]
        # Empty expansion -> fall back to the caption text so the call never 400s.
        expansion_emb = [embedder.embed_text(e if e.strip() else c)
                         for c, e in zip(caps, expansions)]
        concat_emb = [embedder.embed_text(concat_both(c, e)) for c, e in zip(caps, expansions)]
        cache[iid] = {"image_emb": image_emb, "caption_emb": caption_emb,
                      "expansion_emb": expansion_emb, "concat_emb": concat_emb,
                      "label": ex["label"]}
        n_new += 1
        if n_new % 20 == 0:
            with open(reason_cache_path, "w") as f:
                json.dump(cache, f)
    with open(reason_cache_path, "w") as f:
        json.dump(cache, f)
    print(f"Reason embeddings cached: {len(cache)} items ({n_new} new) -> {reason_cache_path}")
    return cache


def run_reason_match(ds, cache, embedder, out_dir, split, limit=None):
    text_variants = ["caption", "expansion", "concat"]
    hit = {v: [] for v in text_variants}
    hit.update({f"fuse{a:g}": [] for a in FUSE_ALPHAS})
    n = 0
    records = []
    for idx, ex in enumerate(tqdm(ds, desc="match-reason")):
        if limit and idx >= limit:
            break
        iid = ex.get("instance_id", str(idx))
        if iid not in cache:
            continue
        gold = LETTER2IDX[ex["label"]]
        img = cache[iid]["image_emb"]
        s_cap = [cosine(img, e) for e in cache[iid]["caption_emb"]]
        s_exp = [cosine(img, e) for e in cache[iid]["expansion_emb"]]
        s_con = [cosine(img, e) for e in cache[iid]["concat_emb"]]
        sims = {"caption": s_cap, "expansion": s_exp, "concat": s_con}
        rec = {"instance_id": iid, "gold": ex["label"]}
        for v in text_variants:
            pred = max(range(len(sims[v])), key=lambda i: sims[v][i])
            hit[v].append(pred == gold)
            rec[f"pred_{v}"] = IDX2LETTER[pred]
        for a in FUSE_ALPHAS:
            fused = [(1.0 - a) * c + a * e for c, e in zip(s_cap, s_exp)]
            pred = max(range(len(fused)), key=lambda i: fused[i])
            hit[f"fuse{a:g}"].append(pred == gold)
            rec[f"pred_fuse{a:g}"] = IDX2LETTER[pred]
        records.append(rec)
        n += 1

    base = hit["caption"]
    summary = {"model": embedder.model, "dim": embedder.dim, "split": split, "n": n,
               "mode": "reason", "text_variants": {}, "fuse": {}, "mcnemar_vs_caption": {}}

    def _row(label, key):
        k = sum(hit[key])
        acc = k / n if n else 0.0
        lo, hi = wilson_ci(k, n)
        entry = {"correct": k, "acc": acc, "wilson95_lo": lo, "wilson95_hi": hi}
        mc = ""
        if key != "caption":
            b, c, p = mcnemar_exact(base, hit[key])
            entry.update({"mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": p})
            summary["mcnemar_vs_caption"][key] = {"b": b, "c": c, "p": p}
            mc = f"  | vs cap: +{c}/-{b} p={p:.4f}{'*' if p < 0.05 else ''}"
        print(f"  {label:<16}{acc*100:>7.2f}%   [{lo*100:.2f}%, {hi*100:.2f}%]{mc}")
        return entry

    print("\n" + "=" * 78)
    print(f"  Gemini Embedding 2 + reasoning (n={n})  dim={embedder.dim}  [stack v3.8 on v3.9]")
    print(f"  {'variant':<16}{'acc':>8}   95% Wilson CI            paired McNemar vs caption")
    print("  " + "-" * 72)
    for v in text_variants:
        summary["text_variants"][v] = _row(v, v)
    print("  " + "-" * 72)
    print("  late fusion  (1-a)*caption + a*expansion")
    for a in FUSE_ALPHAS:
        summary["fuse"][f"{a:g}"] = _row(f"fuse a={a:g}", f"fuse{a:g}")
    print("=" * 78)
    print("  caption (a=0) = the v3.9 Gemini-embedding baseline (61.17%). Does reasoning")
    print("  stack ABOVE it? Tune a on validation for the reported number.")

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"results_reason_{split}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, f"predictions_reason_{split}.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="matching")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--dim", type=int, default=768, choices=[128, 768, 1536, 3072])
    ap.add_argument("--sanity", choices=["none", "blank", "shuffle"], default="none")
    ap.add_argument("--caption-prefix", default=DEFAULT_CAPTION_PREFIX,
                    help="optional task instruction prepended to each caption")
    ap.add_argument("--clip-preds", default="runs/v38_reason/predictions_image.jsonl",
                    help="v3.8 CLIP From-Pixels predictions for paired McNemar "
                         "(uses the pred_caption baseline; set '' to skip)")
    ap.add_argument("--cv", action="store_true",
                    help="5-fold cross-validation: zero-shot match over folds 0-4 "
                         "of --config; report mean±std + pooled CI (5x API embeds)")
    ap.add_argument("--reason", action="store_true",
                    help="reasoning-fusion mode: stack v3.8 LLM caption expansion on "
                         "the Gemini encoder (caption/expansion/concat/fuse vs caption)")
    ap.add_argument("--reason-cache", default="runs/v38_reason/expansions_gemini_test.json",
                    help="v3.8 expansion cache (instance_id -> captions+expansions)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default="runs/v39_gemini_embed")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.cv and args.reason:
        raise SystemExit("--cv and --reason are mutually exclusive (v3.8 expansions "
                         "exist only for fold-0 test).")

    embedder = GeminiEmbedder(dim=args.dim)

    if args.cv:
        run_cv(embedder, args.out_dir, args.config, args.split, args.caption_prefix,
               limit=args.limit)
        return

    print(f"Loading dataset: jmhessel/newyorker_caption_contest [{args.config}] {args.split}")
    ds = load_dataset("jmhessel/newyorker_caption_contest", args.config)[args.split]
    cache_path = os.path.join(args.out_dir, f"emb_cache_{args.split}_{args.dim}.json")

    if args.reason:
        if not os.path.exists(args.reason_cache):
            raise SystemExit(f"No v3.8 expansion cache at {args.reason_cache}; "
                             "run cs231n_v38_reason.py --stage expand first.")
        plain_cache = {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                plain_cache = json.load(f)   # reuse cached image+caption embeddings (free)
        reason_cache_path = os.path.join(args.out_dir, f"emb_cache_reason_{args.split}_{args.dim}.json")
        cache = build_reason_cache(ds, embedder, plain_cache, reason_cache_path,
                                   args.reason_cache, limit=args.limit)
        run_reason_match(ds, cache, embedder, args.out_dir, args.split, limit=args.limit)
    else:
        cache = build_cache(ds, embedder, cache_path, args.caption_prefix, limit=args.limit)
        run_match(ds, cache, embedder, args.out_dir, args.split,
                  sanity=args.sanity, limit=args.limit, clip_preds=args.clip_preds)


if __name__ == "__main__":
    main()
