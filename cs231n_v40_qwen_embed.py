# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import argparse
import json
import math
import os
import re

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

from cv_utils import fold_configs, print_cv_report

LETTER2IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
IDX2LETTER = {v: k for k, v in LETTER2IDX.items()}

DEFAULT_MODEL = "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct"
# Optional task instruction for the QUERY side (image). GME supports per-call
# instructions; empty keeps the model's default ("Represent the given image.").
DEFAULT_INSTRUCTION = ""

FUSE_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


# ── stats / utils (identical to v3.9 so results are directly comparable) ──────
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
      b = base right, variant wrong;  c = base wrong, variant right."""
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
    The same frozen CLIP zero-shot baseline v3.9 paired against, so v3.9 and v4.0
    share a reference point."""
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


def l2_normalize(vec):
    n = math.sqrt(sum(v * v for v in vec))
    return [v / n for v in vec] if n > 0 else vec


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def concat_both(caption, expansion):
    return (caption + ". " + expansion).strip()


def blank_image():
    return Image.new("RGB", (224, 224), (128, 128, 128))


def model_tag(model_name, dim, instruction=None):
    base = re.sub(r"[^A-Za-z0-9]+", "-", model_name.split("/")[-1]).strip("-").lower()
    d = dim if dim else "full"
    # "_qc" marks the query/corpus role-correct embedding scheme (image=query,
    # captions=corpus); changing the instruction busts the cache so stale vectors
    # from a different setup are never reused.
    if instruction:
        h = re.sub(r"[^a-z0-9]+", "", instruction.lower())[:10] or "instr"
        return f"{base}_{d}_qc-{h}"
    return f"{base}_{d}_qc"


# ── open multimodal embedder (local GPU, no API) ─────────────────────────────
class OpenVLEmbedder:
    """Wraps an open multimodal embedding model exposing GME-style
    get_image_embeddings / get_text_embeddings (PIL images, list[str] text).
    Embeddings are L2-normalized here regardless of the model's own scaling, and
    optionally MRL-truncated to --dim."""

    def __init__(self, model_name=DEFAULT_MODEL, dim=None, device="cuda",
                 dtype="bfloat16", instruction=DEFAULT_INSTRUCTION):
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.model_name = model_name
        self.dim = dim
        self.instruction = instruction or None
        self.device = device
        torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                       "float32": torch.float32}[dtype]
        try:
            # Load on CPU then .to(device) so we don't require `accelerate`
            # (device_map=... is what pulls in the accelerate dependency).
            self.model = AutoModel.from_pretrained(
                model_name, torch_dtype=torch_dtype, trust_remote_code=True)
            self.model.to(device)
        except ImportError as e:
            if "transformers" in str(e).lower():
                import transformers
                raise SystemExit(
                    f"\n[v4.0] {model_name} bundles modeling code pinned to "
                    f"transformers<4.52 (you have {transformers.__version__}).\n"
                    "Fix (safe — our CLIP/SigLIP scripts also run on 4.51.3):\n"
                    "    pip install 'transformers==4.51.3'\n"
                    "Or isolate it so the main env is untouched:\n"
                    "    python -m venv ~/gme_venv && source ~/gme_venv/bin/activate\n"
                    "    pip install 'transformers==4.51.3' accelerate qwen-vl-utils "
                    "torchvision datasets pillow tqdm\n"
                ) from e
            raise
        self.model.eval()

    def _vec(self, t):
        v = t.detach().float().cpu().reshape(-1).tolist()
        if self.dim:
            v = v[: self.dim]          # crude MRL truncation; re-normalized below
        return l2_normalize(v)

    def _call(self, fn, **kw):
        """Call a GME embedding method, dropping kwargs an older/newer build may
        not accept (is_query / instruction) rather than crashing."""
        with self.torch.inference_mode():
            try:
                return fn(**kw)
            except TypeError:
                kw.pop("is_query", None)
                kw.pop("instruction", None)
                return fn(**kw)

    def embed_image(self, pil):
        # The cartoon is the QUERY (we retrieve the caption written for it);
        # carry the optional task instruction on the query side, GME-style.
        pil = pil.convert("RGB")
        kw = {"images": [pil]}
        if self.instruction:
            kw["instruction"] = self.instruction
        out = self._call(self.model.get_image_embeddings, **kw)
        return self._vec(out[0])

    def embed_texts(self, texts):
        # Captions are the CORPUS / documents -> is_query=False (asymmetric
        # retrieval convention GME was contrastively trained with).
        out = self._call(self.model.get_text_embeddings, texts=list(texts), is_query=False)
        return [self._vec(out[i]) for i in range(len(texts))]

    def embed_text(self, text):
        return self.embed_texts([text])[0]


# ── caching + matching (mirror of v3.9) ──────────────────────────────────────
def build_cache(ds, embedder, cache_path, limit=None):
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    n_new = 0
    for idx, ex in enumerate(tqdm(ds, desc="embed-img+caps")):
        if limit and idx >= limit:
            break
        iid = ex.get("instance_id", str(idx))
        caps = ex["caption_choices"]
        if iid in cache and len(cache[iid].get("caption_emb", [])) == len(caps):
            continue
        cache[iid] = {
            "image_emb": embedder.embed_image(ex["image"]),
            "caption_emb": embedder.embed_texts(caps),   # 5 captions in one batch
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
    """The shared matching loop: returns (correct, n, records, hit_by_iid).
    Used by both the single-split run_match and the 5-fold run_cv."""
    blank_q = embedder.embed_image(blank_image()) if sanity == "blank" else None
    iids = [ex.get("instance_id", str(i)) for i, ex in enumerate(ds)
            if not (limit and i >= limit)]

    correct, n, records, hit_by_iid = 0, 0, [], {}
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
              clip_preds=None, config="matching"):
    correct, n, records, hit_by_iid = _match_core(ds, cache, embedder, sanity, limit)

    acc = correct / n if n else 0.0
    lo, hi = wilson_ci(correct, n)
    summary = {"model": embedder.model_name, "dim": embedder.dim or "full", "split": split,
               "config": config, "sanity": sanity, "n": n, "correct": correct, "acc": acc,
               "wilson95_lo": lo, "wilson95_hi": hi}

    mc_line = None
    if sanity == "none":
        clip_hits = load_clip_caption_hits(clip_preds)
        shared = [i for i in hit_by_iid if i in clip_hits]
        if shared:
            base = [clip_hits[i] for i in shared]
            var = [hit_by_iid[i] for i in shared]
            b, c, p = mcnemar_exact(base, var)
            clip_acc = sum(base) / len(base)
            summary["mcnemar_vs_clip"] = {"n_shared": len(shared), "clip_acc": clip_acc,
                                          "b": b, "c": c, "p": p}
            sig = "*" if p < 0.05 else ""
            mc_line = (f"  vs CLIP caption ({clip_acc*100:.2f}%, n={len(shared)}): "
                       f"embed +{c} / -{b}  McNemar p={p:.4f}{sig}")

    print("\n" + "=" * 64)
    print(f"  Open VL embedding — match (n={n})   {embedder.model_name}")
    print(f"  dim={embedder.dim or 'full'}   sanity={sanity}")
    print(f"  Accuracy: {acc*100:.2f}%   95% Wilson CI [{lo*100:.2f}%, {hi*100:.2f}%]")
    print(f"  Reference: CLIP zero-shot ~48.7% | CLIP fine-tuned ~61.2% | "
          f"Gemini-embed 61.17% | Gemini 3.5 Flash CoT 93.56%")
    if mc_line:
        print(mc_line)
    print("=" * 64)

    os.makedirs(out_dir, exist_ok=True)
    # tag non-default folds so per-fold runs never clobber each other
    ctag = "" if config == "matching" else f"_{config}"
    suffix = "" if sanity == "none" else f"_{sanity}"
    with open(os.path.join(out_dir, f"results_{split}{ctag}{suffix}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, f"predictions_{split}{ctag}{suffix}.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return summary


def run_cv(ds_loader, embedder, out_dir, base_config, split, limit=None):
    """5-fold CV: zero-shot match on each fold's split; report mean ± std and a
    pooled estimate over the union of fold test items. Embeddings are cached per
    fold so a re-run is free."""
    tag = model_tag(embedder.model_name, embedder.dim, embedder.instruction)
    fold_rows, pooled_hits = [], {}
    for fold in fold_configs(base_config):
        print(f"\n### Fold: {fold}")
        ds = ds_loader(fold)
        cache_path = os.path.join(out_dir, f"emb_cache_{tag}_{fold}_{split}.json")
        cache = build_cache(ds, embedder, cache_path, limit=limit)
        correct, n, records, hits = _match_core(ds, cache, embedder, sanity="none", limit=limit)
        acc = correct / n if n else 0.0
        fold_rows.append({"config": fold, "n": n, "correct": correct, "acc": acc})
        pooled_hits.update(hits)
        with open(os.path.join(out_dir, f"predictions_{split}_{fold}.jsonl"), "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    report = print_cv_report(
        f"{embedder.model_name} — 5-fold CV (zero-shot match, {split})",
        fold_rows, pooled_hits,
        references="CLIP zero-shot ~48.7% | CLIP fine-tuned ~61.2% | Gemini-embed 61.17%")
    report.update({"model": embedder.model_name, "dim": embedder.dim or "full",
                   "base_config": base_config, "split": split})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"results_cv_{split}.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


# ── reasoning-fusion mode: stack v3.8 LLM expansion on the open encoder ───────
def build_reason_cache(ds, embedder, plain_cache, reason_cache_path, v38_path, limit=None):
    with open(v38_path) as f:
        v38 = json.load(f)
    cache = {}
    if os.path.exists(reason_cache_path):
        with open(reason_cache_path) as f:
            cache = json.load(f)
    n_new = 0
    for idx, ex in enumerate(tqdm(ds, desc="embed-reason")):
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
        image_emb = base.get("image_emb") or embedder.embed_image(ex["image"])
        caption_emb = base.get("caption_emb") or embedder.embed_texts(caps)
        exp_texts = [e if e.strip() else c for c, e in zip(caps, expansions)]
        expansion_emb = embedder.embed_texts(exp_texts)
        concat_emb = embedder.embed_texts([concat_both(c, e) for c, e in zip(caps, expansions)])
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
    n, records = 0, []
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
    summary = {"model": embedder.model_name, "dim": embedder.dim or "full", "split": split,
               "n": n, "mode": "reason", "text_variants": {}, "fuse": {},
               "mcnemar_vs_caption": {}}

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
    print(f"  Open VL embedding + reasoning (n={n})  {embedder.model_name}  [stack v3.8]")
    print(f"  {'variant':<16}{'acc':>8}   95% Wilson CI            paired McNemar vs caption")
    print("  " + "-" * 72)
    for v in text_variants:
        summary["text_variants"][v] = _row(v, v)
    print("  " + "-" * 72)
    print("  late fusion  (1-a)*caption + a*expansion")
    for a in FUSE_ALPHAS:
        summary["fuse"][f"{a:g}"] = _row(f"fuse a={a:g}", f"fuse{a:g}")
    print("=" * 78)
    print("  caption (a=0) = the open-encoder zero-shot baseline. Does reasoning")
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
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="open multimodal embedding model (GME-style API)")
    ap.add_argument("--dim", type=int, default=None,
                    help="MRL truncation dim (default: full model dim)")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION,
                    help="optional query-side task instruction")
    ap.add_argument("--sanity", choices=["none", "blank", "shuffle"], default="none")
    ap.add_argument("--clip-preds", default="runs/v38_reason/predictions_image.jsonl",
                    help="v3.8 CLIP From-Pixels predictions for paired McNemar "
                         "(set '' to skip)")
    ap.add_argument("--cv", action="store_true",
                    help="5-fold cross-validation: zero-shot match over folds "
                         "0–4 of --config; report mean±std + pooled CI")
    ap.add_argument("--reason", action="store_true",
                    help="reasoning-fusion mode: stack v3.8 LLM caption expansion")
    ap.add_argument("--reason-cache", default="runs/v38_reason/expansions_gemini_test.json",
                    help="v3.8 expansion cache (instance_id -> captions+expansions)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default="runs/v40_qwen_embed")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.cv and args.reason:
        raise SystemExit("--cv and --reason are mutually exclusive (v3.8 expansions "
                         "exist only for fold-0 test). Run --cv for the zero-shot "
                         "ceiling, --reason separately on fold 0.")

    print(f"Loading open embedder: {args.model}  (dtype={args.dtype}, dim={args.dim or 'full'})")
    embedder = OpenVLEmbedder(model_name=args.model, dim=args.dim, device=args.device,
                              dtype=args.dtype, instruction=args.instruction)

    def ds_loader(cfg):
        return load_dataset("jmhessel/newyorker_caption_contest", cfg)[args.split]

    if args.cv:
        run_cv(ds_loader, embedder, args.out_dir, args.config, args.split, limit=args.limit)
        return

    print(f"Loading dataset: jmhessel/newyorker_caption_contest [{args.config}] {args.split}")
    ds = ds_loader(args.config)

    tag = model_tag(args.model, args.dim, args.instruction)
    cache_path = os.path.join(args.out_dir, f"emb_cache_{tag}_{args.config}_{args.split}.json")

    if args.reason:
        if not os.path.exists(args.reason_cache):
            raise SystemExit(f"No v3.8 expansion cache at {args.reason_cache}; "
                             "run cs231n_v38_reason.py --stage expand first.")
        plain_cache = {}
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                plain_cache = json.load(f)
        reason_cache_path = os.path.join(args.out_dir, f"emb_cache_reason_{tag}_{args.split}.json")
        cache = build_reason_cache(ds, embedder, plain_cache, reason_cache_path,
                                   args.reason_cache, limit=args.limit)
        run_reason_match(ds, cache, embedder, args.out_dir, args.split, limit=args.limit)
    else:
        cache = build_cache(ds, embedder, cache_path, limit=args.limit)
        run_match(ds, cache, embedder, args.out_dir, args.split,
                  sanity=args.sanity, limit=args.limit, clip_preds=args.clip_preds,
                  config=args.config)


if __name__ == "__main__":
    main()
