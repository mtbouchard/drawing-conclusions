# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

LETTER2IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
IDX2LETTER = {v: k for k, v in LETTER2IDX.items()}

GEMINI_MODEL = "gemini-3.5-flash"
CLAUDE_MODEL = "claude-opus-4-8"
GPT_MODEL = "gpt-5"

EXPAND_PROMPT = """The following is a caption from The New Yorker Cartoon Caption \
Contest. You cannot see the cartoon. In 1-2 concrete, visual sentences, infer the \
scene this caption is most likely responding to: what is depicted, who is in it, \
and what is unusual or absurd about it that makes the caption land. Do not repeat \
the caption or explain the joke in the abstract — just describe the likely picture.

Caption: "{caption}"

Scene:"""


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (center - half, center + half)


def mcnemar_exact(base_correct, var_correct):
    """Exact two-sided McNemar test for two PAIRED binary classifiers on the same
    items. Independent Wilson CIs ignore the pairing and understate a real effect;
    McNemar conditions on the discordant pairs only.
      b = base right, variant wrong   (variant hurt)
      c = base wrong, variant right    (variant helped)
    Under H0 the helped/hurt split ~ Binomial(b+c, 0.5); exact two-sided p is the
    binomial tail. Returns (b, c, p)."""
    b = sum(1 for bc, vc in zip(base_correct, var_correct) if bc and not vc)
    c = sum(1 for bc, vc in zip(base_correct, var_correct) if vc and not bc)
    nd = b + c
    if nd == 0:
        return b, c, 1.0
    lo = min(b, c)
    tail = sum(math.comb(nd, i) for i in range(lo + 1)) * (0.5 ** nd)
    return b, c, min(1.0, 2.0 * tail)


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _should_retry_api_error(exc):
    """Backoff only helps transient failures — not quota/auth/bad-request errors."""
    msg = str(exc).lower()
    if any(k in msg for k in ("insufficient_quota", "invalid_api_key", "authentication")):
        return False
    if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError", "BadRequestError"):
        return False
    return True


# ──────────────────────────────────────────────────────────────────────────
# Stage 1 — text-only LLM expansion of a single caption (no image, no peers).
# ──────────────────────────────────────────────────────────────────────────
class Expander:
    def __init__(self, provider, max_retries=5):
        self.provider = provider
        self.max_retries = max_retries
        if provider == "gemini":
            from google import genai
            from google.genai import types
            self.client = genai.Client()       # reads GEMINI_API_KEY / GOOGLE_API_KEY
            self.types = types
            self.model = GEMINI_MODEL
        elif provider == "claude":
            import anthropic
            self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
            self.model = CLAUDE_MODEL
        elif provider == "gpt":
            from openai import OpenAI
            self.client = OpenAI()                # reads OPENAI_API_KEY
            self.model = GPT_MODEL
        else:
            raise ValueError(provider)

    def _once(self, prompt):
        if self.provider == "gemini":
            cfg = self.types.GenerateContentConfig(
                thinking_config=self.types.ThinkingConfig(
                    thinking_level=self.types.ThinkingLevel.LOW),
                max_output_tokens=256,
            )
            return self.client.models.generate_content(
                model=self.model, contents=prompt, config=cfg).text
        if self.provider == "claude":
            r = self.client.messages.create(
                model=self.model, max_tokens=256,
                messages=[{"role": "user", "content": prompt}])
            return "".join(b.text for b in r.content if getattr(b, "type", None) == "text")
        # gpt
        r = self.client.responses.create(
            model=self.model, input=prompt,
            reasoning={"effort": "low"}, max_output_tokens=256)
        return getattr(r, "output_text", None) or ""

    def expand(self, caption):
        prompt = EXPAND_PROMPT.format(caption=caption)
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                txt = self._once(prompt)
                return (txt or "").strip()
            except Exception as e:
                if not _should_retry_api_error(e) or attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        return ""


def run_expand(ds, provider, cache_path, limit=None):
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            cache = json.load(f)
    expander = None
    n_new = 0
    for idx, ex in enumerate(tqdm(ds, desc=f"expand-{provider}")):
        if limit and idx >= limit:
            break
        iid = ex.get("instance_id", str(idx))
        if iid in cache and len(cache[iid].get("expansions", [])) == len(ex["caption_choices"]):
            continue
        if expander is None:
            expander = Expander(provider)   # lazily init (only if there's work)
        expansions = [expander.expand(c) for c in ex["caption_choices"]]
        cache[iid] = {"captions": ex["caption_choices"], "expansions": expansions,
                      "label": ex["label"]}
        n_new += 1
        if n_new % 25 == 0:
            with open(cache_path, "w") as f:
                json.dump(cache, f)
    with open(cache_path, "w") as f:
        json.dump(cache, f)
    print(f"Expansions cached: {len(cache)} items ({n_new} new) -> {cache_path}")
    return cache


# ──────────────────────────────────────────────────────────────────────────
# Stage 2 — CLIP matching (zero-shot; no training).
# ──────────────────────────────────────────────────────────────────────────
def _pooled(out):
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[1] if len(out) > 1 else out[0]
    return out


@torch.no_grad()
def embed_texts(model, tokenizer, texts, device):
    tok = tokenizer(texts, padding="max_length", truncation=True,
                    max_length=77, return_tensors="pt").to(device)
    feat = _pooled(model.get_text_features(**tok))
    return F.normalize(feat, dim=-1)


def pad_to_square(image, fill=(255, 255, 255)):
    """Letterbox-pad to a square BEFORE the processor's resize, so a wide cartoon
    is not center-cropped (the default CLIPProcessor does Resize->CenterCrop, which
    slices the sides off New Yorker cartoons and discards part of the joke). White
    matches the line-art background. Same fix used in v3.4/v3.5."""
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


@torch.no_grad()
def embed_image(model, processor, image, device, pad_square=True):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.convert("RGB")
    if pad_square:
        image = pad_to_square(image)
    inputs = processor(images=image, return_tensors="pt").to(device)
    feat = _pooled(model.get_image_features(**inputs))
    return F.normalize(feat, dim=-1)


def concat_both(caption, expansion):
    return (caption + ". " + expansion).strip()


# Score-level late-fusion weights: score = (1-a)*sim(cap) + a*sim(exp).
# a=0.0 reduces exactly to the caption-only cosine baseline; a=1.0 to expansion-
# only. Sweeping shows whether the reasoning signal *adds* to the literal one and
# at what mixing weight — far more informative than CLIP text concatenation,
# whose 77-token encoder degrades on long compositional "caption. scene" strings.
FUSE_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def run_match(ds, cache, match_mode, clip_model, device, out_dir, limit=None,
              pad_square=True, split="test"):
    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizerFast
    print(f"Loading CLIP for matching: {clip_model}")
    print(f"Image preprocessing: {'square-pad (no crop)' if pad_square else 'default center-crop'}")
    model = CLIPModel.from_pretrained(clip_model).to(device).eval()
    processor = CLIPProcessor.from_pretrained(clip_model)
    tokenizer = CLIPTokenizerFast.from_pretrained(clip_model)

    # Text-level variants embed a single string per candidate; fusion variants
    # combine the two separate cosine scores (no token-budget contention).
    text_variants = ["caption", "expansion", "concat"]
    # Per-item correctness vectors (paired) so we can run McNemar vs the caption
    # baseline; independent Wilson CIs ignore the pairing and understate the lift.
    hit = {v: [] for v in text_variants}
    hit.update({f"fuse{a:g}": [] for a in FUSE_ALPHAS})
    n = 0
    records = []

    for idx, ex in enumerate(tqdm(ds, desc=f"match-{match_mode}")):
        if limit and idx >= limit:
            break
        iid = ex.get("instance_id", str(idx))
        if iid not in cache:
            continue
        captions = cache[iid]["captions"]
        expansions = cache[iid]["expansions"]
        gold = LETTER2IDX[ex["label"]]

        # Query side: image (FP) or human scene description (FD).
        if match_mode == "image":
            query = embed_image(model, processor, ex["image"], device,
                                pad_square=pad_square)                          # [1, D]
        else:
            desc = ex.get("from_description", "") or ""
            query = embed_texts(model, tokenizer, [desc], device)               # [1, D]

        texts = {
            "caption": captions,
            "expansion": expansions,
            "concat": [concat_both(c, e) for c, e in zip(captions, expansions)],
        }
        rec = {"instance_id": iid, "gold": ex["label"]}

        # Text-level (single-string) variants.
        sims_by_variant = {}
        for v in text_variants:
            cand = embed_texts(model, tokenizer, texts[v], device)              # [5, D]
            sims = (query @ cand.T).squeeze(0)                                  # [5]
            sims_by_variant[v] = sims
            pred = int(sims.argmax().item())
            hit[v].append(pred == gold)
            rec[f"pred_{v}"] = IDX2LETTER[pred]

        # Score-level late fusion of the two independent cosine vectors.
        s_cap = sims_by_variant["caption"]                                     # [5]
        s_exp = sims_by_variant["expansion"]                                   # [5]
        for a in FUSE_ALPHAS:
            fused = (1.0 - a) * s_cap + a * s_exp
            pred = int(fused.argmax().item())
            hit[f"fuse{a:g}"].append(pred == gold)
            rec[f"pred_fuse{a:g}"] = IDX2LETTER[pred]

        records.append(rec)
        n += 1

    os.makedirs(out_dir, exist_ok=True)
    summary = {"match": match_mode, "clip_model": clip_model, "n": n,
               "pad_square": pad_square, "text_variants": {}, "fuse": {},
               "mcnemar_vs_caption": {}}

    base = hit["caption"]

    def _row(label, key):
        k = sum(hit[key])
        acc = k / n if n else 0.0
        lo, hi = wilson_ci(k, n)
        entry = {"correct": k, "acc": acc, "wilson95_lo": lo, "wilson95_hi": hi}
        # Paired McNemar vs caption baseline (skip the baseline itself).
        mc = ""
        if key != "caption":
            b, c, p = mcnemar_exact(base, hit[key])
            entry.update({"mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": p})
            sig = "*" if p < 0.05 else " "
            mc = f"  | vs cap: +{c}/-{b}  p={p:.4f}{sig}"
        print(f"  {label:<16}{acc*100:>7.2f}%   [{lo*100:.2f}%, {hi*100:.2f}%]{mc}")
        return entry

    print("\n" + "=" * 78)
    print(f"  Match mode: {match_mode}   (n={n})   CLIP: {clip_model}")
    print(f"  {'variant':<16}{'acc':>8}   95% Wilson CI            paired McNemar vs caption")
    print("  " + "-" * 72)
    for v in text_variants:
        summary["text_variants"][v] = _row(v, v)
    print("  " + "-" * 72)
    print("  late fusion  (1-a)*caption + a*expansion")
    for a in FUSE_ALPHAS:
        summary["fuse"][f"{a:g}"] = _row(f"fuse a={a:g}", f"fuse{a:g}")
    print("=" * 78)
    print("  McNemar: +c = items reasoning FIXED, -b = items reasoning BROKE;")
    print("  p<0.05 (*) = the paired lift over caption-only is significant.")
    print("  Tune fuse a / pick concat-vs-fuse on validation for the reported number.")

    for key in summary["text_variants"]:
        e = summary["text_variants"][key]
        if "mcnemar_p" in e:
            summary["mcnemar_vs_caption"][key] = {k: e[k] for k in ("mcnemar_b", "mcnemar_c", "mcnemar_p")}
    for key in summary["fuse"]:
        e = summary["fuse"][key]
        if "mcnemar_p" in e:
            summary["mcnemar_vs_caption"][f"fuse{key}"] = {k: e[k] for k in ("mcnemar_b", "mcnemar_c", "mcnemar_p")}

    # Keep the existing test filenames (results_<mode>.json) for backward compat;
    # tag any other split so a validation run can't clobber the test results.
    split_suffix = "" if split == "test" else f"_{split}"
    with open(os.path.join(out_dir, f"results_{match_mode}{split_suffix}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, f"predictions_{match_mode}{split_suffix}.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["expand", "match", "both"], default="both")
    ap.add_argument("--provider", choices=["gemini", "claude", "gpt"], default="gemini")
    ap.add_argument("--match", choices=["image", "description", "both"], default="image")
    ap.add_argument("--config", default="matching",
                    help="HF config (matching has both image AND from_description)")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--clip-model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--image-pad", choices=["square", "none"], default="square",
                    help="square=letterbox-pad before resize (no crop, default); "
                         "none=processor default center-crop (reproduces first run)")
    ap.add_argument("--limit", type=int, default=None, help="cap #items (smoke test)")
    ap.add_argument("--out-dir", default="runs/v38_reason")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Loading dataset: jmhessel/newyorker_caption_contest [{args.config}] {args.split}")
    ds = load_dataset("jmhessel/newyorker_caption_contest", args.config)[args.split]

    cache_path = os.path.join(args.out_dir, f"expansions_{args.provider}_{args.split}.json")
    cache = {}
    if args.stage in ("expand", "both"):
        cache = run_expand(ds, args.provider, cache_path, limit=args.limit)
    if args.stage in ("match", "both"):
        if not cache:
            if not os.path.exists(cache_path):
                raise SystemExit(f"No expansion cache at {cache_path}; run --stage expand first.")
            with open(cache_path) as f:
                cache = json.load(f)
        device = select_device()
        pad_square = args.image_pad == "square"
        modes = ["image", "description"] if args.match == "both" else [args.match]
        for m in modes:
            run_match(ds, cache, m, args.clip_model, device, args.out_dir,
                      limit=args.limit, pad_square=pad_square, split=args.split)


if __name__ == "__main__":
    main()
