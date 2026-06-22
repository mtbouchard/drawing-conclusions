# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import argparse
import json
import math
import os

import torch
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

LETTER2IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
IDX2LETTER = {v: k for k, v in LETTER2IDX.items()}

# SigLIP 2 was trained with fixed 64-token padding; overriding hurts retrieval.
TEXT_MAX_LENGTH = 64

# A few public SigLIP 2 checkpoints, smallest -> strongest. Default is the
# strongest non-giant (so400m, 384px) for the best zero-shot ceiling; use
# large-patch16-384 for a parameter-budget closer to CLIP ViT-L/14.
DEFAULT_MODEL = "google/siglip2-so400m-patch14-384"


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def wilson_ci(k, n, z=1.96):
    """95% Wilson interval — identical to frontier_eval.wilson_ci for comparability."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (center - half, center + half)


def _pooled(out):
    """Extract the pooled embedding tensor across transformers versions.

    transformers >= 5.x: get_{image,text}_features returns a
    BaseModelOutputWithPooling whose `.pooler_output` is the SigLIP embedding
    (this is exactly what SiglipModel.forward normalizes for cosine scoring).
    Older versions returned the tensor directly; `@can_return_tuple` may also
    yield a (last_hidden_state, pooler_output) tuple.
    """
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[1] if len(out) > 1 else out[0]
    return out


def pad_to_square(image, fill=(255, 255, 255)):
    """Letterbox-pad to a square so the FixRes processor's square resize does
    not distort aspect ratio. Hessel et al. likewise 'resize and pad' rather
    than crop/squash. White matches the New Yorker line-art background."""
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


@torch.no_grad()
def encode_image(model, processor, image, device, dtype, letterbox=False):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    image = image.convert("RGB")
    if letterbox:
        image = pad_to_square(image)
    inputs = processor(images=image, return_tensors="pt").to(device)
    feat = _pooled(model.get_image_features(**inputs))  # [1, D]
    feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
    return feat.to(torch.float32)


def apply_prompt(template, caption):
    """`template` may contain a `{}` placeholder; otherwise it is used as a
    prefix. Empty template returns the raw caption (original behavior)."""
    if not template:
        return caption
    if "{}" in template:
        return template.format(caption)
    return f"{template} {caption}".strip()


@torch.no_grad()
def encode_texts(model, processor, texts, device):
    inputs = processor(
        text=texts,
        padding="max_length",
        max_length=TEXT_MAX_LENGTH,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    feat = _pooled(model.get_text_features(**inputs))   # [N, D]
    feat = feat / feat.norm(p=2, dim=-1, keepdim=True)
    return feat.to(torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, help="SigLIP 2 HF checkpoint")
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--mode", default="image", choices=["image", "text"],
                    help="image: cosine(cartoon, caption); text: cosine(description, caption)")
    ap.add_argument("--limit", type=int, default=None, help="cap #items (smoke test)")
    ap.add_argument("--prompt", default="",
                    help="caption prompt template (image mode only). Use a '{}' "
                         "placeholder or a bare prefix, e.g. "
                         "'a new yorker cartoon with winning caption: {}'")
    ap.add_argument("--letterbox", action="store_true",
                    help="pad cartoons to square before resize (avoids aspect distortion)")
    ap.add_argument("--out-dir", default="runs/v34_siglip")
    args = ap.parse_args()

    device = select_device()
    # fp16 weights on CUDA roughly halve memory/latency; argmax over cosine is
    # unaffected. Keep fp32 on CPU/MPS for numerical safety.
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"Device: {device}  dtype: {dtype}")
    print(f"Loading SigLIP 2: {args.model}")
    model = AutoModel.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model)

    print(f"Loading Hessel matching split: {args.split}")
    ds = load_dataset("jmhessel/newyorker_caption_contest", "matching")[args.split]
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    # Prompt wrapping only applies in image mode (text mode is a pure
    # description-vs-caption ablation; wrapping one side would be asymmetric).
    use_prompt = bool(args.prompt) and args.mode == "image"
    if args.prompt and args.mode == "text":
        print("Note: --prompt is ignored in text mode (kept symmetric).")

    model_tag = args.model.split("/")[-1].replace(".", "-")
    tags = "".join([
        "_prompt" if use_prompt else "",
        "_letterbox" if args.letterbox else "",
    ])
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f"zeroshot_{model_tag}_{args.mode}{tags}")
    jsonl_path, json_path = stem + ".jsonl", stem + ".json"

    correct, n, parse_fail = 0, 0, 0
    with open(jsonl_path, "w") as fout:
        for ex in tqdm(ds, desc=f"siglip-{args.mode}"):
            captions = ex["caption_choices"]            # list of 5 strings
            gold_letter = ex["label"]                    # "A".."E"
            gold_idx = LETTER2IDX.get(gold_letter)
            if gold_idx is None:
                parse_fail += 1
                continue

            cap_texts = [apply_prompt(args.prompt, c) for c in captions] if use_prompt else captions
            cap_feats = encode_texts(model, processor, cap_texts, device)   # [5, D]
            if args.mode == "image":
                query = encode_image(model, processor, ex["image"], device, dtype,
                                     letterbox=args.letterbox)              # [1, D]
            else:  # text-only ablation: scene description vs captions
                query = encode_texts(model, processor, [ex["from_description"]], device)  # [1, D]

            sims = (query @ cap_feats.T).squeeze(0)      # [5]
            pred_idx = int(sims.argmax().item())
            is_correct = int(pred_idx == gold_idx)
            correct += is_correct
            n += 1

            fout.write(json.dumps({
                "pred": IDX2LETTER[pred_idx],
                "gold": gold_letter,
                "correct": bool(is_correct),
                "sims": [round(float(s), 4) for s in sims.tolist()],
            }) + "\n")

    acc = correct / n if n else 0.0
    lo, hi = wilson_ci(correct, n)
    summary = {
        "model": args.model,
        "split": args.split,
        "mode": args.mode,
        "prompt": args.prompt if use_prompt else "",
        "letterbox": bool(args.letterbox),
        "n": n,
        "parse_failures": parse_fail,
        "correct": correct,
        "accuracy": acc,
        "wilson95_lo": lo,
        "wilson95_hi": hi,
    }
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 56)
    print(f"  Model:           {args.model}")
    print(f"  Mode:            {args.mode}  ({'cartoon' if args.mode=='image' else 'description'} vs caption)")
    print(f"  Prompt:          {repr(args.prompt) if use_prompt else '(none)'}")
    print(f"  Letterbox:       {bool(args.letterbox)}")
    print(f"  Split:           {args.split}")
    print(f"  Items scored:    {n}  (parse failures: {parse_fail})")
    print(f"  Correct:         {correct}")
    print(f"  Accuracy:        {acc*100:.2f}%")
    print(f"  95% Wilson CI:   [{lo*100:.2f}%, {hi*100:.2f}%]")
    print(f"  Results saved:   {jsonl_path}")
    print(f"  Summary saved:   {json_path}")
    print("=" * 56)


if __name__ == "__main__":
    main()
