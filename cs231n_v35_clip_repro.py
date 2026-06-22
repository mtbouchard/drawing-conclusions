# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import argparse
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.transforms import (
    Compose, Resize, CenterCrop, ToTensor, Normalize,
    RandomHorizontalFlip, RandomGrayscale, ColorJitter,
)
from torch.utils.data import Dataset, DataLoader

from transformers import CLIPModel, CLIPTokenizerFast
from datasets import load_dataset
from tqdm import tqdm

from cv_utils import fold_configs, print_cv_report

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

LETTER2IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
IDX2LETTER = {v: k for k, v in LETTER2IDX.items()}

# CLIP image normalization constants (identical to Hessel / OpenAI CLIP).
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def set_seed(seed=1):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def wilson_ci(k, n, z=1.96):
    """95% Wilson interval — same as frontier_eval/v3.4 for comparability."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (center - half, center + half)


# ──────────────────────────────────────────────────────────────────────────
# Image transforms — faithful port of Hessel's SquarePad + augmentation.
# ──────────────────────────────────────────────────────────────────────────
class SquarePad:
    """Pad to a centered square with black (0) fill, so the whole cartoon is
    preserved (no center-crop loss). Matches train_clip.py's SquarePad."""
    def __call__(self, image):
        w, h = image.size
        max_wh = max(w, h)
        p_left = (max_wh - w) // 2
        p_top = (max_wh - h) // 2
        p_right = max_wh - w - p_left
        p_bottom = max_wh - h - p_top
        return TF.pad(image, (p_left, p_top, p_right, p_bottom), fill=0, padding_mode="constant")


def build_transforms(n_px, pad=True, augment=True):
    to_rgb = lambda im: im.convert("RGB")
    norm = Normalize(CLIP_MEAN, CLIP_STD)
    if pad:
        head = [SquarePad(), Resize(n_px, interpolation=Image.BICUBIC)]
    else:
        head = [Resize(n_px, interpolation=Image.BICUBIC), CenterCrop(n_px)]
    if augment:
        aug = [RandomHorizontalFlip(), RandomGrayscale(),
               ColorJitter(brightness=.5, hue=.3)]
    else:
        aug = []
    return Compose(head + aug + [to_rgb, ToTensor(), norm])


# ──────────────────────────────────────────────────────────────────────────
# Dataset — from-pixels matching: image + 5 caption choices + label.
# ──────────────────────────────────────────────────────────────────────────
class MatchingDataset(Dataset):
    def __init__(self, hf_split, tokenizer, transform, prefix="", max_length=77):
        self.data = hf_split
        self.tokenizer = tokenizer
        self.transform = transform
        self.prefix = prefix
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ex = self.data[idx]
        img = ex["image"]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        pixel_values = self.transform(img)

        choices = ex["caption_choices"]
        if self.prefix:
            choices = [(self.prefix + c).strip() for c in choices]
        tok = self.tokenizer(
            choices, padding="max_length", truncation=True,
            max_length=self.max_length, return_tensors="pt",
        )
        return {
            "pixel_values": pixel_values,                 # [3, H, W]
            "input_ids": tok["input_ids"],                # [5, 77]
            "attention_mask": tok["attention_mask"],      # [5, 77]
            "label": LETTER2IDX[ex["label"]],
            "instance_id": ex.get("instance_id", str(idx)),
            "contest_number": ex.get("contest_number", -1),
        }


def collate(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),       # [B,3,H,W]
        "input_ids": torch.stack([b["input_ids"] for b in batch]),             # [B,5,77]
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),   # [B,5,77]
        "labels": torch.tensor([b["label"] for b in batch], dtype=torch.long),
        "instance_id": [b["instance_id"] for b in batch],
        "contest_number": [b["contest_number"] for b in batch],
    }


# ──────────────────────────────────────────────────────────────────────────
# Scoring — pure CLIP cosine over the 5 choices (Hessel's clip_forward).
# ──────────────────────────────────────────────────────────────────────────
def _pooled(out):
    """Extract the projected embedding tensor across transformers versions.

    transformers >= 5.x: CLIPModel.get_{image,text}_features return a
    BaseModelOutputWithPooling whose `.pooler_output` has been overwritten with
    the projected embedding (visual_projection / text_projection applied) — i.e.
    exactly the vector used for cosine scoring. Older versions returned that
    tensor directly; `@can_return_tuple` may instead yield a tuple whose index 1
    is pooler_output.
    """
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    if isinstance(out, (tuple, list)):
        return out[1] if len(out) > 1 else out[0]
    return out


def cosine_logits(model, pixel_values, input_ids, attention_mask):
    """Global single-vector cosine (CLS·EOS) — Hessel's clip_forward."""
    B, K, L = input_ids.shape
    img = _pooled(model.get_image_features(pixel_values=pixel_values))     # [B, D]
    img = F.normalize(img, dim=-1)
    txt = _pooled(model.get_text_features(
        input_ids=input_ids.reshape(B * K, L),
        attention_mask=attention_mask.reshape(B * K, L),
    ))                                                                     # [B*K, D]
    txt = F.normalize(txt, dim=-1).reshape(B, K, -1)
    scale = model.logit_scale.exp().clamp(max=100.0)
    return scale * (img.unsqueeze(1) * txt).sum(-1)                        # [B, K]


# ── Late interaction (ColBERT-style MaxSim) ───────────────────────────────
# Instead of pooling each side to ONE vector, keep per-patch image tokens and
# per-word caption tokens (projected into CLIP's joint space, like v3.3 does for
# the CLS), then score = mean over caption tokens of the MAX similarity to any
# image patch. This captures a single word<->region link (e.g. a caption word
# referring to one unusual object) that a global cosine averages away. We mean
# (not sum) over caption tokens so longer captions aren't systematically favored
# when comparing the 5 choices for one image.
def _token_image_embeds(model, pixel_values):
    vis = model.vision_model(pixel_values=pixel_values)
    h = vis.last_hidden_state                                # [B, N, vis_dim] (pre post-LN)
    h = model.vision_model.post_layernorm(h)                 # match projection scale
    emb = model.visual_projection(h)                         # [B, N, D]
    return F.normalize(emb, dim=-1)


def _token_text_embeds(model, input_ids, attention_mask):
    txt = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
    h = txt.last_hidden_state                                # [BK, L, txt_dim] (post final-LN)
    emb = model.text_projection(h)                           # [BK, L, D]
    return F.normalize(emb, dim=-1)


def maxsim_logits(model, pixel_values, input_ids, attention_mask):
    B, K, L = input_ids.shape
    img = _token_image_embeds(model, pixel_values)                          # [B, N, D]
    cap = _token_text_embeds(model, input_ids.reshape(B * K, L),
                             attention_mask.reshape(B * K, L))              # [BK, L, D]
    cap = cap.reshape(B, K, L, cap.size(-1))
    sims = torch.einsum("bkld,bnd->bkln", cap, img)                         # [B,K,L,N]
    maxsim = sims.max(dim=-1).values                                       # [B,K,L]
    mask = attention_mask.to(maxsim.dtype)                                  # [B,K,L]
    tok_counts = mask.sum(-1).clamp(min=1.0)                                # [B,K]
    mean_maxsim = (maxsim * mask).sum(-1) / tok_counts                      # [B,K]
    scale = model.logit_scale.exp().clamp(max=100.0)
    return scale * mean_maxsim


def compute_logits(model, pixel_values, input_ids, attention_mask, score="cosine"):
    if score == "cosine":
        return cosine_logits(model, pixel_values, input_ids, attention_mask)
    if score == "maxsim":
        return maxsim_logits(model, pixel_values, input_ids, attention_mask)
    # hybrid: sum the two scaled logit tensors (global + late interaction)
    return (cosine_logits(model, pixel_values, input_ids, attention_mask)
            + maxsim_logits(model, pixel_values, input_ids, attention_mask))


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, score="cosine", collect=False):
    model.eval()
    correct, n = 0, 0
    records = []
    for batch in tqdm(loader, desc="eval", leave=False):
        pv = batch["pixel_values"].to(device)
        ii = batch["input_ids"].to(device)
        am = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = compute_logits(model, pv, ii, am, score)
        preds = logits.argmax(-1)
        correct += (preds == labels).sum().item()
        n += labels.numel()
        if collect:
            for j in range(labels.numel()):
                records.append({
                    "instance_id": batch["instance_id"][j],
                    "contest_number": batch["contest_number"][j],
                    "pred": IDX2LETTER[int(preds[j])],
                    "gold": IDX2LETTER[int(labels[j])],
                    "correct": bool(preds[j] == labels[j]),
                })
    return correct / n if n else 0.0, records


def run_fold(args, config, device, amp_dtype, out_tag=""):
    """Train + best-val-restore + test on a SINGLE dataset config (one fold).
    Returns (summary_dict, test_records). The checkpoint is always written to
    best_model.pt (overwritten per fold to bound disk); results/predictions are
    tagged with out_tag so per-fold files don't clobber."""
    set_seed(args.seed)
    print(f"\nLoading CLIP: {args.clip_model}")
    model = CLIPModel.from_pretrained(args.clip_model)
    tokenizer = CLIPTokenizerFast.from_pretrained(args.clip_model)
    n_px = model.config.vision_config.image_size
    print(f"Input resolution: {n_px}px  | config: {config}")

    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    if args.freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        model.logit_scale.requires_grad = True
    model.to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Params: total {total:,} | trainable {trainable:,} ({100*trainable/total:.1f}%)")

    print(f"Loading dataset: jmhessel/newyorker_caption_contest [{config}]")
    ds = load_dataset("jmhessel/newyorker_caption_contest", config)
    train_split, val_split, test_split = ds["train"], ds["validation"], ds["test"]
    if args.limit_train:
        train_split = train_split.select(range(min(args.limit_train, len(train_split))))
    if args.limit_eval:
        val_split = val_split.select(range(min(args.limit_eval, len(val_split))))
        test_split = test_split.select(range(min(args.limit_eval, len(test_split))))
    print(f"train/val/test = {len(train_split)}/{len(val_split)}/{len(test_split)}")

    train_tf = build_transforms(n_px, pad=args.pad, augment=args.augment)
    eval_tf = build_transforms(n_px, pad=args.pad, augment=False)
    train_ds = MatchingDataset(train_split, tokenizer, train_tf, prefix=args.prefix)
    val_ds = MatchingDataset(val_split, tokenizer, eval_tf, prefix=args.prefix)
    test_ds = MatchingDataset(test_split, tokenizer, eval_tf, prefix=args.prefix)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             collate_fn=collate, num_workers=args.num_workers, pin_memory=True)

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )

    def lr_lambda(step):
        return float(step) / float(max(1.0, args.warmup)) if step < args.warmup else 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=(amp_dtype == torch.float16))
    loss_fn = nn.CrossEntropyLoss()

    best_val, best_path = 0.0, os.path.join(args.out_dir, "best_model.pt")
    for epoch in range(args.epochs):
        model.train()
        run_loss, run_correct, seen = 0.0, 0, 0
        optim.zero_grad()
        bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"epoch {epoch}")
        for i, batch in bar:
            pv = batch["pixel_values"].to(device)
            ii = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = compute_logits(model, pv, ii, am, args.score)
                loss = loss_fn(logits, labels) / args.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(train_loader):
                scaler.step(optim)
                scaler.update()
                optim.zero_grad()
                sched.step()
            run_loss += loss.item() * args.grad_accum
            run_correct += (logits.argmax(-1) == labels).sum().item()
            seen += labels.numel()
            bar.set_description(f"epoch {epoch} loss={run_loss/(i+1):.4f} acc={run_correct/seen:.4f}")

        val_acc, _ = evaluate(model, val_loader, device, amp_dtype, score=args.score)
        print(f"[epoch {epoch}] train_acc={run_correct/seen:.4f}  val_acc={val_acc:.4f}")
        if val_acc > best_val:
            best_val = val_acc
            torch.save({"model_state_dict": model.state_dict(), "args": vars(args),
                        "best_val": best_val, "epoch": epoch}, best_path)
            print(f"  ↑ new best val_acc={best_val:.4f} — saved {best_path}")

    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device)["model_state_dict"])
    test_acc, records = evaluate(model, test_loader, device, amp_dtype, score=args.score, collect=True)
    n = len(records)
    correct = sum(r["correct"] for r in records)
    lo, hi = wilson_ci(correct, n)

    with open(os.path.join(args.out_dir, f"test_predictions{out_tag}.jsonl"), "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    summary = {
        "clip_model": args.clip_model, "config": config, "prefix": args.prefix,
        "score": args.score,
        "lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size,
        "grad_accum": args.grad_accum, "augment": args.augment, "pad": args.pad,
        "freeze_backbone": args.freeze_backbone,
        "best_val_acc": best_val, "test_acc": test_acc, "test_n": n,
        "test_correct": correct,
        "wilson95_lo": lo, "wilson95_hi": hi,
    }
    with open(os.path.join(args.out_dir, f"results{out_tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 56)
    print(f"  Backbone:      {args.clip_model}")
    print(f"  Score:         {args.score}")
    print(f"  Config:        {config}  (pad={args.pad}, aug={args.augment})")
    print(f"  Best val acc:  {best_val*100:.2f}%")
    print(f"  Test acc:      {test_acc*100:.2f}%  (n={n})")
    print(f"  95% Wilson CI: [{lo*100:.2f}%, {hi*100:.2f}%]")
    print(f"  Reference:     Hessel fine-tuned CLIP ~62.3% | zero-shot 56.6%")
    print(f"  Saved:         {args.out_dir}/results{out_tag}.json, test_predictions{out_tag}.jsonl")
    print("=" * 56)
    return summary, records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-model", default="openai/clip-vit-large-patch14-336",
                    help="HF CLIP checkpoint (swap for a stronger-pretrained backbone)")
    ap.add_argument("--config", default="matching_from_pixels",
                    help="HF dataset config (Hessel trains on matching_from_pixels)")
    ap.add_argument("--cv", action="store_true",
                    help="5-fold CV: train+eval a FRESH model on each fold (0-4) of "
                         "--config; report mean±std + pooled CI. Trains 5x.")
    ap.add_argument("--prefix", default="", help="caption prompt prefix")
    ap.add_argument("--score", choices=["cosine", "maxsim", "both"], default="cosine",
                    help="cosine: global CLS·EOS (Hessel anchor); maxsim: ColBERT "
                         "late interaction over patch/word tokens; both: their sum")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.01)  # AdamW default (Hessel left it default)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp", choices=["bf16", "fp16", "none"], default="bf16")
    ap.add_argument("--grad-checkpoint", action="store_true", default=True,
                    help="enable vision-tower gradient checkpointing (saves memory)")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    ap.add_argument("--no-aug", dest="augment", action="store_false", default=True)
    ap.add_argument("--no-pad", dest="pad", action="store_false", default=True)
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="ablation: freeze CLIP, train only logit_scale (sanity, not the recipe)")
    ap.add_argument("--limit-train", type=int, default=None, help="cap train items (smoke test)")
    ap.add_argument("--limit-eval", type=int, default=None, help="cap eval items (smoke test)")
    ap.add_argument("--out-dir", default="runs/v35_clip_repro")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    device = select_device()
    amp_dtype = None
    if device.type == "cuda" and args.amp != "none":
        amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Device: {device}  AMP: {args.amp}  config: {args.config}  cv={args.cv}")

    if not args.cv:
        run_fold(args, args.config, device, amp_dtype, out_tag="")
        return

    # 5-fold CV: train a FRESH model per fold, then aggregate (mean±std + pooled).
    fold_rows, pooled_hits = [], {}
    for cfg in fold_configs(args.config):
        print(f"\n{'#' * 60}\n# FOLD: {cfg}\n{'#' * 60}")
        summary, records = run_fold(args, cfg, device, amp_dtype, out_tag=f"_{cfg}")
        fold_rows.append({"config": cfg, "n": summary["test_n"],
                          "correct": summary["test_correct"], "acc": summary["test_acc"]})
        for r in records:
            pooled_hits[r["instance_id"]] = r["correct"]

    report = print_cv_report(
        f"{args.clip_model} — 5-fold CV (trained, {args.config})",
        fold_rows, pooled_hits,
        references="Hessel fine-tuned CLIP ~62.3% | zero-shot 56.6%")
    report.update({"clip_model": args.clip_model, "base_config": args.config,
                   "score": args.score})
    with open(os.path.join(args.out_dir, "results_cv.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved: {args.out_dir}/results_cv.json")


if __name__ == "__main__":
    main()
