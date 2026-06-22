# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import argparse
import copy
import os
import json
import math
from dataclasses import dataclass, asdict, replace

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from transformers import (
    AutoTokenizer, AutoModel,
    CLIPModel, CLIPProcessor, CLIPTokenizerFast,
)
from datasets import load_dataset
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from PIL import Image

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


# ─────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────
@dataclass
class Config:
    dataset_fraction: float = 1.0
    batch_size: int = 16        # conservative for dual cross-attn memory
    num_workers: int = 4

    clip_model_name: str = "openai/clip-vit-large-patch14"
    txt_model_name: str = "distilbert-base-uncased"
    txt_max_length: int = 128

    # Which text field feeds the cross-attention (reasoning ablation):
    #   from_description          scene + uncanny reasoning + entities (+choices) [v3.3 default]
    #   image_description         scene only (no reasoning, no choices)
    #   image_uncanny_description the "why it's absurd" reasoning only
    #   none                      empty -> our architecture with NO reasoning text
    desc_source: str = "from_description"

    # Cross-attention config
    num_img_cross_attn_layers: int = 2    # image-side cross-attn depth
    num_cap_cross_attn_layers: int = 2    # caption-side cross-attn depth
    num_attn_heads: int = 8
    dropout: float = 0.15

    # Freezing
    freeze_clip_vision: bool = True
    clip_vision_unfreeze_last_n: int = 4
    freeze_clip_text: bool = True
    clip_text_unfreeze_last_n: int = 2

    # Training
    num_epochs: int = 10
    lr: float = 3e-5
    pretrained_lr_multiplier: float = 0.1
    weight_decay: float = 0.05
    warmup_fraction: float = 0.1
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1
    early_stopping_patience: int = 5
    gradient_accumulation_steps: int = 1
    use_amp: bool = True

    save_best_model: bool = True
    model_save_path: str = "best_model.pt"


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─────────────────────────────────────────────────────────────
# Data pipeline (same as v3.1/v3.2)
# ─────────────────────────────────────────────────────────────
LETTER2IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}

def build_clip_preprocess_fn(clip_processor, clip_tokenizer, desc_source="from_description"):
    def preprocess_batch(batch):
        all_desc_ids, all_desc_masks = [], []
        all_caps_ids, all_caps_masks = [], []
        all_images, labels = [], []
        n = len(batch["label"])
        descs = [""] * n if desc_source == "none" else batch[desc_source]
        for desc, caps, label_letter, img in zip(
            descs, batch["caption_choices"],
            batch["label"], batch["image"],
        ):
            desc_tok = clip_tokenizer(desc, padding="max_length", truncation=True,
                                       max_length=77, return_tensors=None)
            all_desc_ids.append(desc_tok["input_ids"])
            all_desc_masks.append(desc_tok["attention_mask"])
            cap_ids, cap_masks = [], []
            for cap in caps:
                cap_tok = clip_tokenizer(cap, padding="max_length", truncation=True,
                                          max_length=77, return_tensors=None)
                cap_ids.append(cap_tok["input_ids"])
                cap_masks.append(cap_tok["attention_mask"])
            all_caps_ids.append(cap_ids)
            all_caps_masks.append(cap_masks)
            if not isinstance(img, Image.Image): img = Image.fromarray(img)
            img = img.convert("RGB")
            pv = clip_processor(images=img, return_tensors="pt")["pixel_values"]
            all_images.append(pv.squeeze(0).tolist())
            labels.append(LETTER2IDX[label_letter])
        return {
            "desc_input_ids": all_desc_ids, "desc_attention_mask": all_desc_masks,
            "caption_input_ids": all_caps_ids, "caption_attention_mask": all_caps_masks,
            "images": all_images, "labels": labels,
        }
    return preprocess_batch

def build_distilbert_preprocess_fn(tokenizer, clip_processor, max_length=128, desc_source="from_description"):
    def preprocess_batch(batch):
        all_desc_ids, all_desc_masks = [], []
        all_caps_ids, all_caps_masks = [], []
        all_images, labels = [], []
        n = len(batch["label"])
        descs = [""] * n if desc_source == "none" else batch[desc_source]
        for desc, caps, label_letter, img in zip(
            descs, batch["caption_choices"],
            batch["label"], batch["image"],
        ):
            desc_tok = tokenizer(desc, padding="max_length", truncation=True,
                                  max_length=max_length, return_tensors=None)
            all_desc_ids.append(desc_tok["input_ids"])
            all_desc_masks.append(desc_tok["attention_mask"])
            cap_ids, cap_masks = [], []
            for cap in caps:
                cap_tok = tokenizer(cap, padding="max_length", truncation=True,
                                     max_length=max_length, return_tensors=None)
                cap_ids.append(cap_tok["input_ids"])
                cap_masks.append(cap_tok["attention_mask"])
            all_caps_ids.append(cap_ids)
            all_caps_masks.append(cap_masks)
            if not isinstance(img, Image.Image): img = Image.fromarray(img)
            img = img.convert("RGB")
            pv = clip_processor(images=img, return_tensors="pt")["pixel_values"]
            all_images.append(pv.squeeze(0).tolist())
            labels.append(LETTER2IDX[label_letter])
        return {
            "desc_input_ids": all_desc_ids, "desc_attention_mask": all_desc_masks,
            "caption_input_ids": all_caps_ids, "caption_attention_mask": all_caps_masks,
            "images": all_images, "labels": labels,
        }
    return preprocess_batch

def collate_fn(batch):
    return {
        "desc_input_ids": torch.tensor([i["desc_input_ids"] for i in batch], dtype=torch.long),
        "desc_attention_mask": torch.tensor([i["desc_attention_mask"] for i in batch], dtype=torch.long),
        "caption_input_ids": torch.tensor([i["caption_input_ids"] for i in batch], dtype=torch.long),
        "caption_attention_mask": torch.tensor([i["caption_attention_mask"] for i in batch], dtype=torch.long),
        "images": torch.stack([torch.tensor(i["images"], dtype=torch.float32) for i in batch]),
        "labels": torch.tensor([i["labels"] for i in batch], dtype=torch.long),
    }

def make_loader(dataset_split, preprocess_fn, cfg, shuffle=True):
    raw = dataset_split.shuffle(seed=42)
    size = int(len(raw) * cfg.dataset_fraction)
    subset = raw.select(range(size))
    data = subset.map(preprocess_fn, batched=True, batch_size=cfg.batch_size,
                      remove_columns=raw.column_names, load_from_cache_file=True)
    return DataLoader(data, batch_size=cfg.batch_size, shuffle=shuffle,
                      collate_fn=collate_fn, num_workers=cfg.num_workers, pin_memory=True)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def get_eos_indices(input_ids, eos_token_id=49407):
    return (input_ids == eos_token_id).float().argmax(dim=-1)


def print_param_stats(model, model_name):
    """Print total vs trainable parameter count for every model variant."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100 * trainable / total if total else 0.0
    print(f"  [{model_name}] Total params: {total:,}, Trainable: {trainable:,} ({pct:.1f}%)")
    return trainable


class CrossAttentionBlock(nn.Module):
    """Cross-attention block that works at any dimension."""
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout),
        )
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, query, kv, key_padding_mask=None):
        attn_out, _ = self.attn(query, kv, kv, key_padding_mask=key_padding_mask)
        query = self.ln1(query + attn_out)
        query = self.ln2(query + self.ffn(query))
        return query


# ─────────────────────────────────────────────────────────────
# Model 1: Text-Only Baseline
# ─────────────────────────────────────────────────────────────
class TextOnlyModel(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased"):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.scorer = nn.Linear(self.bert.config.hidden_size, 1)
        print_param_stats(self, "Text-Only (DistilBERT)")

    def forward(self, desc_input_ids, desc_attention_mask,
                caption_input_ids, caption_attention_mask, **kwargs):
        B, K, L = caption_input_ids.size()
        desc_exp = desc_input_ids.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
        desc_mask_exp = desc_attention_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
        cap_flat = caption_input_ids.view(B * K, L)
        cap_mask_flat = caption_attention_mask.view(B * K, L)
        input_ids = torch.cat([desc_exp, cap_flat], dim=1)
        attn_mask = torch.cat([desc_mask_exp, cap_mask_flat], dim=1)
        out = self.bert(input_ids=input_ids, attention_mask=attn_mask)
        scores = self.scorer(out.last_hidden_state[:, 0, :]).view(B, K)
        return scores


# ─────────────────────────────────────────────────────────────
# Model 2: CLIP Cosine Similarity (baseline, unchanged)
# ─────────────────────────────────────────────────────────────
class CLIPSimilarityModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        clip = CLIPModel.from_pretrained(cfg.clip_model_name)
        self.vision_model = clip.vision_model
        self.text_model = clip.text_model
        self.visual_projection = clip.visual_projection
        self.text_projection = clip.text_projection
        self.log_temperature = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        if cfg.freeze_clip_vision:
            for p in self.vision_model.parameters(): p.requires_grad = False
            if cfg.clip_vision_unfreeze_last_n > 0:
                for layer in self.vision_model.encoder.layers[-cfg.clip_vision_unfreeze_last_n:]:
                    for p in layer.parameters(): p.requires_grad = True
        if cfg.freeze_clip_text:
            for p in self.text_model.parameters(): p.requires_grad = False
            if cfg.clip_text_unfreeze_last_n > 0:
                for layer in self.text_model.encoder.layers[-cfg.clip_text_unfreeze_last_n:]:
                    for p in layer.parameters(): p.requires_grad = True
        if cfg.clip_vision_unfreeze_last_n == 0:
            for p in self.visual_projection.parameters(): p.requires_grad = False
        if cfg.clip_text_unfreeze_last_n == 0:
            for p in self.text_projection.parameters(): p.requires_grad = False
        print_param_stats(self, "CLIP Cosine Similarity")

    def forward(self, images, caption_input_ids, caption_attention_mask, **kwargs):
        B, K, L = caption_input_ids.size()
        vis_out = self.vision_model(pixel_values=images)
        img_emb = F.normalize(self.visual_projection(vis_out.pooler_output), dim=-1)
        flat_ids = caption_input_ids.view(B * K, L)
        flat_mask = caption_attention_mask.view(B * K, L)
        txt_out = self.text_model(input_ids=flat_ids, attention_mask=flat_mask)
        eos_idx = get_eos_indices(flat_ids)
        txt_eos = txt_out.last_hidden_state[torch.arange(B * K, device=flat_ids.device), eos_idx]
        cap_emb = F.normalize(self.text_projection(txt_eos), dim=-1).view(B, K, -1)
        temp = self.log_temperature.exp().clamp(max=100.0)
        return torch.einsum("bd,bkd->bk", img_emb, cap_emb) * temp


# ─────────────────────────────────────────────────────────────
# Model 3: Early-Projection Cross-Attention v3.3 ★
#
# Image side enriches IN the 768-d joint embedding space (after
# visual_projection), so cross-attention and the gated blend act
# directly on the vector used for cosine scoring. The description
# is used natively (768-d), eliminating v3.2's 768->1024 up-proj.
#
# Caption side is identical to v3.2 (enrich tokens at 768-d native,
# then text_projection). Two interpretable gates are retained.
# ─────────────────────────────────────────────────────────────
class EarlyProjCrossAttentionV33(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        clip = CLIPModel.from_pretrained(cfg.clip_model_name)
        self.vision_model = clip.vision_model
        self.text_model = clip.text_model
        self.visual_projection = clip.visual_projection   # 1024 → 768 (joint)
        self.text_projection = clip.text_projection       # 768 → 768 (joint)

        vision_dim = self.vision_model.config.hidden_size  # 1024
        text_dim = self.text_model.config.hidden_size      # 768
        joint_dim = self.visual_projection.out_features    # 768 (shared space)

        print(f"  Vision dim: {vision_dim}, Text dim: {text_dim}, Joint dim: {joint_dim}")

        # ── Image-side cross-attention now at JOINT dim (768) ──
        # Description is native 768 — NO up-projection bridge (the v3.2 fix).
        self.img_cross_attn = nn.ModuleList([
            CrossAttentionBlock(joint_dim, cfg.num_attn_heads, cfg.dropout)
            for _ in range(cfg.num_img_cross_attn_layers)
        ])

        # ── Caption-side cross-attention (text_dim = 768, native) — same as v3.2 ──
        self.cap_cross_attn = nn.ModuleList([
            CrossAttentionBlock(text_dim, cfg.num_attn_heads, cfg.dropout)
            for _ in range(cfg.num_cap_cross_attn_layers)
        ])

        # ── Separate gates for image and caption ──
        self.img_gate = nn.Parameter(torch.tensor(1.0))   # sigmoid(1.0) ≈ 0.73
        self.cap_gate = nn.Parameter(torch.tensor(0.0))   # sigmoid(0.0) = 0.50

        # ── Temperature ──
        self.log_temperature = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

        # ── Freeze CLIP ──
        if cfg.freeze_clip_vision:
            self._freeze_vision(cfg.clip_vision_unfreeze_last_n)
        if cfg.freeze_clip_text:
            self._freeze_text(cfg.clip_text_unfreeze_last_n)
        if cfg.clip_vision_unfreeze_last_n == 0:
            for p in self.visual_projection.parameters(): p.requires_grad = False
        if cfg.clip_text_unfreeze_last_n == 0:
            for p in self.text_projection.parameters(): p.requires_grad = False

        print_param_stats(self, "Early-Proj Cross-Attention v3.3")

    def _freeze_vision(self, n):
        for p in self.vision_model.parameters(): p.requires_grad = False
        if n > 0:
            for layer in self.vision_model.encoder.layers[-n:]:
                for p in layer.parameters(): p.requires_grad = True
            if hasattr(self.vision_model, "post_layernorm"):
                for p in self.vision_model.post_layernorm.parameters(): p.requires_grad = True

    def _freeze_text(self, n):
        for p in self.text_model.parameters(): p.requires_grad = False
        if n > 0:
            for layer in self.text_model.encoder.layers[-n:]:
                for p in layer.parameters(): p.requires_grad = True
            if hasattr(self.text_model, "final_layer_norm"):
                for p in self.text_model.final_layer_norm.parameters(): p.requires_grad = True

    def forward(self, images, desc_input_ids, desc_attn_mask,
                caption_input_ids, caption_attention_mask):
        B, K, L_cap = caption_input_ids.size()
        device = images.device

        # ═══════════════════════════════════════════════
        # 1. Encode description ONCE (native 768-d text space)
        # ═══════════════════════════════════════════════
        desc_out = self.text_model(
            input_ids=desc_input_ids, attention_mask=desc_attn_mask
        )
        desc_hidden = desc_out.last_hidden_state           # [B, L_desc, 768]
        desc_padding_mask = (desc_attn_mask == 0)           # [B, L_desc]

        # ═══════════════════════════════════════════════
        # 2. IMAGE SIDE: project FIRST, then enrich in joint space
        # ═══════════════════════════════════════════════
        vis_out = self.vision_model(pixel_values=images)
        patches = vis_out.last_hidden_state                 # [B, 257, 1024]

        # Match the scale visual_projection expects (it was trained on the
        # post-layernormed CLS), then project every patch into joint 768-d.
        patches = self.vision_model.post_layernorm(patches)  # [B, 257, 1024]
        patches_proj = self.visual_projection(patches)       # [B, 257, 768]

        # Original (un-enriched) projected CLS == standard CLIP image embedding.
        img_proj_original_cls = patches_proj[:, 0, :]        # [B, 768]

        # Cross-attention IN the joint space: patches attend to native description.
        enriched = patches_proj
        for layer in self.img_cross_attn:
            enriched = layer(
                enriched, desc_hidden,
                key_padding_mask=desc_padding_mask,
            )
        enriched_img_cls = enriched[:, 0, :]                 # [B, 768]

        # Gated blend (joint space) — no projection afterward; already aligned.
        img_alpha = torch.sigmoid(self.img_gate)
        blended_img = img_alpha * enriched_img_cls + (1 - img_alpha) * img_proj_original_cls
        img_emb = F.normalize(blended_img, dim=-1)           # [B, 768]

        # ═══════════════════════════════════════════════
        # 3. CAPTION SIDE: enrich each caption with description (unchanged v3.2)
        # ═══════════════════════════════════════════════
        flat_cap_ids = caption_input_ids.view(B * K, L_cap)
        flat_cap_mask = caption_attention_mask.view(B * K, L_cap)
        cap_out = self.text_model(input_ids=flat_cap_ids, attention_mask=flat_cap_mask)
        cap_hidden = cap_out.last_hidden_state              # [B*K, L_cap, 768]

        eos_idx = get_eos_indices(flat_cap_ids)
        cap_eos_original = cap_hidden[torch.arange(B * K, device=device), eos_idx]

        desc_for_cap = desc_hidden.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, -1, desc_hidden.size(-1))
        desc_mask_for_cap = desc_padding_mask.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)

        enriched_cap = cap_hidden
        for layer in self.cap_cross_attn:
            enriched_cap = layer(
                enriched_cap, desc_for_cap,
                key_padding_mask=desc_mask_for_cap,
            )

        enriched_cap_eos = enriched_cap[torch.arange(B * K, device=device), eos_idx]

        cap_alpha = torch.sigmoid(self.cap_gate)
        blended_cap = cap_alpha * enriched_cap_eos + (1 - cap_alpha) * cap_eos_original
        cap_emb = F.normalize(self.text_projection(blended_cap), dim=-1).view(B, K, -1)

        # ═══════════════════════════════════════════════
        # 4. Score: cosine similarity in CLIP's aligned space
        # ═══════════════════════════════════════════════
        temp = self.log_temperature.exp().clamp(max=100.0)
        scores = torch.einsum("bd,bkd->bk", img_emb, cap_emb) * temp

        return scores


# ─────────────────────────────────────────────────────────────
# LR Scheduler
# ─────────────────────────────────────────────────────────────
def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        progress = float(step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────
class Trainer:
    def __init__(self, model, cfg, device, model_type="cross_attention"):
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.model_type = model_type

        pretrained_params, new_params = [], []
        pretrained_names = {"vision_model", "text_model", "bert",
                            "visual_projection", "text_projection"}
        for name, param in model.named_parameters():
            if not param.requires_grad: continue
            if any(pn in name for pn in pretrained_names):
                pretrained_params.append(param)
            else:
                new_params.append(param)

        self.optimizer = optim.AdamW([
            {"params": pretrained_params, "lr": cfg.lr * cfg.pretrained_lr_multiplier,
             "weight_decay": cfg.weight_decay},
            {"params": new_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        ])
        self.criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        self.scaler = GradScaler() if (cfg.use_amp and device.type == "cuda") else None
        self.history = {
            "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
            "train_val_gap": [], "img_gate_alpha": [], "cap_gate_alpha": [],
        }

    def _forward(self, batch):
        images = batch["images"].to(self.device)
        desc_ids = batch["desc_input_ids"].to(self.device)
        desc_mask = batch["desc_attention_mask"].to(self.device)
        cap_ids = batch["caption_input_ids"].to(self.device)
        cap_mask = batch["caption_attention_mask"].to(self.device)
        labels = batch["labels"].to(self.device)
        if self.model_type == "text_only":
            scores = self.model(desc_ids, desc_mask, cap_ids, cap_mask)
        elif self.model_type == "clip_similarity":
            scores = self.model(images, cap_ids, cap_mask)
        else:
            scores = self.model(images, desc_ids, desc_mask, cap_ids, cap_mask)
        return scores, labels

    def train_epoch(self, loader, scheduler=None):
        self.model.train()
        total_loss, all_preds, all_labels = 0.0, [], []
        self.optimizer.zero_grad()
        for step, batch in enumerate(tqdm(loader, desc="Train")):
            use_amp = self.scaler is not None
            if use_amp:
                with autocast():
                    scores, labels = self._forward(batch)
                    loss = self.criterion(scores, labels) / self.cfg.gradient_accumulation_steps
                self.scaler.scale(loss).backward()
            else:
                scores, labels = self._forward(batch)
                loss = self.criterion(scores, labels) / self.cfg.gradient_accumulation_steps
                loss.backward()
            if (step + 1) % self.cfg.gradient_accumulation_steps == 0:
                if use_amp: self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                if use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()
                if scheduler: scheduler.step()
            total_loss += loss.item() * self.cfg.gradient_accumulation_steps
            all_preds.extend(scores.argmax(dim=1).detach().cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
        return accuracy_score(all_labels, all_preds), total_loss / len(loader)

    @torch.no_grad()
    def evaluate(self, loader, prefix="Val"):
        self.model.eval()
        total_loss, all_preds, all_labels = 0.0, [], []
        for batch in tqdm(loader, desc=prefix):
            use_amp = self.scaler is not None
            if use_amp:
                with autocast():
                    scores, labels = self._forward(batch)
                    loss = self.criterion(scores, labels)
            else:
                scores, labels = self._forward(batch)
                loss = self.criterion(scores, labels)
            total_loss += loss.item()
            all_preds.extend(scores.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
        return accuracy_score(all_labels, all_preds), total_loss / len(loader)

    def fit(self, train_loader, val_loader, test_loader=None):
        total_steps = len(train_loader) * self.cfg.num_epochs
        warmup_steps = int(total_steps * self.cfg.warmup_fraction)
        scheduler = get_cosine_schedule_with_warmup(self.optimizer, warmup_steps, total_steps)
        best_val_acc, best_state, patience = 0.0, None, 0
        best_epoch, best_train_acc, best_gap = 0, 0.0, 0.0
        print(f"  Total steps: {total_steps}, warmup: {warmup_steps}")

        for epoch in range(self.cfg.num_epochs):
            lr0 = self.optimizer.param_groups[0]['lr']
            lr1 = self.optimizer.param_groups[1]['lr']
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.cfg.num_epochs}  (LR: {lr0:.2e} / {lr1:.2e})")
            print(f"{'='*60}")
            train_acc, train_loss = self.train_epoch(train_loader, scheduler)
            val_acc, val_loss = self.evaluate(val_loader)
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            gap = train_acc - val_acc
            self.history["train_val_gap"].append(gap)

            # Print gate values
            gate_str = ""
            if hasattr(self.model, "img_gate"):
                img_a = torch.sigmoid(self.model.img_gate).item()
                cap_a = torch.sigmoid(self.model.cap_gate).item()
                self.history["img_gate_alpha"].append(img_a)
                self.history["cap_gate_alpha"].append(cap_a)
                gate_str = (f"  Image gate: {img_a:.3f} (enriched={img_a:.0%})"
                           f"  Caption gate: {cap_a:.3f} (enriched={cap_a:.0%})")
            else:
                self.history["img_gate_alpha"].append(None)
                self.history["cap_gate_alpha"].append(None)

            print(f"  Train — loss: {train_loss:.4f}  acc: {train_acc:.4f}")
            print(f"  Val   — loss: {val_loss:.4f}  acc: {val_acc:.4f}")
            print(f"  Gap   — {gap:.4f} {'⚠️  overfitting' if gap > 0.15 else '✓'}")
            if gate_str: print(gate_str)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                best_train_acc = train_acc
                best_gap = gap
                best_state = copy.deepcopy(self.model.state_dict())
                patience = 0
                if self.cfg.save_best_model:
                    torch.save(best_state, self.cfg.model_save_path)
                    print(f"  ✓ Saved (val_acc={val_acc:.4f})")
            else:
                patience += 1
                print(f"  No improvement ({patience}/{self.cfg.early_stopping_patience})")
                if patience >= self.cfg.early_stopping_patience:
                    print(f"\n  ⛔ Early stopping at epoch {epoch+1}")
                    break

        if best_state: self.model.load_state_dict(best_state)
        results = {
            "best_val_acc": best_val_acc,
            "best_val_epoch": best_epoch,
            "train_acc_at_best_val": best_train_acc,
            "train_val_gap_at_best_val": best_gap,
        }
        if hasattr(self.model, "img_gate"):
            results["img_gate_alpha"] = torch.sigmoid(self.model.img_gate).item()
            results["cap_gate_alpha"] = torch.sigmoid(self.model.cap_gate).item()
        if test_loader:
            test_acc, test_loss = self.evaluate(test_loader, "Test")
            print(f"\n{'='*60}")
            print(f"TEST — Acc: {test_acc:.4f}  Loss: {test_loss:.4f}")
            print(f"{'='*60}")
            results["test_acc"] = test_acc
            results["test_loss"] = test_loss
        return results


# ─────────────────────────────────────────────────────────────
# Per-item prediction dump (for error analysis / Table 3)
# Loads a trained v3.3 checkpoint and writes one line per TEST item:
#   {instance_id, contest_number, pred, gold, correct}
# Iterates the dataset in order (no shuffle) and keeps instance_id/contest so the
# output joins cleanly with make_error_table.py and the frontier/CLIP files.
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def dump_predictions(model, dataset_split, clip_processor, clip_tokenizer, cfg,
                     device, out_path, desc_source="from_description"):
    model.eval()
    idx2letter = {v: k for k, v in LETTER2IDX.items()}
    examples = list(dataset_split)
    bs = cfg.batch_size
    rows = []
    for start in tqdm(range(0, len(examples), bs), desc="Dump preds"):
        chunk = examples[start:start + bs]
        desc_ids, desc_mask, cap_ids, cap_mask, imgs = [], [], [], [], []
        for ex in chunk:
            desc = "" if desc_source == "none" else ex[desc_source]
            dt = clip_tokenizer(desc, padding="max_length", truncation=True,
                                max_length=77, return_tensors=None)
            desc_ids.append(dt["input_ids"]); desc_mask.append(dt["attention_mask"])
            cids, cmsk = [], []
            for cap in ex["caption_choices"]:
                ct = clip_tokenizer(cap, padding="max_length", truncation=True,
                                    max_length=77, return_tensors=None)
                cids.append(ct["input_ids"]); cmsk.append(ct["attention_mask"])
            cap_ids.append(cids); cap_mask.append(cmsk)
            img = ex["image"]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            img = img.convert("RGB")
            pv = clip_processor(images=img, return_tensors="pt")["pixel_values"]
            imgs.append(pv.squeeze(0))
        images = torch.stack(imgs).to(device)
        scores = model(
            images,
            torch.tensor(desc_ids, dtype=torch.long, device=device),
            torch.tensor(desc_mask, dtype=torch.long, device=device),
            torch.tensor(cap_ids, dtype=torch.long, device=device),
            torch.tensor(cap_mask, dtype=torch.long, device=device),
        )
        preds = scores.argmax(dim=1).cpu().tolist()
        for ex, p in zip(chunk, preds):
            pred_letter = idx2letter[p]
            rows.append({
                "instance_id": ex["instance_id"],
                "contest_number": ex["contest_number"],
                "pred": pred_letter,
                "gold": ex["label"],
                "correct": pred_letter == ex["label"],
            })
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    acc = sum(r["correct"] for r in rows) / len(rows) if rows else 0.0
    print(f"\n✓ Dumped {len(rows)} predictions to {out_path}  (acc={acc:.4f})")
    return rows


# ─────────────────────────────────────────────────────────────
# Main — train CLIP cosine baseline + v3.3 early-projection model
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="CS231N v3.3 early-projection cross-attention training")
    parser.add_argument(
        "--frozen",
        action="store_true",
        help="Freeze entire CLIP backbone (unfreeze_last_n=0); train head/gates only",
    )
    parser.add_argument(
        "--desc-source",
        default="from_description",
        choices=["from_description", "image_description",
                 "image_uncanny_description", "none"],
        help="Which text field feeds the cross-attention (reasoning ablation). "
             "'from_description' is the v3.3 default; 'image_uncanny_description' "
             "isolates the reasoning signal; 'none' removes reasoning text entirely.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Output directory for checkpoints and JSON logs (default: runs/v33 or runs/v33_frozen)",
    )
    parser.add_argument(
        "--dump-preds",
        action="store_true",
        help="Skip training; load a checkpoint and write per-item TEST predictions "
             "(instance_id, contest_number, pred, gold) to <run-dir>/test_predictions.jsonl",
    )
    parser.add_argument(
        "--ckpt",
        default=None,
        help="Checkpoint for --dump-preds (default: <run-dir>/best_earlyproj_xattn.pt)",
    )
    args = parser.parse_args()

    cfg = Config()
    cfg.desc_source = args.desc_source
    if args.frozen:
        cfg.clip_vision_unfreeze_last_n = 0
        cfg.clip_text_unfreeze_last_n = 0

    default_run = "runs/v33_frozen" if args.frozen else "runs/v33"
    if args.desc_source != "from_description":
        default_run = f"{default_run}_{args.desc_source}"
    run_dir = args.run_dir or default_run
    os.makedirs(run_dir, exist_ok=True)

    device = select_device()
    print(f"Device: {device}")
    print(f"Run directory: {run_dir}")
    print(f"Frozen CLIP backbone: {args.frozen}")
    print(f"Reasoning text source (--desc-source): {cfg.desc_source}")
    print(f"Config: {json.dumps(asdict(cfg), indent=2)}")

    print("\nLoading dataset...")
    dataset = load_dataset("jmhessel/newyorker_caption_contest", "matching")

    clip_processor = CLIPProcessor.from_pretrained(cfg.clip_model_name)
    clip_tokenizer = CLIPTokenizerFast.from_pretrained(cfg.clip_model_name)

    # ── Dump per-item predictions from a trained checkpoint (no training) ──
    if args.dump_preds:
        ckpt = args.ckpt or os.path.join(run_dir, "best_earlyproj_xattn.pt")
        if not os.path.exists(ckpt):
            raise SystemExit(
                f"checkpoint not found: {ckpt}\n"
                f"Pass --ckpt <path> (the headline run saves "
                f"runs/v33/best_earlyproj_xattn.pt)."
            )
        print(f"Loading v3.3 checkpoint for prediction dump: {ckpt}")
        model = EarlyProjCrossAttentionV33(cfg).to(device)
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state)
        out_path = os.path.join(run_dir, "test_predictions.jsonl")
        dump_predictions(model, dataset["test"], clip_processor, clip_tokenizer,
                         cfg, device, out_path, desc_source=cfg.desc_source)
        return

    print("Building CLIP data loaders...")
    clip_pre = build_clip_preprocess_fn(clip_processor, clip_tokenizer, cfg.desc_source)
    clip_train = make_loader(dataset["train"], clip_pre, cfg, shuffle=True)
    clip_val = make_loader(dataset["validation"], clip_pre, cfg, shuffle=False)
    clip_test = make_loader(dataset["test"], clip_pre, cfg, shuffle=False)

    # ── Model 1: CLIP Cosine (baseline) ──
    print("\n" + "="*60)
    print("MODEL 1: CLIP Cosine Similarity (baseline)")
    print("="*60)
    clip_sim_cfg = replace(cfg, model_save_path=os.path.join(run_dir, "best_clip_sim.pt"))
    clip_sim = CLIPSimilarityModel(clip_sim_cfg)
    clip_sim_trainer = Trainer(clip_sim, clip_sim_cfg, device, "clip_similarity")
    clip_sim_results = clip_sim_trainer.fit(clip_train, clip_val, clip_test)

    # ── Model 2: Early-Projection Cross-Attention v3.3 ★ ──
    print("\n" + "="*60)
    print("MODEL 2: Early-Projection Cross-Attention v3.3 ★")
    print("="*60)
    v33_cfg = replace(cfg, model_save_path=os.path.join(run_dir, "best_earlyproj_xattn.pt"))
    v33_xattn = EarlyProjCrossAttentionV33(v33_cfg)
    v33_trainer = Trainer(v33_xattn, v33_cfg, device, "cross_attention")
    v33_results = v33_trainer.fit(clip_train, clip_val, clip_test)

    # ── Summary ──
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"  {'Model':<45} {'Val Acc':>8} {'Test Acc':>8}")
    print(f"  {'-'*65}")
    print(f"  {'Random Baseline':<45} {'20.0%':>8} {'20.0%':>8}")
    print(f"  {'Text-Only DistilBERT (prev run)':<45} {'~47%':>8} {'~48%':>8}")
    print(f"  {'CLIP Cosine Similarity':<45} "
          f"{clip_sim_results['best_val_acc']*100:>7.1f}% "
          f"{clip_sim_results.get('test_acc',0)*100:>7.1f}%")
    print(f"  {'v3.2 Dual enrichment (late proj, prev run)':<45} {'60.3%':>8} {'59.3%':>8}")
    print(f"  {'v3.3 Early-projection enrichment ★':<45} "
          f"{v33_results['best_val_acc']*100:>7.1f}% "
          f"{v33_results.get('test_acc',0)*100:>7.1f}%")
    print(f"  {'-'*65}")
    print(f"  {'Hessel et al. CLIP ViT-L/14 (ref)':<45} {'---':>8} {'~62.0%':>8}")
    print(f"  {'GPT-4 chain-of-thought (ref)':<45} {'---':>8} {'~84.5%':>8}")
    print(f"  {'Human performance (ref)':<45} {'---':>8} {'~94.0%':>8}")

    # Print final gate values
    if hasattr(v33_xattn, "img_gate"):
        img_a = torch.sigmoid(v33_xattn.img_gate).item()
        cap_a = torch.sigmoid(v33_xattn.cap_gate).item()
        print(f"\n  Gate analysis:")
        print(f"    Image gate α:   {img_a:.3f} (enriched={img_a:.0%}, original={1-img_a:.0%})")
        print(f"    Caption gate α: {cap_a:.3f} (enriched={cap_a:.0%}, original={1-cap_a:.0%})")

    all_results = {
        "frozen_backbone": args.frozen,
        "desc_source": cfg.desc_source,
        "run_dir": run_dir,
        "clip_similarity": clip_sim_results,
        "early_proj_cross_attention_v33": v33_results,
        "config": asdict(cfg),
        "trainable_params": {
            "clip_similarity": sum(p.numel() for p in clip_sim.parameters() if p.requires_grad),
            "early_proj_cross_attention_v33": sum(p.numel() for p in v33_xattn.parameters() if p.requires_grad),
        },
    }
    results_path = os.path.join(run_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    histories = {
        "clip_similarity": clip_sim_trainer.history,
        "early_proj_cross_attention_v33": v33_trainer.history,
    }
    histories_path = os.path.join(run_dir, "training_histories.json")
    with open(histories_path, "w") as f:
        json.dump(histories, f, indent=2)

    print(f"\n✓ Results saved to {results_path}")
    print(f"✓ Histories saved to {histories_path}")
    print("✓ All results saved. Safe to stop the pod.")


if __name__ == "__main__":
    main()
