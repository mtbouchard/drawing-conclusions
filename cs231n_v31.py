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
    batch_size: int = 16
    num_workers: int = 2

    # CLIP backbone
    clip_model_name: str = "openai/clip-vit-large-patch14"

    # Text-only baseline
    txt_model_name: str = "distilbert-base-uncased"
    txt_max_length: int = 128

    # Cross-attention (operates at CLIP's native dims now)
    num_cross_attn_layers: int = 2
    num_attn_heads: int = 8
    dropout: float = 0.15

    # ViT freezing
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
# Data pipeline
# ─────────────────────────────────────────────────────────────
LETTER2IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def build_clip_preprocess_fn(clip_processor, clip_tokenizer):
    def preprocess_batch(batch):
        all_desc_ids, all_desc_masks = [], []
        all_caps_ids, all_caps_masks = [], []
        all_images = []
        labels = []

        for desc, caps, label_letter, img in zip(
            batch["from_description"], batch["caption_choices"],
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

            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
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


def build_distilbert_preprocess_fn(tokenizer, clip_processor, max_length=128):
    def preprocess_batch(batch):
        all_desc_ids, all_desc_masks = [], []
        all_caps_ids, all_caps_masks = [], []
        all_images = []
        labels = []

        for desc, caps, label_letter, img in zip(
            batch["from_description"], batch["caption_choices"],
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

            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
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
def masked_mean_pool(hidden_states, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def get_eos_indices(input_ids, eos_token_id=49407):
    return (input_ids == eos_token_id).float().argmax(dim=-1)


def print_param_stats(model, model_name):
    """Print total vs trainable parameter count for every model variant."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100 * trainable / total if total else 0.0
    print(f"  [{model_name}] Total params: {total:,}, Trainable: {trainable:,} ({pct:.1f}%)")
    return trainable


class NativeDimCrossAttentionBlock(nn.Module):
    """
    Cross-attention at CLIP's native vision dimension.
    Description tokens are projected UP to vision_dim, cross-attended,
    then the enriched image features continue through CLIP's pipeline.
    """
    def __init__(self, vision_dim, num_heads, dropout=0.1):
        super().__init__()
        self.img_to_desc = nn.MultiheadAttention(
            vision_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.img_ln = nn.LayerNorm(vision_dim)
        self.img_ffn = nn.Sequential(
            nn.Linear(vision_dim, vision_dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(vision_dim * 4, vision_dim), nn.Dropout(dropout),
        )
        self.img_ln2 = nn.LayerNorm(vision_dim)

    def forward(self, img_emb, desc_emb, desc_key_padding_mask=None):
        """
        img_emb:  [B, num_patches, vision_dim]
        desc_emb: [B, L, vision_dim]  (already projected up)
        """
        # Image patches attend to description tokens
        attn_out, _ = self.img_to_desc(
            img_emb, desc_emb, desc_emb,
            key_padding_mask=desc_key_padding_mask,
        )
        img_emb = self.img_ln(img_emb + attn_out)
        img_emb = self.img_ln2(img_emb + self.img_ffn(img_emb))
        return img_emb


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
# Model 2: CLIP Cosine Similarity (61.7% baseline)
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
            for p in self.vision_model.parameters():
                p.requires_grad = False
            if cfg.clip_vision_unfreeze_last_n > 0:
                for layer in self.vision_model.encoder.layers[-cfg.clip_vision_unfreeze_last_n:]:
                    for p in layer.parameters():
                        p.requires_grad = True
        if cfg.freeze_clip_text:
            for p in self.text_model.parameters():
                p.requires_grad = False
            if cfg.clip_text_unfreeze_last_n > 0:
                for layer in self.text_model.encoder.layers[-cfg.clip_text_unfreeze_last_n:]:
                    for p in layer.parameters():
                        p.requires_grad = True
        if cfg.clip_vision_unfreeze_last_n == 0:
            for p in self.visual_projection.parameters():
                p.requires_grad = False
        if cfg.clip_text_unfreeze_last_n == 0:
            for p in self.text_projection.parameters():
                p.requires_grad = False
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
# Model 3: CLIP Cross-Attention v3.1 ★
#
# The key model. Cross-attention enriches image patches with
# description context at CLIP's native 1024-dim, then scores
# through CLIP's own projection + cosine similarity.
#
# Think of it as: "what if CLIP could read the scene description
# before looking at the image?" The cross-attention gives the
# image representation access to contextual information
# (what's unusual, what entities are present) that helps it
# produce a more humor-aware embedding.
# ─────────────────────────────────────────────────────────────
class CLIPCrossAttentionV31(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        # Load full CLIP with its projection layers
        clip = CLIPModel.from_pretrained(cfg.clip_model_name)
        self.vision_model = clip.vision_model
        self.text_model = clip.text_model
        self.visual_projection = clip.visual_projection   # 1024 → 768
        self.text_projection = clip.text_projection       # 768 → 768

        vision_dim = self.vision_model.config.hidden_size  # 1024
        text_dim = self.text_model.config.hidden_size      # 768
        proj_dim = clip.config.projection_dim              # 768

        print(f"  Vision dim: {vision_dim}, Text dim: {text_dim}, Proj dim: {proj_dim}")

        # Project description tokens UP from 768 → 1024 (to match vision patches)
        self.desc_up_proj = nn.Sequential(
            nn.Linear(text_dim, vision_dim),
            nn.LayerNorm(vision_dim),
            nn.Dropout(cfg.dropout),
        )

        # Cross-attention at CLIP's native vision dimension (1024)
        # Image patches attend to description → enriched image
        self.cross_attn_layers = nn.ModuleList([
            NativeDimCrossAttentionBlock(vision_dim, cfg.num_attn_heads, cfg.dropout)
            for _ in range(cfg.num_cross_attn_layers)
        ])

        # Learnable temperature (initialized from CLIP's default)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

        # Gate: blend enriched vs original image embedding
        # Starts near 0 (sigmoid → 0.5), so initially acts like average
        self.gate = nn.Parameter(torch.tensor(0.0))

        # Freeze CLIP backbones
        if cfg.freeze_clip_vision:
            self._freeze_vision(cfg.clip_vision_unfreeze_last_n)
        if cfg.freeze_clip_text:
            self._freeze_text(cfg.clip_text_unfreeze_last_n)
        if cfg.clip_vision_unfreeze_last_n == 0:
            for p in self.visual_projection.parameters():
                p.requires_grad = False
        if cfg.clip_text_unfreeze_last_n == 0:
            for p in self.text_projection.parameters():
                p.requires_grad = False

        print_param_stats(self, "CLIP Cross-Attention v3.1")

    def _freeze_vision(self, n):
        for p in self.vision_model.parameters():
            p.requires_grad = False
        if n > 0:
            for layer in self.vision_model.encoder.layers[-n:]:
                for p in layer.parameters():
                    p.requires_grad = True
            if hasattr(self.vision_model, "post_layernorm"):
                for p in self.vision_model.post_layernorm.parameters():
                    p.requires_grad = True

    def _freeze_text(self, n):
        for p in self.text_model.parameters():
            p.requires_grad = False
        if n > 0:
            for layer in self.text_model.encoder.layers[-n:]:
                for p in layer.parameters():
                    p.requires_grad = True
            if hasattr(self.text_model, "final_layer_norm"):
                for p in self.text_model.final_layer_norm.parameters():
                    p.requires_grad = True

    def forward(self, images, desc_input_ids, desc_attn_mask,
                caption_input_ids, caption_attention_mask):
        B, K, L_cap = caption_input_ids.size()

        # ── 1. Vision: get patch-level features ──
        vis_out = self.vision_model(pixel_values=images)
        img_patches = vis_out.last_hidden_state           # [B, 257, 1024]
        img_pooled_original = vis_out.pooler_output       # [B, 1024] — CLIP's CLS pooling

        # ── 2. Description: get token-level features, project to vision dim ──
        desc_out = self.text_model(
            input_ids=desc_input_ids, attention_mask=desc_attn_mask
        )
        desc_tokens = self.desc_up_proj(desc_out.last_hidden_state)  # [B, L, 1024]
        desc_padding_mask = (desc_attn_mask == 0)

        # ── 3. Cross-attention: image patches attend to description ──
        enriched_patches = img_patches
        for layer in self.cross_attn_layers:
            enriched_patches = layer(
                enriched_patches, desc_tokens,
                desc_key_padding_mask=desc_padding_mask,
            )

        # ── 4. Pool enriched CLS token ──
        enriched_cls = enriched_patches[:, 0, :]  # [B, 1024]

        # Apply CLIP's post-layernorm (same as pooler_output pipeline)
        enriched_cls = self.vision_model.post_layernorm(enriched_cls)

        # ── 5. Gated blend: enriched + original ──
        # This ensures we don't lose CLIP's proven representation
        # Gate starts at sigmoid(0) = 0.5, learns to balance
        alpha = torch.sigmoid(self.gate)
        blended = alpha * enriched_cls + (1 - alpha) * img_pooled_original  # [B, 1024]

        # ── 6. Project through CLIP's visual projection ──
        img_emb = F.normalize(self.visual_projection(blended), dim=-1)  # [B, 768]

        # ── 7. Caption encoding through CLIP's text pipeline ──
        flat_ids = caption_input_ids.view(B * K, L_cap)
        flat_mask = caption_attention_mask.view(B * K, L_cap)
        cap_out = self.text_model(input_ids=flat_ids, attention_mask=flat_mask)
        eos_idx = get_eos_indices(flat_ids)
        cap_eos = cap_out.last_hidden_state[
            torch.arange(B * K, device=flat_ids.device), eos_idx
        ]
        cap_emb = F.normalize(self.text_projection(cap_eos), dim=-1).view(B, K, -1)

        # ── 8. Score with cosine similarity (CLIP's native scoring) ──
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
            if not param.requires_grad:
                continue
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
            "train_val_gap": [], "gate_alpha": [],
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
                if use_amp:
                    self.scaler.unscale_(self.optimizer)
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

            gate_alpha = None
            gate_str = ""
            if hasattr(self.model, "gate"):
                gate_alpha = torch.sigmoid(self.model.gate).item()
                self.history["gate_alpha"].append(gate_alpha)
                gate_str = (
                    f"  Gate α: {gate_alpha:.3f} "
                    f"(enriched={gate_alpha:.0%}, original={1 - gate_alpha:.0%})"
                )
            else:
                self.history["gate_alpha"].append(None)

            print(f"  Train — loss: {train_loss:.4f}  acc: {train_acc:.4f}")
            print(f"  Val   — loss: {val_loss:.4f}  acc: {val_acc:.4f}")
            print(f"  Gap   — {gap:.4f} {'⚠️  overfitting' if gap > 0.15 else '✓'}")
            if gate_str:
                print(gate_str)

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

        if best_state:
            self.model.load_state_dict(best_state)

        results = {
            "best_val_acc": best_val_acc,
            "best_val_epoch": best_epoch,
            "train_acc_at_best_val": best_train_acc,
            "train_val_gap_at_best_val": best_gap,
        }
        if hasattr(self.model, "gate"):
            results["gate_alpha"] = torch.sigmoid(self.model.gate).item()
        if test_loader:
            test_acc, test_loss = self.evaluate(test_loader, "Test")
            print(f"\n{'='*60}")
            print(f"TEST — Acc: {test_acc:.4f}  Loss: {test_loss:.4f}")
            print(f"{'='*60}")
            results["test_acc"] = test_acc
            results["test_loss"] = test_loss
        return results


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="CS231N v3.1 caption matching training")
    parser.add_argument(
        "--frozen",
        action="store_true",
        help="Freeze entire CLIP backbone (unfreeze_last_n=0); train head/gate only",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Output directory for checkpoints and JSON logs (default: runs/v31 or runs/v31_frozen)",
    )
    args = parser.parse_args()

    cfg = Config()
    if args.frozen:
        cfg.clip_vision_unfreeze_last_n = 0
        cfg.clip_text_unfreeze_last_n = 0

    run_dir = args.run_dir or ("runs/v31_frozen" if args.frozen else "runs/v31")
    os.makedirs(run_dir, exist_ok=True)

    device = select_device()
    print(f"Device: {device}")
    print(f"Run directory: {run_dir}")
    print(f"Frozen CLIP backbone: {args.frozen}")
    print(f"Config: {json.dumps(asdict(cfg), indent=2)}")

    print("\nLoading dataset...")
    dataset = load_dataset("jmhessel/newyorker_caption_contest", "matching")

    distilbert_tokenizer = AutoTokenizer.from_pretrained(cfg.txt_model_name)
    clip_processor = CLIPProcessor.from_pretrained(cfg.clip_model_name)
    clip_tokenizer = CLIPTokenizerFast.from_pretrained(cfg.clip_model_name)

    print("Building data loaders...")
    db_pre = build_distilbert_preprocess_fn(distilbert_tokenizer, clip_processor, cfg.txt_max_length)
    db_train = make_loader(dataset["train"], db_pre, cfg, shuffle=True)
    db_val = make_loader(dataset["validation"], db_pre, cfg, shuffle=False)
    db_test = make_loader(dataset["test"], db_pre, cfg, shuffle=False)

    clip_pre = build_clip_preprocess_fn(clip_processor, clip_tokenizer)
    clip_train = make_loader(dataset["train"], clip_pre, cfg, shuffle=True)
    clip_val = make_loader(dataset["validation"], clip_pre, cfg, shuffle=False)
    clip_test = make_loader(dataset["test"], clip_pre, cfg, shuffle=False)

    # ── Model 1: Text-Only ──
    print("\n" + "="*60)
    print("MODEL 1: Text-Only (DistilBERT)")
    print("="*60)
    text_cfg = Config(
        lr=2e-5, pretrained_lr_multiplier=1.0, weight_decay=0.01,
        num_epochs=5, label_smoothing=0.0,
        model_save_path=os.path.join(run_dir, "best_text.pt"),
    )
    text_model = TextOnlyModel(cfg.txt_model_name)
    text_trainer = Trainer(text_model, text_cfg, device, "text_only")
    text_results = text_trainer.fit(db_train, db_val, db_test)

    # ── Model 2: CLIP Cosine (baseline) ──
    print("\n" + "="*60)
    print("MODEL 2: CLIP Cosine Similarity")
    print("="*60)
    clip_sim_cfg = replace(cfg, model_save_path=os.path.join(run_dir, "best_clip_sim.pt"))
    clip_sim = CLIPSimilarityModel(clip_sim_cfg)
    clip_sim_trainer = Trainer(clip_sim, clip_sim_cfg, device, "clip_similarity")
    clip_sim_results = clip_sim_trainer.fit(clip_train, clip_val, clip_test)

    # ── Model 3: CLIP Cross-Attention v3.1 ★ ──
    print("\n" + "="*60)
    print("MODEL 3: CLIP Cross-Attention v3.1 ★")
    print("="*60)
    xattn_cfg = replace(cfg, model_save_path=os.path.join(run_dir, "best_xattn.pt"))
    xattn = CLIPCrossAttentionV31(xattn_cfg)
    xattn_trainer = Trainer(xattn, xattn_cfg, device, "cross_attention")
    xattn_results = xattn_trainer.fit(clip_train, clip_val, clip_test)

    # ── Summary ──
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"  {'Model':<40} {'Val Acc':>8} {'Test Acc':>8}")
    print(f"  {'-'*60}")
    print(f"  {'Random Baseline':<40} {'20.0%':>8} {'20.0%':>8}")
    print(f"  {'Text-Only (DistilBERT)':<40} "
          f"{text_results['best_val_acc']*100:>7.1f}% "
          f"{text_results.get('test_acc',0)*100:>7.1f}%")
    print(f"  {'CLIP Cosine Similarity':<40} "
          f"{clip_sim_results['best_val_acc']*100:>7.1f}% "
          f"{clip_sim_results.get('test_acc',0)*100:>7.1f}%")
    print(f"  {'CLIP Cross-Attention v3.1 ★':<40} "
          f"{xattn_results['best_val_acc']*100:>7.1f}% "
          f"{xattn_results.get('test_acc',0)*100:>7.1f}%")
    print(f"  {'-'*60}")
    print(f"  {'Hessel et al. CLIP ViT-L/14 (ref)':<40} {'---':>8} {'~62.0%':>8}")
    print(f"  {'Human performance (ref)':<40} {'---':>8} {'~94.0%':>8}")

    all_results = {
        "frozen_backbone": args.frozen,
        "run_dir": run_dir,
        "text_only": text_results,
        "clip_similarity": clip_sim_results,
        "clip_cross_attention_v31": xattn_results,
        "config": asdict(cfg),
        "trainable_params": {
            "text_only": sum(p.numel() for p in text_model.parameters() if p.requires_grad),
            "clip_similarity": sum(p.numel() for p in clip_sim.parameters() if p.requires_grad),
            "clip_cross_attention_v31": sum(p.numel() for p in xattn.parameters() if p.requires_grad),
        },
    }
    results_path = os.path.join(run_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    histories = {
        "text_only": text_trainer.history,
        "clip_similarity": clip_sim_trainer.history,
        "clip_cross_attention_v31": xattn_trainer.history,
    }
    histories_path = os.path.join(run_dir, "training_histories.json")
    with open(histories_path, "w") as f:
        json.dump(histories, f, indent=2)

    print(f"\n✓ Results saved to {results_path}")
    print(f"✓ Histories saved to {histories_path}")
    print("✓ All results saved. Safe to stop the pod.")


if __name__ == "__main__":
    main()
