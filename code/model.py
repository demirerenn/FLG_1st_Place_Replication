"""
model.py
========
DeBERTa V3 Large tabanlı regresör / ordinal sınıflandırıcı.

FLG 1. yer çözümü 4 varyantlı bir ensemble kullanır. Bu dosya tek bir
esnek `EssayScorer` sınıfı sunar; `pooling` ve `loss` seçimi `VariantConfig`
üzerinden yapılır.

Varyantlar:
  - regression  → 1 boyutlu çıktı, MSE veya SmoothL1 loss
  - ordinal     → (K-1) boyutlu çıktı, BCEWithLogits (Cumulative Link)
                  score pred = 1 + sum(sigmoid(logits) > 0.5)
"""

from __future__ import annotations
import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Pooling
# ──────────────────────────────────────────────────────────────────────
class MeanPool(nn.Module):
    def forward(self, last_hidden, attn_mask):
        m = attn_mask.unsqueeze(-1).float()
        s = (last_hidden * m).sum(1)
        d = m.sum(1).clamp(min=1e-6)
        return s / d


class AttentionPool(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.attn = nn.Linear(hidden, 1)

    def forward(self, last_hidden, attn_mask):
        logits = self.attn(last_hidden).squeeze(-1)       # (B, T)
        logits = logits.masked_fill(attn_mask == 0, -1e9)
        w = logits.softmax(dim=-1).unsqueeze(-1)          # (B, T, 1)
        return (last_hidden * w).sum(1)                   # (B, H)


def build_pooler(kind: str, hidden: int) -> nn.Module:
    if kind == "cls":        return None
    if kind == "mean":       return MeanPool()
    if kind == "attention":  return AttentionPool(hidden)
    raise ValueError(f"Unknown pooling: {kind}")


# ──────────────────────────────────────────────────────────────────────
# Ana model
# ──────────────────────────────────────────────────────────────────────
class EssayScorer(nn.Module):
    def __init__(
        self,
        backbone: str = C.BACKBONE,
        pooling: str = "mean",
        head_type: str = "regression",      # 'regression' | 'ordinal'
        num_classes: int = C.NUM_CLASSES,
        dropout: float = C.DROPOUT,
    ):
        super().__init__()
        cfg = AutoConfig.from_pretrained(backbone)
        cfg.hidden_dropout_prob = dropout
        cfg.attention_probs_dropout_prob = dropout
        self.backbone = AutoModel.from_pretrained(backbone, config=cfg)
        self.pooling_kind = pooling
        self.pooler = build_pooler(pooling, cfg.hidden_size)
        self.head_type = head_type

        out_dim = 1 if head_type == "regression" else (num_classes - 1)
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cfg.hidden_size, out_dim),
        )
        self._init_head()

    def _init_head(self):
        for m in self.head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        last = out.last_hidden_state
        if self.pooling_kind == "cls":
            pooled = last[:, 0]
        else:
            pooled = self.pooler(last, attention_mask)
        logits = self.head(pooled)
        if self.head_type == "regression":
            return logits.squeeze(-1)           # (B,)
        return logits                           # (B, K-1)


# ──────────────────────────────────────────────────────────────────────
# Loss'lar
# ──────────────────────────────────────────────────────────────────────
def regression_loss(pred: torch.Tensor, target: torch.Tensor, kind: str = "mse"):
    if kind == "mse":
        return F.mse_loss(pred, target)
    if kind == "smoothl1":
        return F.smooth_l1_loss(pred, target, beta=0.5)
    raise ValueError(kind)


def ordinal_loss(logits: torch.Tensor, target_ord: torch.Tensor):
    """
    target_ord: (B, K-1) binary (cumulative) target.
    BCEWithLogitsLoss uygulaması = ordinal log loss (McCullagh 1980)'ün
    yumuşatılmış halidir; FLG raporunda da bu tercih edildi.
    """
    return F.binary_cross_entropy_with_logits(logits, target_ord)


def ordinal_logits_to_score(
    logits: torch.Tensor, score_min: int = C.SCORE_MIN
) -> torch.Tensor:
    """
    logits: (B, K-1) → continuous score ≈ score_min + sum(sigmoid(logits)).
    Bu, regresyon-benzeri sürekli tahmin verir; eşiklerle QWK optimize edilir.
    """
    p = torch.sigmoid(logits)
    return score_min + p.sum(dim=-1)


# ──────────────────────────────────────────────────────────────────────
# Layer-wise LR decay (DeBERTa için iyi sonuç verir)
# ──────────────────────────────────────────────────────────────────────
def get_llrd_parameter_groups(
    model: EssayScorer,
    base_lr: float = C.LR_STAGE1,
    decay: float = C.LAYERWISE_LR_DECAY,
    weight_decay: float = C.WEIGHT_DECAY,
):
    """
    DeBERTa v3 large → 24 encoder katmanı. Daha derine indikçe LR * decay.
    Head ve pooler full base_lr, embeddings base_lr * decay**25.
    """
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = []

    # head + pooler
    head_params = []
    head_params += list(model.head.named_parameters())
    if model.pooler is not None:
        head_params += list(model.pooler.named_parameters())
    groups.append({
        "params": [p for n, p in head_params if not any(nd in n for nd in no_decay)],
        "lr": base_lr,
        "weight_decay": weight_decay,
    })
    groups.append({
        "params": [p for n, p in head_params if any(nd in n for nd in no_decay)],
        "lr": base_lr,
        "weight_decay": 0.0,
    })

    # backbone encoder katmanları
    bb = model.backbone
    if hasattr(bb, "encoder") and hasattr(bb.encoder, "layer"):
        layers = bb.encoder.layer
    elif hasattr(bb, "encoder") and hasattr(bb.encoder, "layers"):
        layers = bb.encoder.layers
    else:
        layers = []

    n_layers = len(layers)
    for idx, layer in enumerate(layers):
        lr_i = base_lr * (decay ** (n_layers - idx - 1))
        named = list(layer.named_parameters())
        groups.append({
            "params": [p for n, p in named if not any(nd in n for nd in no_decay)],
            "lr": lr_i,
            "weight_decay": weight_decay,
        })
        groups.append({
            "params": [p for n, p in named if any(nd in n for nd in no_decay)],
            "lr": lr_i,
            "weight_decay": 0.0,
        })

    # embeddings
    if hasattr(bb, "embeddings"):
        emb_lr = base_lr * (decay ** (n_layers + 1))
        emb_named = list(bb.embeddings.named_parameters())
        groups.append({
            "params": [p for n, p in emb_named if not any(nd in n for nd in no_decay)],
            "lr": emb_lr,
            "weight_decay": weight_decay,
        })
        groups.append({
            "params": [p for n, p in emb_named if any(nd in n for nd in no_decay)],
            "lr": emb_lr,
            "weight_decay": 0.0,
        })

    # Geri kalan (örn. backbone.rel_embeddings vs.)
    consumed = set()
    for g in groups:
        for p in g["params"]:
            consumed.add(id(p))
    rest_named = [(n, p) for n, p in model.named_parameters() if id(p) not in consumed]
    if rest_named:
        groups.append({
            "params": [p for n, p in rest_named if not any(nd in n for nd in no_decay)],
            "lr": base_lr,
            "weight_decay": weight_decay,
        })
        groups.append({
            "params": [p for n, p in rest_named if any(nd in n for nd in no_decay)],
            "lr": base_lr,
            "weight_decay": 0.0,
        })

    # Boş grupları temizle
    groups = [g for g in groups if len(g["params"]) > 0]
    return groups
