"""
dataset.py
==========
DeBERTa V3 Large için EssayDataset sınıfı.

Gelen DataFrame'de beklenen kolonlar:
  - essay_id
  - full_text
  - score            (int 1..6)
  - prompt_name      (isteğe bağlı → 'prompt: {name}\n\n{essay}' prefix için)

label tip:
  - 'regression'  → continuous float label
  - 'ordinal'     → cumulative link encoding (K-1 ikili hedef)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C


def ordinal_encode(score: int, n_classes: int = C.NUM_CLASSES) -> np.ndarray:
    """score (1..6) → [1,1,...,1,0,0] length = n_classes-1."""
    v = np.zeros(n_classes - 1, dtype=np.float32)
    # score 1 → [0,0,0,0,0]; score 2 → [1,0,0,0,0]; …; score 6 → [1,1,1,1,1]
    v[: max(0, score - C.SCORE_MIN)] = 1.0
    return v


class EssayDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_len: int = C.MAX_LEN_DEFAULT,
        label_type: str = "regression",        # 'regression' | 'ordinal' | 'none'
        prompt_prefix: bool = True,
        inference: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len
        self.label_type = label_type
        self.prompt_prefix = prompt_prefix
        self.inference = inference

        if label_type not in ("regression", "ordinal", "none"):
            raise ValueError(label_type)

    def __len__(self) -> int:
        return len(self.df)

    def _build_text(self, row) -> str:
        text = str(row["full_text"])
        if self.prompt_prefix and "prompt_name" in row and pd.notna(row["prompt_name"]):
            text = f"prompt: {row['prompt_name']}\n\n{text}"
        return text

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        text = self._build_text(row)

        enc = self.tok(
            text,
            max_length=self.max_len,
            padding=False,
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }

        if self.inference or self.label_type == "none":
            return item

        score = int(row["score"])
        if self.label_type == "regression":
            # Normalised [0,1] ya da doğrudan skor? → doğrudan skor,
            # model çıktısı da aynı ölçeğe sığacak (MSE / SmoothL1).
            item["label"] = torch.tensor(float(score), dtype=torch.float32)
        else:  # 'ordinal'
            item["label"] = torch.tensor(ordinal_encode(score), dtype=torch.float32)

        item["score_int"] = torch.tensor(score, dtype=torch.long)
        return item


@dataclass
class Collator:
    tokenizer: any
    pad_to_multiple_of: Optional[int] = 8       # Blackwell için 8'in katı hızlıdır

    def __call__(self, batch: list[dict]) -> dict:
        features = [
            {"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]}
            for b in batch
        ]
        padded = self.tokenizer.pad(
            features,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        out = {
            "input_ids":      padded["input_ids"],
            "attention_mask": padded["attention_mask"],
        }
        if "label" in batch[0]:
            out["labels"] = torch.stack([b["label"] for b in batch])
        if "score_int" in batch[0]:
            out["score_int"] = torch.stack([b["score_int"] for b in batch])
        return out
