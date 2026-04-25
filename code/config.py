"""
config.py
=========
Tüm replikasyon scriptleri bu tek merkez konfigürasyonu kullanır.

FLG 1st place çözümünün raporlanan hiper-parametrelerine sadık kalınmıştır.
Boşluklar bağımsız literatür (Kaggle AES2 yüksek-skor notebook'ları &
Hippocampus Garden raporu) ile doldurulmuştur.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Literal
import os

# ──────────────────────────────────────────────────────────────────────
# Yollar
# ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]          # FLG_1st_Place_Replication/
DATASET_ROOT = ROOT.parent                          # Models/
ASAP_DIR = DATASET_ROOT / "ASAP_2.0"
PERS_DIR = DATASET_ROOT / "persuade_corpus_2.0"

# Deney (E0 / E1 / E2 / E3 / E1p ...) — bilimsel ablation için checkpoint'ler
# ve OOF'lar bu prefix altında saklanır. Bu sayede aynı variant farklı
# deneylerde birbirini üzerine yazmaz.
EXPERIMENT = os.environ.get("EXPERIMENT", "E2")     # varsayılan: tam two-staged + pseudo

DATA_DIR   = ROOT / "data"
LOG_DIR    = ROOT / "logs"   / EXPERIMENT
MODEL_DIR  = ROOT / "models" / EXPERIMENT
REPORT_DIR = ROOT / "report"

for p in (DATA_DIR, LOG_DIR, MODEL_DIR, REPORT_DIR):
    p.mkdir(parents=True, exist_ok=True)

# Orijinal CSV'ler
TRAIN_CSV = ASAP_DIR / "ASAP_2_Final_github_train.csv"
TEST_CSV  = ASAP_DIR / "ASAP_2_Final_github_test.csv"
PERSUADE_TRAIN_CSV = PERS_DIR / "persuade_corpus_2.0_train.csv"
PERSUADE_TEST_CSV  = PERS_DIR / "persuade_corpus_2.0_test.csv"

# data_prep.py tarafından üretilen türev dosyalar
LABELED_TRAIN_CSV  = DATA_DIR / "train_with_source.csv"       # kaggle_only flag + fold
LABELED_TEST_CSV   = DATA_DIR / "test_with_source.csv"
FOLDS_CSV          = DATA_DIR / "folds.csv"                   # essay_id, fold

# ──────────────────────────────────────────────────────────────────────
# Veri / CV
# ──────────────────────────────────────────────────────────────────────
NUM_FOLDS = 5
SEED      = 42
SCORE_MIN = 1
SCORE_MAX = 6
NUM_CLASSES = SCORE_MAX - SCORE_MIN + 1            # 6

# ──────────────────────────────────────────────────────────────────────
# Model ortak
# ──────────────────────────────────────────────────────────────────────
BACKBONE = "microsoft/deberta-v3-large"
MAX_LEN_DEFAULT = 1024

# GB10 tek-GPU için güvenli varsayılanlar
BATCH_TRAIN = 8
BATCH_EVAL  = 16
GRAD_ACCUM  = 2         # effective batch = 16
EPOCHS_STAGE1 = 3       # Persuade üstünde pre-train
EPOCHS_STAGE2 = 2       # Kaggle-Only üstünde fine-tune
LR_STAGE1 = 1e-5
LR_STAGE2 = 8e-6
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
LAYERWISE_LR_DECAY = 0.9
DROPOUT = 0.0            # FLG raporuna göre dropout kapalı (regression)

# bfloat16 mixed precision; Blackwell FP8/FP4 yerine eğitim için bf16 önerilir
PRECISION: Literal["bf16", "fp16", "fp32"] = "bf16"
USE_TORCH_COMPILE = False   # İlk deneyde kapalı, sonradan açılabilir

# ──────────────────────────────────────────────────────────────────────
# 4 Model Varyantı (FLG'de 4 varyantlı ensemble raporlanmıştır)
# ──────────────────────────────────────────────────────────────────────
@dataclass
class VariantConfig:
    name: str
    loss: Literal["mse", "ordinal", "smoothl1"]
    max_len: int
    seed: int
    pooling: Literal["cls", "mean", "attention"]
    lr_stage1: float = LR_STAGE1
    lr_stage2: float = LR_STAGE2
    epochs_stage1: int = EPOCHS_STAGE1
    epochs_stage2: int = EPOCHS_STAGE2
    use_pseudo: bool = True

VARIANTS: List[VariantConfig] = [
    VariantConfig(name="v1_mse_cls_1024",       loss="mse",     max_len=1024, seed=42, pooling="cls"),
    VariantConfig(name="v2_ordinal_mean_1024",  loss="ordinal", max_len=1024, seed=43, pooling="mean"),
    VariantConfig(name="v3_mse_attn_1536",      loss="mse",     max_len=1536, seed=44, pooling="attention"),
    VariantConfig(name="v4_smoothl1_mean_1024", loss="smoothl1",max_len=1024, seed=45, pooling="mean"),
]

# ──────────────────────────────────────────────────────────────────────
# Threshold Optimization
# ──────────────────────────────────────────────────────────────────────
THRESHOLD_BOOTSTRAP_N = 30         # FLG raporu: bootstrap ile model-wise opt
THRESHOLD_SAMPLE_FRAC = 0.8

# ──────────────────────────────────────────────────────────────────────
# Ensemble
# ──────────────────────────────────────────────────────────────────────
ENSEMBLE_WEIGHTS: dict[str, float] = {
    "v1_mse_cls_1024":      1.0,
    "v2_ordinal_mean_1024": 1.0,
    "v3_mse_attn_1536":     1.0,
    "v4_smoothl1_mean_1024":1.0,
}

# ──────────────────────────────────────────────────────────────────────
# Util
# ──────────────────────────────────────────────────────────────────────
def ckpt_path(variant: str, fold: int, stage: int) -> Path:
    return MODEL_DIR / variant / f"fold{fold}" / f"stage{stage}"

def oof_path(variant: str) -> Path:
    return MODEL_DIR / variant / "oof.npy"

def test_pred_path(variant: str) -> Path:
    return MODEL_DIR / variant / "test_pred.npy"


if __name__ == "__main__":
    # Hızlı sağlama (container içinde çalıştırıldığında aynı yollar geçerli olur,
    # çünkü docker-compose `Models/` dizinini /workspace/Models altına bind eder)
    print("ROOT      :", ROOT)
    print("DATASET_R :", DATASET_ROOT)
    print("TRAIN_CSV :", TRAIN_CSV, "exists?", TRAIN_CSV.exists())
    print("TEST_CSV  :", TEST_CSV, "exists?",  TEST_CSV.exists())
    print("PERS_TRAIN:", PERSUADE_TRAIN_CSV, "exists?", PERSUADE_TRAIN_CSV.exists())
    print("PERS_TEST :", PERSUADE_TEST_CSV,  "exists?", PERSUADE_TEST_CSV.exists())
    print("variants  :", [v.name for v in VARIANTS])
    try:
        import torch
        print("torch     :", torch.__version__)
        print("cuda ok   :", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("device    :", torch.cuda.get_device_name(0))
            print("bf16 ok   :", torch.cuda.is_bf16_supported())
    except ImportError:
        print("torch     : (not installed in this environment)")
