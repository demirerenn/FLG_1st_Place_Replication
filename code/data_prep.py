"""
data_prep.py
============
ASAP 2.0 train+test'i Persuade 2.0 hash eşleştirmesi ile etiketler ve
CV foldları üretir.

Çıktı:
  data/train_with_source.csv   — essay_id, score, kaynak (persuade/kaggle), fold
  data/test_with_source.csv    — essay_id, score, kaynak
  data/folds.csv               — essay_id, fold

CV stratejisi: 5-fold, (prompt_name, score) üzerinde StratifiedGroupKFold.
"""

from __future__ import annotations
import hashlib, logging, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

try:
    from sklearn.model_selection import StratifiedGroupKFold
    HAS_SGKF = True
except ImportError:  # sklearn <0.24
    HAS_SGKF = False

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(C.LOG_DIR / "data_prep.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


def _hash(txt: str) -> str:
    return hashlib.md5(str(txt).strip().encode("utf-8", errors="ignore")).hexdigest()


def _build_persuade_hash_set() -> set[str]:
    """Persuade 2.0 train + test'teki tüm essay hash'lerini döndürür."""
    hashes: set[str] = set()
    for p in (C.PERSUADE_TRAIN_CSV, C.PERSUADE_TEST_CSV):
        log.info("Persuade CSV okunuyor: %s", p)
        df = pd.read_csv(p, low_memory=False, usecols=["essay_id_comp", "full_text"])
        df = df.drop_duplicates("essay_id_comp")
        hashes.update(df["full_text"].map(_hash).tolist())
        log.info("Persuade CSV %s → %d unique essay", p.name, len(df))
    log.info("Toplam Persuade hash: %d", len(hashes))
    return hashes


def _label_sources(df: pd.DataFrame, pers_hashes: set[str]) -> pd.DataFrame:
    df = df.copy()
    df["text_hash"] = df["full_text"].map(_hash)
    df["kaynak"] = np.where(df["text_hash"].isin(pers_hashes), "persuade", "kaggle_only")
    return df


def _assign_folds(df: pd.DataFrame) -> pd.DataFrame:
    """5-fold. Prompt + skor üzerinde stratify, essay_id groups (no leak)."""
    df = df.copy()
    df["fold"] = -1
    # Stratification key: prompt_name x score (sinyal zengin)
    df["_stratify"] = df["prompt_name"].astype(str) + "__" + df["score"].astype(str)
    if HAS_SGKF:
        splitter = StratifiedGroupKFold(
            n_splits=C.NUM_FOLDS, shuffle=True, random_state=C.SEED
        )
        groups = df["essay_id"]
        for i, (_, val_idx) in enumerate(
            splitter.split(df, df["_stratify"], groups)
        ):
            df.loc[df.index[val_idx], "fold"] = i
    else:
        splitter = StratifiedKFold(
            n_splits=C.NUM_FOLDS, shuffle=True, random_state=C.SEED
        )
        for i, (_, val_idx) in enumerate(splitter.split(df, df["_stratify"])):
            df.loc[df.index[val_idx], "fold"] = i
    df.drop(columns="_stratify", inplace=True)
    return df


def main() -> None:
    log.info("=" * 72)
    log.info("ASAP 2.0 veri hazırlığı başladı")
    log.info("=" * 72)

    train = pd.read_csv(C.TRAIN_CSV, low_memory=False)
    test  = pd.read_csv(C.TEST_CSV,  low_memory=False)
    log.info("ASAP 2.0 train: %s", train.shape)
    log.info("ASAP 2.0 test : %s", test.shape)

    pers_hashes = _build_persuade_hash_set()

    train = _label_sources(train, pers_hashes)
    test  = _label_sources(test,  pers_hashes)

    log.info(
        "Train kaynak dağılımı:\n%s",
        train["kaynak"].value_counts().to_string(),
    )
    log.info(
        "Test kaynak dağılımı:\n%s",
        test["kaynak"].value_counts().to_string(),
    )

    train = _assign_folds(train)
    log.info("Fold dağılımı:\n%s", train["fold"].value_counts().sort_index())

    # Kaydet
    train.to_csv(C.LABELED_TRAIN_CSV, index=False)
    test.to_csv(C.LABELED_TEST_CSV, index=False)
    train[["essay_id", "fold"]].to_csv(C.FOLDS_CSV, index=False)

    log.info("Kaydedildi: %s", C.LABELED_TRAIN_CSV)
    log.info("Kaydedildi: %s", C.LABELED_TEST_CSV)
    log.info("Kaydedildi: %s", C.FOLDS_CSV)
    log.info("Veri hazırlığı tamamlandı.")


if __name__ == "__main__":
    main()
