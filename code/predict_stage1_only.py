"""
predict_stage1_only.py
======================
E1ʹ (E1-prime) — "Stage-1 ön-eğitim var, Stage-2 fine-tune yok" ablation deneyi
için sadece-inference scripti.

Amaç
----
FLG'nin two-staged protokolünde Stage-2 (Kaggle-Only fine-tune) gerçekten
gerekli mi? H₁ʹ hipotezi:  Δ₁ʹ = E1 − E1ʹ > 0  (Stage-2 katkı yapmalı).

E1ʹ için **hiçbir yeniden eğitim yapılmaz**. E1'in 5 fold Stage-1 checkpoint'i
(Persuade üzerinde eğitilmiş) doğrudan Kaggle-Only tahmini üretmek için
kullanılır. Stage-1 Kaggle-Only etiketlerini hiç görmemiştir; yani burada
"Stage-1-only" modelin genelleme gücü ölçülmüş olur.

Kaynak: `models/{source_exp}/{variant}/fold{f}/stage1/pytorch_model.bin`
Hedef  : `models/{EXPERIMENT}/{variant}/{oof.npy, test_pred.npy}`
         (EXPERIMENT env değişkeni ile belirlenir; önerilen: E1p)

Kullanım
--------
EXPERIMENT=E1p python predict_stage1_only.py \
    --variant v1_mse_cls_1024 --source-experiment E1

Notlar
------
- predict.py'ye dokunulmaz; mevcut E1/E2 OOF/test çıktıları korunur.
- Sonra: `python stats.py compare --base E1p --new E1 --variant ...`
  ile Δ₁ʹ raporlanır (H₁: E1 > E1p).
"""

from __future__ import annotations
import argparse, gc, json, logging, os, sys
from datetime import datetime, timezone
from pathlib import Path

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--experiment", default=None)
_pre_args, _ = _pre.parse_known_args()
if _pre_args.experiment is not None:
    os.environ["EXPERIMENT"] = _pre_args.experiment

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from dataset import EssayDataset, Collator
from model import EssayScorer, ordinal_logits_to_score

log = logging.getLogger(__name__)


def _load_stage1_model(variant, fold: int, source_experiment: str, device) -> EssayScorer:
    """
    E1 (veya başka bir source) deneyindeki Stage-1 checkpoint'ini yükler.
    EXPERIMENT env kendi klasörünü belirlerken (çıktı için), source_experiment
    parametresi checkpoint'in okunacağı klasörü belirler.
    """
    head_type = "ordinal" if variant.loss == "ordinal" else "regression"
    model = EssayScorer(
        backbone=C.BACKBONE, pooling=variant.pooling,
        head_type=head_type, dropout=0.0,
    )
    # E1'in Stage-1 checkpoint'i: models/E1/{variant}/fold{f}/stage1/pytorch_model.bin
    sd_path = C.ROOT / "models" / source_experiment / variant.name / f"fold{fold}" / "stage1" / "pytorch_model.bin"
    if not sd_path.exists():
        raise FileNotFoundError(
            f"Stage-1 checkpoint bulunamadı: {sd_path}\n"
            f"E1ʹ için E1 Stage-1 eğitimlerinin tamamlanmış olması gerekir."
        )
    sd = torch.load(sd_path, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    log.info("[%s] fold=%d Stage-1 checkpoint yüklendi: %s", variant.name, fold, sd_path)
    return model


@torch.no_grad()
def _infer(model, loader, variant, device, dtype):
    preds = []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(C.PRECISION != "fp32")):
            out = model(batch["input_ids"], batch["attention_mask"])
        if variant.loss == "ordinal":
            cont = ordinal_logits_to_score(out).float().cpu().numpy()
        else:
            cont = out.float().cpu().numpy()
        preds.append(cont)
    return np.concatenate(preds)


def predict_variant(variant_name: str, source_experiment: str):
    from train import get_variant
    v = get_variant(variant_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[C.PRECISION]

    tokenizer = AutoTokenizer.from_pretrained(C.BACKBONE)
    coll = Collator(tokenizer)

    train_df = pd.read_csv(C.LABELED_TRAIN_CSV)
    test_df  = pd.read_csv(C.LABELED_TEST_CSV)

    # --- OOF: her fold için valid set'teki Kaggle verisini kendi Stage-1 ckpt'i ile tahmin
    oof = np.zeros(len(train_df), dtype=np.float32)
    train_df = train_df.reset_index(drop=True)
    for f in range(C.NUM_FOLDS):
        val_df = train_df[train_df["fold"] == f].copy()
        val_ds = EssayDataset(val_df, tokenizer, v.max_len,
                              label_type=("ordinal" if v.loss == "ordinal" else "regression"),
                              inference=True)
        val_dl = DataLoader(val_ds, batch_size=C.BATCH_EVAL, shuffle=False,
                            num_workers=4, pin_memory=True, collate_fn=coll)
        model = _load_stage1_model(v, f, source_experiment, device)
        p = _infer(model, val_dl, v, device, dtype)
        oof[val_df.index.values] = p
        del model; gc.collect(); torch.cuda.empty_cache()
        log.info("[%s] fold=%d OOF hazır (%d örnek).", v.name, f, len(val_df))

    C.oof_path(v.name).parent.mkdir(parents=True, exist_ok=True)
    np.save(C.oof_path(v.name), oof)
    log.info("OOF kaydedildi: %s", C.oof_path(v.name))

    # --- TEST: 5 fold ortalaması (FLG avg pattern ile aynı)
    test_ds = EssayDataset(test_df, tokenizer, v.max_len,
                           label_type=("ordinal" if v.loss == "ordinal" else "regression"),
                           inference=True)
    test_dl = DataLoader(test_ds, batch_size=C.BATCH_EVAL, shuffle=False,
                         num_workers=4, pin_memory=True, collate_fn=coll)

    agg = np.zeros(len(test_df), dtype=np.float32)
    for f in range(C.NUM_FOLDS):
        model = _load_stage1_model(v, f, source_experiment, device)
        p = _infer(model, test_dl, v, device, dtype)
        agg += p / C.NUM_FOLDS
        del model; gc.collect(); torch.cuda.empty_cache()
        log.info("[%s] test fold=%d hazır.", v.name, f)

    np.save(C.test_pred_path(v.name), agg)
    log.info("Test tahmini kaydedildi: %s", C.test_pred_path(v.name))

    # Akademik iz: run meta
    meta = {
        "experiment": C.EXPERIMENT,
        "source_experiment": source_experiment,
        "variant": v.name,
        "kind": "stage1_only_inference",
        "description": (
            "E1ʹ ablation: Stage-1 (Persuade pre-train) checkpoint'leri "
            "Kaggle-Only verisinde yeniden eğitim yapılmadan tahmin üretmek "
            "için kullanıldı. Bu deney H₁ʹ = Δ_{E1-E1ʹ} > 0 hipotezini test eder."
        ),
        "num_folds": C.NUM_FOLDS,
        "n_train": int(len(train_df)),
        "n_test":  int(len(test_df)),
        "backbone": C.BACKBONE,
        "max_len":  v.max_len,
        "precision": C.PRECISION,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = C.MODEL_DIR / v.name / "run_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2))
    log.info("run_meta kaydedildi: %s", meta_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    help="Varyant adı (örn. v1_mse_cls_1024)")
    ap.add_argument("--source-experiment", default="E1",
                    help="Stage-1 checkpoint'lerinin okunacağı deney (varsayılan: E1)")
    ap.add_argument("--experiment", default=os.environ.get("EXPERIMENT", "E1p"),
                    help="Çıktıların yazılacağı deney kimliği (varsayılan: E1p)")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(C.LOG_DIR / "predict_stage1_only.log"),
                  logging.StreamHandler(sys.stdout)],
    )

    log.info("=== E1ʹ Stage-1-only inference ===")
    log.info("Kaynak deney (ckpt): %s", args.source_experiment)
    log.info("Hedef deney (output): %s", C.EXPERIMENT)
    log.info("Varyant: %s", args.variant)
    predict_variant(args.variant, args.source_experiment)
    log.info("=== tamamlandı ===")


if __name__ == "__main__":
    main()
