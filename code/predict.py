"""
predict.py
==========
Eğitilmiş checkpoint'lerden:
  1. OOF tahminleri (Stage-2 modeller ile, 5 fold birleşimi)
  2. Test seti tahminleri (her fold × TTA-yok; basit ortalama)

Kullanım:
  python predict.py --variant v1_mse_cls_1024
  python predict.py --all-variants
"""

from __future__ import annotations
import argparse, gc, logging, os, sys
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


def _load_model(variant, fold: int, stage: int, device) -> EssayScorer:
    head_type = "ordinal" if variant.loss == "ordinal" else "regression"
    model = EssayScorer(
        backbone=C.BACKBONE, pooling=variant.pooling,
        head_type=head_type, dropout=0.0,
    )
    sd_path = C.ckpt_path(variant.name, fold, stage) / "pytorch_model.bin"
    sd = torch.load(sd_path, map_location="cpu")
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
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


def predict_variant(variant_name: str):
    from train import get_variant
    v = get_variant(variant_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[C.PRECISION]

    tokenizer = AutoTokenizer.from_pretrained(C.BACKBONE)
    coll = Collator(tokenizer)

    train_df = pd.read_csv(C.LABELED_TRAIN_CSV)
    test_df  = pd.read_csv(C.LABELED_TEST_CSV)

    # OOF
    oof = np.zeros(len(train_df), dtype=np.float32)
    train_df = train_df.reset_index(drop=True)
    for f in range(C.NUM_FOLDS):
        val_df = train_df[train_df["fold"] == f].copy()
        val_ds = EssayDataset(val_df, tokenizer, v.max_len,
                              label_type=("ordinal" if v.loss == "ordinal" else "regression"),
                              inference=True)
        val_dl = DataLoader(val_ds, batch_size=C.BATCH_EVAL, shuffle=False,
                            num_workers=4, pin_memory=True, collate_fn=coll)
        model = _load_model(v, f, stage=2, device=device)
        p = _infer(model, val_dl, v, device, dtype)
        oof[val_df.index.values] = p
        del model; gc.collect(); torch.cuda.empty_cache()
        log.info("[%s] fold=%d OOF hazır (%d örnek).", v.name, f, len(val_df))

    C.oof_path(v.name).parent.mkdir(parents=True, exist_ok=True)
    np.save(C.oof_path(v.name), oof)
    log.info("OOF kaydedildi: %s", C.oof_path(v.name))

    # TEST — 5 fold ortalaması
    test_ds = EssayDataset(test_df, tokenizer, v.max_len,
                           label_type=("ordinal" if v.loss == "ordinal" else "regression"),
                           inference=True)
    test_dl = DataLoader(test_ds, batch_size=C.BATCH_EVAL, shuffle=False,
                         num_workers=4, pin_memory=True, collate_fn=coll)

    agg = np.zeros(len(test_df), dtype=np.float32)
    for f in range(C.NUM_FOLDS):
        model = _load_model(v, f, stage=2, device=device)
        p = _infer(model, test_dl, v, device, dtype)
        agg += p / C.NUM_FOLDS
        del model; gc.collect(); torch.cuda.empty_cache()
        log.info("[%s] test fold=%d hazır.", v.name, f)

    np.save(C.test_pred_path(v.name), agg)
    log.info("Test tahmini kaydedildi: %s", C.test_pred_path(v.name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    ap.add_argument("--all-variants", action="store_true")
    ap.add_argument("--experiment", default=os.environ.get("EXPERIMENT", "E2"))
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(C.LOG_DIR / "predict.log"),
                  logging.StreamHandler(sys.stdout)],
    )

    variants = [v.name for v in C.VARIANTS] if args.all_variants else [args.variant]
    for vn in variants:
        log.info("=== predict %s ===", vn)
        predict_variant(vn)


if __name__ == "__main__":
    main()
