"""
pseudo_label.py
===============
Stage-2 fine-tuned (Kaggle-Only) modelle Persuade 2.0 eğitim verisini
yeniden etiketler. FLG raporu: "Train a model on the Kaggle-Only data and
re-label the Persuade 2.0 data with the model's predictions" (+0.005 QWK).

OOF (Out-Of-Fold) Protokolü
---------------------------
Her Persuade essay'i **yalnızca kendi fold'unda eğitim görmemiş modelin**
Stage-2 checkpoint'i tarafından etiketlenir:

    pseudo_j = mean_{v in V} pred_{v, f(j)}(j)      ,  j ∈ Persuade

burada f(j), essay j'nin valid fold'u; eğitim zamanı model_{v,f(j)} bu
essay'i görmediğinden tahmin sızıntısız (OOF) kalır. Sonraki Stage-1
eğitiminde essay j fold f(j) için valid'e düştüğünde pseudo etiketi
geçmiş fold'un eğitiminden etkilenmemiş olur.

Akademik referanslar
--------------------
- Lee, D.-H. (2013). *Pseudo-Label: The Simple and Efficient Semi-Supervised
  Learning Method for Deep Neural Networks*. ICML Workshop.
- Arazo, E. vd. (2020). *Pseudo-Labeling and Confirmation Bias in Deep
  Semi-Supervised Learning*. IJCNN.
- Rizve, M.N. vd. (2021). *In Defense of Pseudo-Labeling: An Uncertainty-
  Aware Pseudo-label Selection Framework for Semi-Supervised Learning*.
  ICLR.
- Cascante-Bonilla, P. vd. (2021). *Curriculum Labeling: Revisiting Pseudo-
  Labels for Semi-Supervised Learning*. AAAI.
- Kaggle AES2 topluluğunda OOF pseudo-label protokolü de facto standarttır
  (krş. Learning Agency Lab — Automated Essay Scoring 2.0 public top-10
  public notebooks, 2024).

Çıktı
-----
data/persuade_pseudo.csv      — essay_id, pseudo_score, src_fold, n_variants_used
data/persuade_pseudo.meta.json — üretim protokolü ve özet istatistikler
"""

from __future__ import annotations
import argparse, gc, json, logging, os, sys, time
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


@torch.no_grad()
def _infer(model, loader, variant, device, dtype):
    out_list = []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=(C.PRECISION != "fp32")):
            out = model(batch["input_ids"], batch["attention_mask"])
        if variant.loss == "ordinal":
            cont = ordinal_logits_to_score(out).float().cpu().numpy()
        else:
            cont = out.float().cpu().numpy()
        out_list.append(cont)
    return np.concatenate(out_list)


def generate_pseudo(variant_names=None):
    """
    OOF protokolü ile Stage-2 checkpoint'lerinden Persuade için pseudo etiket
    üretir. Tek varyant veya çoklu varyant (FLG 4'lü) desteklenir; her
    durumda fold-özel sıkılık korunur.
    """
    from train import get_variant
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[C.PRECISION]

    if variant_names:
        variants = [get_variant(v) for v in variant_names]
    else:
        variants = list(C.VARIANTS)

    log.info("=" * 72)
    log.info("OOF Pseudo-Label üretimi başladı")
    log.info("Deney (checkpoint kaynağı): EXPERIMENT=%s", C.EXPERIMENT)
    log.info("Kullanılacak varyantlar    : %s", [v.name for v in variants])
    log.info("Protokol                   : fold-özel OOF — pseudo_j = mean_v pred_{v,f(j)}(j)")
    log.info("=" * 72)

    labeled = pd.read_csv(C.LABELED_TRAIN_CSV)
    if "fold" not in labeled.columns:
        raise SystemExit("train_with_source.csv içinde 'fold' sütunu yok — önce data_prep.py çalıştırın.")
    persuade_df = (
        labeled[labeled["kaynak"] == "persuade"]
        .copy()
        .reset_index(drop=True)
    )
    N = len(persuade_df)
    log.info("Persuade essay sayısı: %d", N)
    log.info("Fold dağılımı:\n%s",
             persuade_df["fold"].astype(int).value_counts().sort_index().to_string())

    # Akümülatörler (fold-özel; global değil)
    pseudo = np.zeros(N, dtype=np.float64)
    n_used = np.zeros(N, dtype=np.int32)
    src_fold = persuade_df["fold"].astype(int).values.copy()

    tok_cache = {}
    for v in variants:
        if C.BACKBONE not in tok_cache:
            tok_cache[C.BACKBONE] = AutoTokenizer.from_pretrained(C.BACKBONE)
        tokenizer = tok_cache[C.BACKBONE]
        coll = Collator(tokenizer)
        head_type = "ordinal" if v.loss == "ordinal" else "regression"
        label_type = "ordinal" if v.loss == "ordinal" else "regression"

        for f in range(C.NUM_FOLDS):
            fold_mask = (persuade_df["fold"].values == f)
            n_fold = int(fold_mask.sum())
            if n_fold == 0:
                log.warning("[%s] fold=%d hiç Persuade essay'i yok — atlanıyor.",
                            v.name, f)
                continue

            ckpt = C.ckpt_path(v.name, f, 2) / "pytorch_model.bin"
            if not ckpt.exists():
                log.warning("[%s] fold=%d eksik Stage-2 checkpoint: %s — fold atlanıyor.",
                            v.name, f, ckpt)
                continue

            sub_df = persuade_df.loc[fold_mask].copy().reset_index(drop=True)
            ds = EssayDataset(sub_df, tokenizer, v.max_len,
                              label_type=label_type, inference=True)
            dl = DataLoader(ds, batch_size=C.BATCH_EVAL, shuffle=False,
                            num_workers=4, pin_memory=True, collate_fn=coll)

            model = EssayScorer(C.BACKBONE, v.pooling, head_type=head_type, dropout=0.0)
            model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
            model.to(device).eval()

            t0 = time.time()
            preds = _infer(model, dl, v, device, dtype)
            elapsed = time.time() - t0

            assert len(preds) == n_fold, \
                f"[{v.name} fold={f}] tahmin uzunluğu {len(preds)} ≠ fold boyu {n_fold}"

            # OOF yerleştirme: fold-f essay'leri için yalnızca model-f'in tahmini
            pseudo[fold_mask] += preds.astype(np.float64)
            n_used[fold_mask] += 1

            del model; gc.collect(); torch.cuda.empty_cache()
            log.info(
                "[pseudo][%s] fold=%d  n=%4d  mean_pred=%.3f  std_pred=%.3f  %5.1fs  (ckpt=%s)",
                v.name, f, n_fold, float(preds.mean()), float(preds.std()),
                elapsed, ckpt,
            )

    # Kapsama kontrolü — her essay için en az bir fold-özel tahmin olmalı
    missing_mask = (n_used == 0)
    if missing_mask.any():
        missing = int(missing_mask.sum())
        log.error("%d essay için hiçbir fold-özel checkpoint bulunamadı.", missing)
        # İlk 5 eksik essay'i göster
        preview = persuade_df.loc[missing_mask].head(5)[
            ["essay_id", "fold"]
        ].to_dict(orient="records")
        log.error("Örnek eksikler: %s", preview)
        raise SystemExit(
            "OOF pseudo-label üretilemedi. Önce tüm foldlar için Stage-2 "
            "checkpoint'leri hazır olmalı (train.py --stage 2 --all-folds)."
        )

    pseudo = pseudo / n_used
    pseudo = np.clip(pseudo, C.SCORE_MIN, C.SCORE_MAX)

    out = pd.DataFrame({
        "essay_id": persuade_df["essay_id"].values,
        "pseudo_score": pseudo.astype(np.float32),
        "src_fold": src_fold.astype(np.int32),
        "n_variants_used": n_used.astype(np.int32),
    })
    out_path = C.DATA_DIR / "persuade_pseudo.csv"
    out.to_csv(out_path, index=False)
    log.info(
        "Pseudo-label kaydedildi: %s  (N=%d, mean=%.3f, std=%.3f, min=%.3f, max=%.3f)",
        out_path, len(out), float(pseudo.mean()), float(pseudo.std()),
        float(pseudo.min()), float(pseudo.max()),
    )

    # Akademik izlenebilirlik için meta JSON
    uniq, cnt = np.unique(n_used, return_counts=True)
    meta = {
        "generated_at_utc": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "experiment_used_checkpoints_from": C.EXPERIMENT,
        "variants": [v.name for v in variants],
        "n_variants": len(variants),
        "n_folds": C.NUM_FOLDS,
        "protocol": "OOF (fold-specific): pseudo_j = mean_v pred_{v, f(j)}(j)",
        "n_essays": int(len(pseudo)),
        "mean_pseudo": float(pseudo.mean()),
        "std_pseudo":  float(pseudo.std()),
        "min_pseudo":  float(pseudo.min()),
        "max_pseudo":  float(pseudo.max()),
        "n_variants_per_essay_distribution":
            {int(k): int(c) for k, c in zip(uniq.tolist(), cnt.tolist())},
        "references": [
            "Lee (2013) ICML Workshop — Pseudo-Label",
            "Arazo et al. (2020) IJCNN — Pseudo-Labeling and Confirmation Bias",
            "Rizve et al. (2021) ICLR — UPS",
            "Cascante-Bonilla et al. (2021) AAAI — Curriculum Labeling",
        ],
    }
    meta_path = C.DATA_DIR / "persuade_pseudo.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    log.info("Pseudo-label meta: %s\n%s", meta_path, json.dumps(meta, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", action="append", default=None,
                    help="Belirli varyantın checkpoint'leriyle label üret. "
                         "Birden fazla kez verilerek çoklu varyant OOF ortalaması "
                         "(FLG 4-variant) elde edilebilir. Boşsa C.VARIANTS'in tamamı.")
    ap.add_argument("--experiment", default=os.environ.get("EXPERIMENT", "E2"),
                    help="Hangi deneyin Stage-2 checkpoint'leri kullanılsın? "
                         "(Genelde E2 öncesi E1 koşulduktan sonra E1 kullanılır.)")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(C.LOG_DIR / "pseudo_label.log"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    generate_pseudo(variant_names=args.variant)


if __name__ == "__main__":
    main()
