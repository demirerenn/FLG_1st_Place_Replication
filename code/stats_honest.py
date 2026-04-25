"""
stats_honest.py
===============
Kaggle-Only alt küme üzerinde "honest" OOF istatistikleri.

Neden gerekli?
--------------
Ana stats.py tüm 17.307 train essay (Persuade 12.873 + Kaggle-Only 4.434)
üstünde OOF QWK hesaplar. İki-aşamalı eğitim ablation'larında (özellikle
E1ʹ — yalnız Stage-1 checkpoint'i ile inference) bu karışım yanıltıcı
olabilir: Stage-1 modeli Persuade-fold-f essay'lerini kendi validation seti
olarak kullanıp best-epoch seçimi yapmıştı, dolayısıyla E1ʹ'nin Persuade
alt kümesindeki OOF QWK'sı seçilim-biased ve optimistiktir.

Test seti %100 Kaggle-Only olduğundan, "honest" CV sinyali de Kaggle-Only
alt kümesi üzerinde hesaplanmalıdır. Bu protokol:
  - FLG'nin yarışma değerlendirmesiyle (Kaggle-Only test) tutarlıdır
  - Tüm deneyleri (E0/E1/E2/E1ʹ) aynı dağılımda karşılaştırır
  - Persuade-fold-f seçilim biasını eler

Referans: `report/E1p_findings.md` (paradoksun akademik kaydı).

Kullanım
--------
  python stats_honest.py compare --base E1p --new E1 --variant v1_mse_cls_1024
  python stats_honest.py summary --experiments E0 E1 E1p E2 --variant v1_mse_cls_1024

Çıktılar
--------
  report/compare_honest_{base}_vs_{new}.json
  report/ablation_honest_oof.csv
"""

from __future__ import annotations
import argparse, json, logging, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from metrics import qwk, apply_thresholds, optimise_thresholds_single

log = logging.getLogger(__name__)

# Kaynak filtre sabitleri — train_with_source.csv'deki 'kaynak' kolonu:
#   'persuade'    → Persuade 2.0 alt kümesi (12.873)
#   'kaggle_only' → yalnız Kaggle-Only (4.434)
KAYNAK_COL = "kaynak"
KAGGLE_TAG = "kaggle_only"


def _load_oof(experiment: str, variant: str) -> np.ndarray:
    p = C.ROOT / "models" / experiment / variant / "oof.npy"
    if not p.exists():
        raise FileNotFoundError(p)
    return np.load(p)


def _load_train_with_source() -> pd.DataFrame:
    df = pd.read_csv(C.LABELED_TRAIN_CSV)
    if KAYNAK_COL not in df.columns:
        raise RuntimeError(
            f"Beklenen sütun bulunamadı: '{KAYNAK_COL}'. "
            f"data_prep.py train_with_source.csv üretirken 'kaynak' kolonunu "
            f"eklemeli (persuade / kaggle_only)."
        )
    return df


def per_fold_qwk_kaggle_only(experiment: str, variant: str) -> np.ndarray:
    """
    Her fold için, SADECE Kaggle-Only alt kümesi üzerinde threshold opt + QWK.
    Persuade essay'leri dahil edilmez → Stage-1 seçilim biası elenir.

    Returns: shape (NUM_FOLDS,), her fold için honest QWK.
    """
    df = _load_train_with_source()
    cont = _load_oof(experiment, variant)
    assert len(df) == len(cont), f"OOF uzunluğu df ile uyumsuz: {len(cont)} vs {len(df)}"

    y = df["score"].astype(int).values
    folds = df["fold"].astype(int).values
    kaggle = (df[KAYNAK_COL] == KAGGLE_TAG).values

    out = []
    for f in range(C.NUM_FOLDS):
        m = (folds == f) & kaggle
        if m.sum() < 20:
            log.warning("fold=%d Kaggle-Only örneği <20 (%d) — atlanıyor", f, m.sum())
            out.append(float("nan"))
            continue
        t = optimise_thresholds_single(y[m], cont[m])
        yhat = apply_thresholds(cont[m], t)
        out.append(qwk(y[m], yhat))
    return np.asarray(out)


def compare_honest(base: str, new: str, variant: str = "v1_mse_cls_1024"):
    """
    Honest OOF (yalnız Kaggle-Only) üstünde paired Wilcoxon + Cohen d.
    Yön: H1 = new > base (stats.py'nin compare ile aynı konvansiyon).
    """
    a = per_fold_qwk_kaggle_only(base, variant)
    b = per_fold_qwk_kaggle_only(new,  variant)
    delta = b - a

    try:
        stat, pval = wilcoxon(a, b, alternative="less")   # H1: new > base
    except ValueError:
        stat, pval = float("nan"), float("nan")
    d = float(delta.mean() / (delta.std(ddof=1) + 1e-12))

    print(f"\n── HONEST ({base} → {new}, {variant}, Kaggle-Only alt OOF) ──")
    print(f"Per-fold {base}: {np.round(a, 4).tolist()}")
    print(f"Per-fold {new} : {np.round(b, 4).tolist()}")
    print(f"{base}: mean={a.mean():.4f} ± {a.std(ddof=1):.4f}")
    print(f"{new} : mean={b.mean():.4f} ± {b.std(ddof=1):.4f}")
    print(f"Δ (new-base) : mean={delta.mean():+.4f} ± {delta.std(ddof=1):.4f}")
    print(f"Wilcoxon p   : {pval:.4f}  (H1: {new} > {base})")
    print(f"Cohen's d    : {d:+.3f}")

    return {
        "base": base, "new": new, "variant": variant,
        "protocol": "kaggle_only_subset_oof",
        "note": ("Honest OOF: sadece 4434 Kaggle-Only essay üstünde fold-bazlı "
                 "threshold opt + QWK. Persuade-fold-f seçilim biası bu protokolde "
                 "tamamen elenir."),
        "per_fold_base": a.tolist(), "per_fold_new": b.tolist(),
        "mean_base": float(a.mean()), "std_base": float(a.std(ddof=1)),
        "mean_new":  float(b.mean()), "std_new":  float(b.std(ddof=1)),
        "delta_mean": float(delta.mean()),
        "delta_std":  float(delta.std(ddof=1)),
        "wilcoxon_p": float(pval),
        "cohens_d": d,
    }


def summary_honest(experiments: list[str], variant: str = "v1_mse_cls_1024"):
    """
    Tüm deneyler için hem toplam OOF (biased) hem Kaggle-Only alt OOF (honest)
    QWK değerlerini yan yana. Akademik raporda tablo olarak kullanılır.
    """
    df = _load_train_with_source()
    y = df["score"].astype(int).values
    folds = df["fold"].astype(int).values
    kaggle_mask = (df[KAYNAK_COL] == KAGGLE_TAG).values
    persuade_mask = ~kaggle_mask

    rows = []
    for e in experiments:
        try:
            cont = _load_oof(e, variant)
        except FileNotFoundError as ex:
            log.warning("Eksik: %s (%s)", e, ex)
            continue

        # Toplam OOF (stats.py ile aynı protokol — bias dahil)
        total_q = []
        persuade_q = []
        kaggle_q = []
        for f in range(C.NUM_FOLDS):
            m = folds == f
            # total
            t = optimise_thresholds_single(y[m], cont[m])
            total_q.append(qwk(y[m], apply_thresholds(cont[m], t)))
            # persuade alt
            mp = m & persuade_mask
            if mp.sum() >= 20:
                tp = optimise_thresholds_single(y[mp], cont[mp])
                persuade_q.append(qwk(y[mp], apply_thresholds(cont[mp], tp)))
            # kaggle alt
            mk = m & kaggle_mask
            if mk.sum() >= 20:
                tk = optimise_thresholds_single(y[mk], cont[mk])
                kaggle_q.append(qwk(y[mk], apply_thresholds(cont[mk], tk)))

        total_q = np.array(total_q)
        persuade_q = np.array(persuade_q) if persuade_q else np.array([np.nan])
        kaggle_q = np.array(kaggle_q) if kaggle_q else np.array([np.nan])

        rows.append({
            "experiment": e,
            "variant": variant,
            "oof_total_mean":     round(total_q.mean(), 4),
            "oof_total_std":      round(total_q.std(ddof=1), 4),
            "oof_persuade_mean":  round(persuade_q.mean(), 4),
            "oof_persuade_std":   round(persuade_q.std(ddof=1), 4) if persuade_q.size > 1 else np.nan,
            "oof_kaggle_mean":    round(kaggle_q.mean(), 4),        # ← HONEST ANA METRİK
            "oof_kaggle_std":     round(kaggle_q.std(ddof=1), 4) if kaggle_q.size > 1 else np.nan,
            "bias_inflation":     round(total_q.mean() - kaggle_q.mean(), 4),  # ne kadar şişmiş
        })

    out_df = pd.DataFrame(rows)
    print("\n── Honest OOF Özeti (Kaggle-Only alt kümesi ana metriktir) ──")
    print(out_df.to_string(index=False))
    print()
    print("Yorum: 'bias_inflation' = oof_total_mean − oof_kaggle_mean")
    print("       Büyük değer (→ özellikle E1ʹ) kaynak-karışık OOF'un seçilim biası ile")
    print("       şişmiş olduğunu gösterir. Raporda ana metrik 'oof_kaggle_mean'.")

    out_path = C.ROOT / "report" / "ablation_honest_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nKaydedildi: {out_path}")
    return out_df


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="Honest OOF karşılaştırması (Wilcoxon + Cohen d)")
    c.add_argument("--base", required=True)
    c.add_argument("--new",  required=True)
    c.add_argument("--variant", default="v1_mse_cls_1024")

    s = sub.add_parser("summary", help="Honest OOF özet tablosu")
    s.add_argument("--experiments", nargs="+", default=["E0", "E1", "E1p", "E2"])
    s.add_argument("--variant", default="v1_mse_cls_1024")

    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.cmd == "compare":
        res = compare_honest(args.base, args.new, args.variant)
        out = C.ROOT / "report" / f"compare_honest_{args.base}_vs_{args.new}.json"
        out.write_text(json.dumps(res, indent=2))
        print(f"Kaydedildi: {out}")
    elif args.cmd == "summary":
        summary_honest(args.experiments, args.variant)


if __name__ == "__main__":
    main()
