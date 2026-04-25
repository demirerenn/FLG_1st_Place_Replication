"""
stats.py
========
Ablation deneylerini karşılaştırmak için istatistiksel araçlar:

- Fold-bazlı QWK mean ± std
- Bootstrap güven aralığı (test setinde N=1000)
- Paired Wilcoxon signed-rank testi (5 fold arası)
- Effect size (Cohen's d, paired)

Kullanım:
  python stats.py compare --base E0 --new E1 --metric test
  python stats.py compare --base E1 --new E2 --metric oof
  python stats.py summary --experiments E0 E1 E2 E3
"""

from __future__ import annotations
import argparse, json, logging, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, bootstrap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from metrics import qwk, apply_thresholds, optimise_thresholds_single

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Ana metrikler
# ──────────────────────────────────────────────────────────────────────
def _load_oof(experiment: str, variant: str) -> np.ndarray:
    p = C.ROOT / "models" / experiment / variant / "oof.npy"
    if not p.exists():
        raise FileNotFoundError(p)
    return np.load(p)


def _load_test(experiment: str, variant: str) -> np.ndarray:
    p = C.ROOT / "models" / experiment / variant / "test_pred.npy"
    if not p.exists():
        raise FileNotFoundError(p)
    return np.load(p)


def _load_true_labels(subset: str):
    if subset == "oof":
        df = pd.read_csv(C.LABELED_TRAIN_CSV)
        return df["score"].astype(int).values, df["fold"].astype(int).values
    else:
        df = pd.read_csv(C.LABELED_TEST_CSV)
        return df["score"].astype(int).values, None


# ──────────────────────────────────────────────────────────────────────
# Fold bazlı QWK
# ──────────────────────────────────────────────────────────────────────
def per_fold_qwk(experiment: str, variant: str) -> np.ndarray:
    """Her fold için ayrı threshold opt + QWK. len=NUM_FOLDS."""
    y, folds = _load_true_labels("oof")
    cont = _load_oof(experiment, variant)
    out = []
    for f in range(C.NUM_FOLDS):
        m = folds == f
        t = optimise_thresholds_single(y[m], cont[m])
        yhat = apply_thresholds(cont[m], t)
        out.append(qwk(y[m], yhat))
    return np.asarray(out)


# ──────────────────────────────────────────────────────────────────────
# Test QWK (bootstrap CI) — leak-free; threshold OOF üstünde öğrenilir
# ──────────────────────────────────────────────────────────────────────
def _learn_threshold_from_oof(experiment: str, variant: str,
                              mode: str = "flg_avg") -> np.ndarray:
    """
    OOF tahminlerinden threshold üretir; test setine sızıntısız uygulamak için.

    mode:
      - "global": tüm OOF üstünde tek bir Nelder-Mead opt.
      - "flg_avg": FLG'nin yöntemi — her fold için ayrı opt., ortalamasını al.
                   Tek-variant koşulu için makul yaklaşım.
    """
    y, folds = _load_true_labels("oof")
    cont = _load_oof(experiment, variant)
    if mode == "global":
        return optimise_thresholds_single(y, cont)
    elif mode == "flg_avg":
        from metrics import average_thresholds
        thresholds = []
        for f in range(C.NUM_FOLDS):
            m = folds == f
            thresholds.append(optimise_thresholds_single(y[m], cont[m]))
        return average_thresholds(thresholds)
    else:
        raise ValueError(f"unknown mode: {mode}")


def test_qwk_with_ci(experiment: str, variant: str, n_boot: int = 1000,
                     seed: int = C.SEED,
                     threshold_mode: str = "flg_avg",
                     ) -> tuple[float, float, float]:
    """
    DİKKAT: Önceki sürümde threshold test etiketleri üzerinde optimize
    ediliyordu; bu test-set sızıntısıydı (rapor: § 7.x). Şu anki sürüm
    threshold'u OOF üstünde öğrenip test'e aynen uygular (FLG protokolü).
    """
    y, _ = _load_true_labels("test")
    cont = _load_test(experiment, variant)
    t = _learn_threshold_from_oof(experiment, variant, mode=threshold_mode)
    yhat = apply_thresholds(cont, t)
    base = qwk(y, yhat)

    rng = np.random.default_rng(seed)
    N = len(y)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, N, size=N)
        samples.append(qwk(y[idx], yhat[idx]))
    ci = np.quantile(samples, [0.025, 0.975])
    return float(base), float(ci[0]), float(ci[1])


# ──────────────────────────────────────────────────────────────────────
# İki deneyin paired Wilcoxon karşılaştırması
# ──────────────────────────────────────────────────────────────────────
def compare_experiments(base: str, new: str, variant: str = "v1_mse_cls_1024"):
    a = per_fold_qwk(base, variant)
    b = per_fold_qwk(new,  variant)
    assert len(a) == len(b) == C.NUM_FOLDS

    delta = b - a
    # Paired Wilcoxon (5 sample küçük ama yine de raporlanır)
    try:
        stat, pval = wilcoxon(a, b, alternative="less")  # H1: new > base
    except ValueError:
        stat, pval = float("nan"), float("nan")
    # Cohen's d (paired)
    d = float(delta.mean() / (delta.std(ddof=1) + 1e-12))

    print(f"\n── {base} → {new} ({variant}) ──")
    print(f"Per-fold {base}: {np.round(a, 4).tolist()}")
    print(f"Per-fold {new} : {np.round(b, 4).tolist()}")
    print(f"{base}: mean={a.mean():.4f} ± {a.std(ddof=1):.4f}")
    print(f"{new} : mean={b.mean():.4f} ± {b.std(ddof=1):.4f}")
    print(f"Δ (new-base) : mean={delta.mean():+.4f} ± {delta.std(ddof=1):.4f}")
    print(f"Wilcoxon p   : {pval:.4f}  (H1: {new} > {base})")
    print(f"Cohen's d    : {d:+.3f}")

    return {
        "base": base, "new": new, "variant": variant,
        "per_fold_base": a.tolist(), "per_fold_new": b.tolist(),
        "mean_base": float(a.mean()), "std_base": float(a.std(ddof=1)),
        "mean_new":  float(b.mean()), "std_new":  float(b.std(ddof=1)),
        "delta_mean": float(delta.mean()),
        "delta_std":  float(delta.std(ddof=1)),
        "wilcoxon_p": float(pval),
        "cohens_d": d,
    }


def summary(experiments: list[str], variant: str = "v1_mse_cls_1024"):
    rows = []
    for e in experiments:
        try:
            fold_q = per_fold_qwk(e, variant)
            try:
                tq, lo, hi = test_qwk_with_ci(e, variant)
            except FileNotFoundError:
                tq, lo, hi = float("nan"), float("nan"), float("nan")
            rows.append({
                "experiment": e,
                "variant": variant,
                "oof_qwk_mean": round(fold_q.mean(), 4),
                "oof_qwk_std":  round(fold_q.std(ddof=1), 4),
                "test_qwk":     round(tq, 4) if not np.isnan(tq) else "NA",
                "test_ci_lo":   round(lo, 4) if not np.isnan(lo) else "NA",
                "test_ci_hi":   round(hi, 4) if not np.isnan(hi) else "NA",
            })
        except FileNotFoundError as ex:
            log.warning("Eksik: %s (%s)", e, ex)

    df = pd.DataFrame(rows)
    print("\n── Özet tablosu ──")
    print(df.to_string(index=False))
    out = C.ROOT / "report" / "ablation_summary.csv"
    df.to_csv(out, index=False)
    print(f"\nKaydedildi: {out}")
    return df


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare")
    c.add_argument("--base", required=True)
    c.add_argument("--new",  required=True)
    c.add_argument("--variant", default="v1_mse_cls_1024")

    s = sub.add_parser("summary")
    s.add_argument("--experiments", nargs="+", default=["E0", "E1", "E2", "E3"])
    s.add_argument("--variant", default="v1_mse_cls_1024")

    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.cmd == "compare":
        res = compare_experiments(args.base, args.new, args.variant)
        out = C.ROOT / "report" / f"compare_{args.base}_vs_{args.new}.json"
        out.write_text(json.dumps(res, indent=2))
        print(f"Kaydedildi: {out}")
    elif args.cmd == "summary":
        summary(args.experiments, args.variant)


if __name__ == "__main__":
    main()
