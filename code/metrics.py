"""
metrics.py
==========
QWK (Quadratic Weighted Kappa) ve Nelder-Mead temelli threshold
optimizasyonu. FLG 1st place raporundaki yaklaşım:

  * model_wise opt + bootstrap (overfit azaltmak için)
  * threshold'ların modeller arası *ortalaması* alınır
"""

from __future__ import annotations
import logging
from typing import Sequence
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# QWK
# ──────────────────────────────────────────────────────────────────────
def qwk(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Quadratic Weighted Kappa, tamsayı sınıflar arası."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


# ──────────────────────────────────────────────────────────────────────
# Continuous → Ordinal sınıf dönüşümü
# ──────────────────────────────────────────────────────────────────────
def apply_thresholds(
    cont_pred: np.ndarray,
    thresholds: Sequence[float],
    score_min: int = C.SCORE_MIN,
    score_max: int = C.SCORE_MAX,
) -> np.ndarray:
    """
    cont_pred: (N,)  float (regresyon çıktısı)
    thresholds: (num_classes-1,) monoton artan eşikler
    returns: (N,) int  — score_min..score_max arası
    """
    t = np.sort(np.asarray(thresholds))
    out = np.full_like(cont_pred, fill_value=score_min, dtype=np.int64)
    for i, th in enumerate(t):
        out[cont_pred >= th] = score_min + i + 1
    out = np.clip(out, score_min, score_max)
    return out


# ──────────────────────────────────────────────────────────────────────
# Tek bir model için threshold arama (Nelder-Mead + bootstrap)
# ──────────────────────────────────────────────────────────────────────
def optimise_thresholds_single(
    y_true: np.ndarray,
    cont_pred: np.ndarray,
    n_bootstrap: int = C.THRESHOLD_BOOTSTRAP_N,
    sample_frac: float = C.THRESHOLD_SAMPLE_FRAC,
    seed: int = C.SEED,
) -> np.ndarray:
    """
    Nelder-Mead ile negatif-QWK minimize edilir. Overfitting riskini
    düşürmek için `n_bootstrap` kez alt-örneklem üstünde çözülür,
    bulunan eşiklerin medyanı döndürülür.
    """
    n_classes = C.NUM_CLASSES
    # Başlangıç noktası: eş aralıklı quantile'lar (örn. 1.5, 2.5, 3.5, 4.5, 5.5)
    q = np.linspace(0, 1, n_classes + 1)[1:-1]
    init = np.quantile(cont_pred, q)

    rng = np.random.default_rng(seed)
    N = len(y_true)
    k = int(N * sample_frac)
    collected: list[np.ndarray] = []

    def _loss(t, yt, yp):
        t = np.sort(t)
        yhat = apply_thresholds(yp, t)
        return -qwk(yt, yhat)

    for b in range(n_bootstrap):
        idx = rng.choice(N, size=k, replace=False)
        yt, yp = y_true[idx], cont_pred[idx]
        res = minimize(_loss, init, args=(yt, yp), method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 500})
        collected.append(np.sort(res.x))

    all_t = np.vstack(collected)
    med_t = np.median(all_t, axis=0)
    med_t = np.sort(med_t)
    return med_t


def average_thresholds(threshold_list: list[np.ndarray]) -> np.ndarray:
    """Modeller arası eşiklerin ortalaması (FLG: model-wise sonra avg)."""
    M = np.vstack(threshold_list)
    avg = np.mean(M, axis=0)
    return np.sort(avg)


# ──────────────────────────────────────────────────────────────────────
# Kendi-kendine test
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(0)
    y = rng.integers(C.SCORE_MIN, C.SCORE_MAX + 1, size=5000)
    cont = y + rng.normal(0, 0.6, size=y.shape)
    t = optimise_thresholds_single(y, cont, n_bootstrap=10)
    yhat = apply_thresholds(cont, t)
    print("eşikler   :", t)
    print("QWK(cont→yhat):", qwk(y, yhat))
