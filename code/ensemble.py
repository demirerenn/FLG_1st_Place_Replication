"""
ensemble.py
===========
Her varyantın OOF ve test tahminlerini toplar, **OOF üstünde** model-düzey
threshold optimizasyonu yapar, bu eşiklerin varyantlar-arası ortalamasını
alır ve nihai ensemble QWK'sini hesaplar.

Sızıntı Kontrolü (Test-set Leak)
--------------------------------
- Per-variant threshold  → yalnızca o varyantın OOF (train-only) tahminleri.
- Ensemble threshold     → per-variant eşiklerin aritmetik ortalaması
                           (FLG protokolü).
- Test QWK               → ensemble thresh., test continuous tahminlere uygulanır.
Test etiketleri eşik optimizasyonunda **asla** kullanılmaz. Daha önceki
sürümdeki `optimise_thresholds_single(y_test, ...)` çağrıları fallback
olsa bile sızıntıya yol açıyordu; bu sürümde dosya eksikse hard-fail.

Kullanım
--------
  python ensemble.py --mode oof            # train-internal QWK (OOF)
  python ensemble.py --mode test           # ASAP 2.0 test setinde QWK
  python ensemble.py --mode both
  python ensemble.py --mode both --experiment E3
"""

from __future__ import annotations
import argparse, json, logging, os, sys
from pathlib import Path

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--experiment", default=None)
_pre_args, _ = _pre.parse_known_args()
if _pre_args.experiment is not None:
    os.environ["EXPERIMENT"] = _pre_args.experiment

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from metrics import qwk, apply_thresholds, optimise_thresholds_single, average_thresholds


log = logging.getLogger(__name__)


def _load_oof_continuous() -> dict[str, np.ndarray]:
    out = {}
    for v in C.VARIANTS:
        p = C.oof_path(v.name)
        if not p.exists():
            log.warning("OOF dosyası yok: %s", p)
            continue
        out[v.name] = np.load(p)
    return out


def _load_test_continuous() -> dict[str, np.ndarray]:
    out = {}
    for v in C.VARIANTS:
        p = C.test_pred_path(v.name)
        if not p.exists():
            log.warning("Test tahmini yok: %s", p)
            continue
        out[v.name] = np.load(p)
    return out


def run_oof():
    train = pd.read_csv(C.LABELED_TRAIN_CSV)
    oof_dict = _load_oof_continuous()
    if not oof_dict:
        raise SystemExit("OOF tahminleri eksik. Önce predict.py --all-variants çalıştırın.")

    y = train["score"].astype(int).values

    # Model-wise threshold (bootstrap, OOF üstünde — sızıntısız)
    t_list = []
    per_model = {}
    for name, preds in oof_dict.items():
        t = optimise_thresholds_single(y, preds)
        t_list.append(t)
        yhat = apply_thresholds(preds, t)
        per_model[name] = float(qwk(y, yhat))
        log.info("  %s  QWK=%.4f  thresholds=%s", name, per_model[name],
                 np.round(t, 3).tolist())

    # Weighted average of continuous preds
    names = list(oof_dict.keys())
    W = np.array([C.ENSEMBLE_WEIGHTS.get(n, 1.0) for n in names])
    W /= W.sum()
    stack = np.vstack([oof_dict[n] for n in names])
    ensemble_cont = (stack * W[:, None]).sum(axis=0)

    # Average thresholds (FLG)
    t_avg = average_thresholds(t_list)
    yhat_ens = apply_thresholds(ensemble_cont, t_avg)
    ens_qwk = qwk(y, yhat_ens)

    # Diagnostik: ensemble'ın kendi optimum eşikleri (OOF üstünde)
    t_on_ens = optimise_thresholds_single(y, ensemble_cont)
    yhat_ens_own = apply_thresholds(ensemble_cont, t_on_ens)
    ens_qwk_own = qwk(y, yhat_ens_own)

    result = {
        "per_model_thresholds": {n: t.tolist() for n, t in zip(names, t_list)},
        "per_model_oof_qwk": per_model,
        "ensemble_weights": {n: float(w) for n, w in zip(names, W)},
        "ensemble_oof_qwk_avg_thresh": float(ens_qwk),
        "ensemble_oof_qwk_opt_thresh_DIAGNOSTIC": float(ens_qwk_own),
        "avg_thresholds": t_avg.tolist(),
        "opt_thresholds_on_ens_DIAGNOSTIC": t_on_ens.tolist(),
        "note": (
            "avg_thresholds birincil FLG protokolüdür. "
            "opt_thresholds_on_ens_DIAGNOSTIC yalnızca overfit kontrolüdür; "
            "test'e uygulanması önerilmez."
        ),
    }
    log.info("OOF sonuçları:\n%s", json.dumps(result, indent=2))
    (C.MODEL_DIR / "ensemble_oof_result.json").write_text(json.dumps(result, indent=2))

    return result, t_avg, t_list, names


def run_test(t_avg: np.ndarray | None = None,
             per_model_thresholds: list[np.ndarray] | None = None,
             per_model_names: list[str] | None = None):
    test = pd.read_csv(C.LABELED_TEST_CSV)
    test_dict = _load_test_continuous()
    if not test_dict:
        raise SystemExit("Test tahminleri eksik. Önce predict.py --all-variants çalıştırın.")

    y = test["score"].astype(int).values

    names = list(test_dict.keys())
    W = np.array([C.ENSEMBLE_WEIGHTS.get(n, 1.0) for n in names])
    W /= W.sum()
    stack = np.vstack([test_dict[n] for n in names])
    ensemble_cont = (stack * W[:, None]).sum(axis=0)

    # OOF üstünde üretilmiş ortalama eşik — sızıntısız zorunluluk
    if t_avg is None or per_model_thresholds is None:
        p = C.MODEL_DIR / "ensemble_oof_result.json"
        if not p.exists():
            raise SystemExit(
                f"Test eşiği için ensemble_oof_result.json bulunamadı ({p}). "
                "Önce `ensemble.py --mode oof` çalıştırın. "
                "TEST ETİKETLERİ ÜZERİNDE EŞİK OPTİMİZASYONU YAPMAK YASAKTIR."
            )
        d = json.loads(p.read_text())
        t_avg = np.array(d["avg_thresholds"])
        per_model_thresholds = [np.array(d["per_model_thresholds"][n]) for n in names]
        per_model_names = names
    elif per_model_names is None:
        per_model_names = names

    yhat = apply_thresholds(ensemble_cont, t_avg)
    test_qwk = qwk(y, yhat)
    log.info("TEST QWK (avg_thresh, OOF-derived) = %.4f", test_qwk)

    # Per-model test QWK — OOF'ta öğrenilmiş kendi eşiği ile (sızıntısız)
    per_model = {}
    ptd = dict(zip(per_model_names, per_model_thresholds))
    for n, preds in test_dict.items():
        if n not in ptd:
            raise SystemExit(
                f"Per-model threshold eksik: {n}. ensemble_oof_result.json yeniden üretilmeli."
            )
        t_n = ptd[n]
        per_model[n] = float(qwk(y, apply_thresholds(preds, t_n)))
        log.info("  %s  TEST_QWK=%.4f  (OOF-derived thresholds=%s)",
                 n, per_model[n], np.round(t_n, 3).tolist())

    result = {
        "per_model_test_qwk": per_model,
        "ensemble_test_qwk": float(test_qwk),
        "avg_thresholds": t_avg.tolist(),
        "ensemble_weights": {n: float(w) for n, w in zip(names, W)},
        "note": "Tüm eşikler OOF tahminleri üzerinde öğrenildi; test etiketleri kullanılmadı.",
    }
    (C.MODEL_DIR / "ensemble_test_result.json").write_text(json.dumps(result, indent=2))

    # test tahmini + yhat dosyası
    out = test.copy()
    out["pred_score"] = yhat
    out["pred_cont"] = ensemble_cont
    out.to_csv(C.MODEL_DIR / "ensemble_test_predictions.csv", index=False)
    log.info("Test sonuçları yazıldı: %s",
             C.MODEL_DIR / "ensemble_test_predictions.csv")

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["oof", "test", "both"], default="both")
    ap.add_argument("--experiment", default=os.environ.get("EXPERIMENT", "E2"))
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(C.LOG_DIR / "ensemble.log"),
                  logging.StreamHandler(sys.stdout)],
    )

    t_avg = None
    per_t = None
    per_n = None
    if args.mode in ("oof", "both"):
        _, t_avg, per_t, per_n = run_oof()
    if args.mode in ("test", "both"):
        run_test(t_avg, per_t, per_n)


if __name__ == "__main__":
    main()
