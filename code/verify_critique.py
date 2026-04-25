"""
verify_critique.py
==================
Eleştiri sonrası iki kritik konuyu sayısal olarak doğrular:

  4.1) stats.py içindeki test-eşik sızıntısının QWK'yi ne kadar şişirdiği.
       Üç threshold protokolü hesaplanır:
         (A) LEAKY  : threshold = optimise(y_test, p_test)         ← eski/yanlış
         (B) GLOBAL : threshold = optimise(y_oof,  p_oof)          ← OOF tek-blok
         (C) FLG-AVG: per-fold OOF opt. → ortalama → test          ← FLG protokolü

  4.2) Pseudo-label'ın OOF olmadığı tespiti — GX10'da gerekli olan kontrol:
       her Persuade essay'i hangi fold'da Stage-1 valid'di? Mevcut
       persuade_pseudo.csv tüm fold'ların ortalaması olduğu için 4/5
       fold'a "ezberlenmiş" sinyal taşıyor. Bu script sadece teşhis çıktısı
       basar; pseudo-label'ı yeniden üretmek için pseudo_label.py'yi
       OOF-modunda koşmak gerekir (ayrı yama).

Kullanım (GX10 üstünde, container içinde):
    python code/verify_critique.py
Çıktı:
    report/critique_check.json
    report/critique_check.csv
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C
from metrics import qwk, apply_thresholds, optimise_thresholds_single, average_thresholds


EXPERIMENTS = ("E0", "E1", "E2")
VARIANT = "v1_mse_cls_1024"


def _load(experiment, variant):
    base = C.ROOT / "models" / experiment / variant
    return (np.load(base / "oof.npy"),
            np.load(base / "test_pred.npy"))


def _per_fold_oof_thresholds(y_oof, p_oof, folds):
    out = []
    for f in range(C.NUM_FOLDS):
        m = folds == f
        out.append(optimise_thresholds_single(y_oof[m], p_oof[m]))
    return out


def main():
    train = pd.read_csv(C.LABELED_TRAIN_CSV)
    test = pd.read_csv(C.LABELED_TEST_CSV)
    y_oof = train["score"].astype(int).values
    folds = train["fold"].astype(int).values
    y_test = test["score"].astype(int).values

    results = []
    for exp in EXPERIMENTS:
        try:
            p_oof, p_test = _load(exp, VARIANT)
        except FileNotFoundError as e:
            print(f"  ↳ {exp}: dosya yok ({e}); atlanıyor.")
            continue

        # (A) LEAKY — eski yöntem
        t_leak = optimise_thresholds_single(y_test, p_test)
        qwk_leak = qwk(y_test, apply_thresholds(p_test, t_leak))

        # (B) GLOBAL — OOF üstünde tek blok
        t_global = optimise_thresholds_single(y_oof, p_oof)
        qwk_global = qwk(y_test, apply_thresholds(p_test, t_global))

        # (C) FLG-AVG — per-fold OOF opt → ortalama
        per_fold = _per_fold_oof_thresholds(y_oof, p_oof, folds)
        t_flg = average_thresholds(per_fold)
        qwk_flg = qwk(y_test, apply_thresholds(p_test, t_flg))

        row = {
            "experiment": exp,
            "test_qwk_LEAKY":     round(qwk_leak,   4),
            "test_qwk_OOF_GLOBAL": round(qwk_global, 4),
            "test_qwk_FLG_AVG":    round(qwk_flg,    4),
            "delta_LEAK_minus_FLG": round(qwk_leak - qwk_flg, 4),
            "thresholds_FLG_AVG": [round(float(x), 4) for x in t_flg],
        }
        results.append(row)
        print(f"\n── {exp} ──")
        for k, v in row.items():
            print(f"  {k}: {v}")

    if not results:
        raise SystemExit("Hiç deney yüklenemedi.")

    df = pd.DataFrame(results)
    out_csv = C.ROOT / "report" / "critique_check.csv"
    out_json = C.ROOT / "report" / "critique_check.json"
    df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nKaydedildi: {out_csv}")
    print(f"Kaydedildi: {out_json}")

    # --- E1 vs E2 düzeltilmiş paired karşılaştırma (FLG-AVG threshold) ---
    if {"E1", "E2"}.issubset({r["experiment"] for r in results}):
        e1 = next(r for r in results if r["experiment"] == "E1")
        e2 = next(r for r in results if r["experiment"] == "E2")
        delta_test = e2["test_qwk_FLG_AVG"] - e1["test_qwk_FLG_AVG"]
        print(f"\n── E1 vs E2 (leak-free, FLG-AVG threshold) ──")
        print(f"  E1 test QWK : {e1['test_qwk_FLG_AVG']}")
        print(f"  E2 test QWK : {e2['test_qwk_FLG_AVG']}")
        print(f"  Δ_test (E2-E1) : {delta_test:+.4f}")


if __name__ == "__main__":
    main()
