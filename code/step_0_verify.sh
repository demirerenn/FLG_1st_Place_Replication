#!/usr/bin/env bash
# =====================================================================
# STEP 0 — Doğrulama (≈10 dakika)
# =====================================================================
# Amaç: GX10 + Docker ortamının, modelin, veri hazırlığının gerçekten
# çalıştığını ileri adımlara geçmeden doğrulamak.
#
# Kontrol edilenler:
#   1) CUDA görülüyor, bf16 destekli GPU, GB10 cihaz adı
#   2) DeBERTa V3 Large ağırlıkları indirilebiliyor (HF cache)
#   3) data_prep.py: 12.873 Persuade + 4.434 Kaggle-Only; test 7.421
#   4) metrics.py self-test (sentetik veri QWK)
#
# Bu script HİÇBİR MODEL EĞİTMEZ. Güvenle koşulabilir.
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../logs/verify ../report

echo ">>> [0.1] GPU / bf16 / cihaz kontrolü"
python config.py | tee ../logs/verify/gpu.log

echo ">>> [0.2] Veri hazırlığı (Persuade vs Kaggle-Only + 5 fold)"
python data_prep.py 2>&1 | tee ../logs/verify/data_prep.log

echo ">>> [0.3] Beklenen sayıların doğrulanması"
python - <<'PY' | tee -a ../logs/verify/data_prep.log
import pandas as pd, sys
import config as C
tr = pd.read_csv(C.LABELED_TRAIN_CSV)
te = pd.read_csv(C.LABELED_TEST_CSV)
print(f"train toplam : {len(tr)}")
print(f"  persuade   : {(tr['kaynak']=='persuade').sum()}  (bekl. 12873)")
print(f"  kaggle_only: {(tr['kaynak']=='kaggle_only').sum()}  (bekl. 4434)")
print(f"test toplam  : {len(te)}  (bekl. 7421)")
print(f"fold dağılımı:\n{tr['fold'].value_counts().sort_index()}")
assert len(te) == 7421, "Test sayısı beklentiyle uyuşmuyor"
assert abs((tr['kaynak']=='persuade').sum() - 12873) <= 5, "Persuade eşleşme sayısı sapkın"
print("OK")
PY

echo ">>> [0.4] metrics.py self-test"
python metrics.py 2>&1 | tee ../logs/verify/metrics_selftest.log

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP 0 tamamlandı."
echo "Kontrol edin:"
echo "  logs/verify/gpu.log              — cuda ok: True, GB10 cihaz"
echo "  logs/verify/data_prep.log        — 12873 + 4434 + 7421 sayıları"
echo "  logs/verify/metrics_selftest.log — QWK ~0.94 (sentetik)"
echo ""
echo "Hepsi yeşil ise bir sonraki adım:"
echo "  bash step_E0_baseline.sh"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
