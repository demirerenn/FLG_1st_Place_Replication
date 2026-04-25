#!/usr/bin/env bash
# =====================================================================
# STEP E0 — Baseline: v1, sadece Stage-2 (≈3 saat)
# =====================================================================
# Amaç: Kaggle-Only üzerinde tek aşamalı fine-tuning. Sonraki tüm
# deneyler bu baseline ile karşılaştırılacak (Δ₁ = E1 − E0).
#
# Önkoşul : step_0_verify.sh başarılı bitmiş olmalı (data_prep.py koşmuş).
# Çıktı   :
#   models/E0/v1_mse_cls_1024/foldX/stage2/pytorch_model.bin
#   models/E0/v1_mse_cls_1024/oof.npy
#   models/E0/v1_mse_cls_1024/test_pred.npy
#   logs/E0/train.log, logs/E0/predict.log
#
# Karar kapısı (bu adım bitince bakılacak):
#   - OOF QWK mean ≥ 0.75 mi? (çok altında ise bug var, E1'e geçme)
#   - 5 fold arası std < 0.03 mü? (stabilite)
#   - Test QWK CI saçılıyor mu?
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"

VAR="v1_mse_cls_1024"
export EXPERIMENT=E0

echo ">>> [E0.1] Stage-2 eğitimi (5 fold)"
python train.py --experiment E0 --variant "$VAR" --stage 2 --all-folds

echo ">>> [E0.2] OOF + test tahminleri"
python predict.py --experiment E0 --variant "$VAR"

echo ">>> [E0.3] İstatistiksel özet"
python stats.py summary --experiments E0 --variant "$VAR"

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP E0 tamamlandı."
echo ""
echo "İNCELEME NOKTALARI (karar kapısı):"
echo "  report/ablation_summary.csv   — E0 satırı: oof_qwk_mean, test_qwk"
echo "  logs/E0/train.log             — fold başına val QWK (gradient nan var mı?)"
echo ""
echo "EĞER:"
echo "  - OOF QWK < 0.70  → bug var, E1'e GEÇME, önce incele"
echo "  - OOF std > 0.04  → fold sızıntısı olabilir, data_prep'i gözden geçir"
echo "  - Yeşil          → bash step_E1_twostaged.sh"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
