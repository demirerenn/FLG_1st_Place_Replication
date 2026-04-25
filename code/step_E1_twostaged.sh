#!/usr/bin/env bash
# =====================================================================
# STEP E1 — Two-staged: v1, Stage-1 → Stage-2 (≈5 saat)
# =====================================================================
# Amaç: FLG'nin temel iddiası olan "two-staged training +0.015 QWK"
# katkısını ölç. Δ₁ = E1 − E0.
#
# Önkoşul : E0 tamamlanmış olmalı.
# Akış    :
#   1) Stage-1  — Persuade 2.0 üzerinde (12.873 essay, 3 epoch, LR 1e-5)
#   2) Stage-2  — Kaggle-Only üzerinde, Stage-1 ağırlıklarından başlayarak
#   3) predict  — OOF + test
#   4) compare  — paired Wilcoxon + Cohen's d  (E0 → E1)
#
# Karar kapısı:
#   - Δ₁ (E1 − E0) pozitif mi? FLG iddiası ~+0.015
#   - Cohen's d > 0 ve fold-bazlı delta'lar tutarlı mı (en az 4/5 pozitif)?
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"

VAR="v1_mse_cls_1024"
export EXPERIMENT=E1

echo ">>> [E1.1] Stage-1 (Persuade pre-train, 5 fold)"
python train.py --experiment E1 --variant "$VAR" --stage 1 --all-folds

echo ">>> [E1.2] Stage-2 (Kaggle-Only fine-tune, 5 fold; Stage-1 zorunlu)"
python train.py --experiment E1 --variant "$VAR" --stage 2 --all-folds \
  --require-stage1

echo ">>> [E1.3] OOF + test tahminleri"
python predict.py --experiment E1 --variant "$VAR"

echo ">>> [E1.4] İstatistiksel karşılaştırma: E0 → E1"
python stats.py compare --base E0 --new E1 --variant "$VAR"
python stats.py summary --experiments E0 E1 --variant "$VAR"

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP E1 tamamlandı."
echo ""
echo "İNCELEME NOKTALARI (karar kapısı):"
echo "  report/compare_E0_vs_E1.json  — delta_mean, cohens_d, wilcoxon_p"
echo "  report/ablation_summary.csv   — E0 ve E1 yan yana"
echo ""
echo "EĞER:"
echo "  - Δ₁ < 0             → Stage-1 zarar veriyor; LR/epoch incele,"
echo "                           veri etiket eşleşmesini tekrar doğrula"
echo "  - Δ₁ ∈ [0, +0.005]   → Yan kazanç zayıf; devam et ama tezde not düş"
echo "  - Δ₁ ≥ +0.010        → Yeşil, bir sonraki adım:"
echo "                           bash step_E1p_stage1only.sh"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
