#!/usr/bin/env bash
# =====================================================================
# STEP E1ʹ — Stage-1-only ablation (≈ 1-2 saat, yalnızca inference)
# =====================================================================
# Amaç: H₁ʹ hipotezini test etmek:
#         Δ₁ʹ = E1 − E1ʹ > 0  ?
#         yani Stage-2 (Kaggle-Only fine-tune) gerçekten katkı yapıyor mu?
#
# Yöntem (inference-only):
#   - E1'in 5 fold Stage-1 checkpoint'i doğrudan inference'a sokulur;
#     hiçbir yeniden eğitim yapılmaz.
#   - Stage-1 modelleri Persuade 2.0 üstünde eğitilmiştir ve Kaggle-Only
#     etiketlerini hiç görmemiştir. Burada ölçülen şey: "Persuade ön-eğitim
#     tek başına Kaggle-Only'ye ne kadar genelliyor?"
#   - Aynı Stage-1 ağırlıklarını yeniden eğitmek yerine E1'den reuse etmek
#     (a) ~3 saatlik duplicate eğitimi eler; (b) E1'in Stage-2 üstüne
#     eklediği katkıyı matematiksel olarak tam izole eder (çünkü Stage-1
#     bileşeni birebir aynıdır).
#
# Çıktı konumu:
#   - models/E1p/v1_mse_cls_1024/{oof.npy, test_pred.npy, run_meta.json}
#   (E1 ve E2 çıktıları korunur; yeni klasör açılır.)
#
# Önkoşul:
#   - E1 Stage-1 checkpoint'leri tamamlanmış olmalı:
#     models/E1/v1_mse_cls_1024/fold{0..4}/stage1/pytorch_model.bin
#
# Karar kapısı:
#   - Δ₁ʹ = E1_mean − E1p_mean  (yön: H₁: E1 > E1ʹ)
#   - Δ₁ʹ > 0.010   → Stage-2 anlamlı katkı yapıyor → H₁ʹ kabul
#   - Δ₁ʹ ∈ [0, 0.01] → Stage-2 marjinal; tezde not düş
#   - Δ₁ʹ < 0       → Sürpriz; Stage-2 ezber yapmış olabilir, detaylı bak
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"

VAR="v1_mse_cls_1024"
SRC="E1"                  # Stage-1 checkpoint'lerinin okunacağı deney
export EXPERIMENT=E1p     # Çıktıların yazılacağı klasör

mkdir -p "../logs/E1p"

echo ">>> [E1ʹ.1] Stage-1-only inference (kaynak=$SRC, hedef=E1p)"
python predict_stage1_only.py \
  --experiment E1p \
  --variant "$VAR" \
  --source-experiment "$SRC" \
  2>&1 | tee -a "../logs/E1p/predict_stage1_only.log"

echo ">>> [E1ʹ.2] İstatistiksel karşılaştırma: E1ʹ → E1"
# Yön bilerek ters: H₁ = E1 > E1ʹ  (Stage-2'nin katkısı pozitif olmalı)
python stats.py compare --base E1p --new E1 --variant "$VAR"

echo ">>> [E1ʹ.3] Özet tablosu (E0, E1, E1ʹ, E2 yan yana)"
python stats.py summary --experiments E0 E1 E1p E2 --variant "$VAR"

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP E1ʹ tamamlandı."
echo ""
echo "İNCELEME NOKTALARI (karar kapısı):"
echo "  report/compare_E1p_vs_E1.json  — delta_mean burada Δ₁ʹ'ye denk"
echo "  report/ablation_summary.csv    — E1ʹ satırı eklendi"
echo ""
echo "YORUMLAMA:"
echo "  - Δ₁ʹ = mean_new - mean_base  (stats output'ta 'Δ (new-base)')"
echo "  - Pozitif Δ'nın anlamı: E1 (Stage-1 + Stage-2) > E1ʹ (Stage-1-only)"
echo "  - FLG iddiası: two-staged Δ₁ ≈ +0.015; bunun bir kısmı Δ₁ʹ olmalı"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
