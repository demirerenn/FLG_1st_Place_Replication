#!/usr/bin/env bash
# =====================================================================
# STEP E2 — Pseudo-label round-2: v1 (≈6 saat)  [CLEAN OOF PROTOCOL]
# =====================================================================
# Amaç: FLG'nin "+0.005 QWK" olarak raporladığı pseudo-label katkısını
# replikasyon ortamında ölç. Δ₂ = E2 − E1.
#
# OOF düzeltmesi: pseudo_label.py fold-özel OOF protokolüne göre çalışır;
# her Persuade essay'i yalnızca kendi fold'unda eğitim görmemiş Stage-2
# checkpoint'inin tahminini alır (Lee 2013; Arazo 2020; Rizve 2021).
#
# Akış:
#   1) E1'in Stage-2 checkpoint'leri ile Persuade OOF pseudo-label üretilir
#      (pseudo_label.py → data/persuade_pseudo.csv).
#   2) Yeni pseudo skorlar ile Stage-1 (E2) yeniden eğitilir (--pseudo).
#   3) Stage-2 (Kaggle-Only, gerçek etiketler) yeniden fine-tune edilir
#      (--require-stage1 → sessiz E0-fallback engeli).
#   4) predict + sızıntısız ensemble + compare (E1 → E2).
#
# Önkoşul : E1 tamamlanmış olmalı (Stage-2 checkpoint'leri).
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"

VAR="v1_mse_cls_1024"

echo ">>> [E2.1] OOF Pseudo-label üret (E1'in Stage-2 checkpoint'leriyle)"
EXPERIMENT=E1 python pseudo_label.py --experiment E1 --variant "$VAR" \
  2>&1 | tee -a "../logs/E2/pseudo_label.log"

export EXPERIMENT=E2

echo ">>> [E2.2] Stage-1 (pseudo-Persuade ile)"
python train.py --experiment E2 --variant "$VAR" --stage 1 --all-folds --pseudo

echo ">>> [E2.3] Stage-2 (Kaggle-Only, gerçek etiketler; Stage-1 zorunlu)"
python train.py --experiment E2 --variant "$VAR" --stage 2 --all-folds \
  --require-stage1

echo ">>> [E2.4] OOF + test tahminleri"
python predict.py --experiment E2 --variant "$VAR"

echo ">>> [E2.5] İstatistiksel karşılaştırma: E1 → E2 (sızıntısız)"
python stats.py compare --base E1 --new E2 --variant "$VAR"
python stats.py summary --experiments E0 E1 E1p E2 --variant "$VAR"

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP E2 tamamlandı."
echo ""
echo "İNCELEME NOKTALARI (karar kapısı):"
echo "  report/compare_E1_vs_E2.json  — FLG iddiası Δ₂ ≈ +0.005"
echo "  data/persuade_pseudo.csv      — pseudo dağılımı makul mü?"
echo ""
echo "EĞER:"
echo "  - Δ₂ < 0        → pseudo zarar veriyor, olası sebepler:"
echo "                     (a) pseudo noisy, threshold ile yuvarlama dene,"
echo "                     (b) Stage-1 epoch azaltılmalı (overfit riski)"
echo "  - Δ₂ ≥ +0.003  → H₂ doğrulandı, tam ensemble'a geçebiliriz:"
echo "                     bash step_E3_ensemble.sh"
echo ""
echo "NOT: E3 en pahalı adım (~15 saat). Tek varyant v1 ile tezi"
echo "sonlandırma seçeneğimiz de var — Δ₁, Δ₂ bulgular zaten yeterli."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
