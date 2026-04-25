#!/usr/bin/env bash
# =====================================================================
# STEP E3 — 4-variant ensemble (≈15 saat)
# =====================================================================
# Amaç: FLG'nin final modelini tam replikasyonu. v1'e ek olarak v2, v3, v4
# varyantlarını E2 protokolüyle (Stage-1 + Stage-2 + pseudo) eğit,
# sonra 4 modelin ensemble'ını oluştur. Δ₃ = E3 − E2.
#
# UYARI: EN PAHALI ADIM. 3 ek varyant × ~5 saat = ~15 saat.
# Tezin asıl bilimsel katkısı E0..E2'de; E3 "numarayı kapatma" aşaması.
# Zaman/kaynak darsa bu adımı atlamak da geçerli bir akademik karardır;
# raporu "tek varyant + pseudo" başlığı altında sunarız.
#
# Önkoşul : E1 ve E2 (v1 için) tamamlanmış olmalı.
# Akış    : Her varyant için E1 (two-staged) → pseudo → E2 (+pseudo) → predict
#           Sonra ensemble.py 4 variant ortalaması + threshold avg.
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"

OTHER_VARIANTS=(v2_ordinal_mean_1024 v3_mse_attn_1536 v4_smoothl1_mean_1024)

for V in "${OTHER_VARIANTS[@]}"; do
  echo ""
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo "  $V  — E1 protokolü"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  EXPERIMENT=E1 python train.py --experiment E1 --variant "$V" --stage 1 --all-folds
  EXPERIMENT=E1 python train.py --experiment E1 --variant "$V" --stage 2 --all-folds \
    --require-stage1
  EXPERIMENT=E1 python predict.py --experiment E1 --variant "$V"

  echo ""
  echo "  $V  — OOF pseudo + E2 protokolü"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  EXPERIMENT=E1 python pseudo_label.py --experiment E1 --variant "$V"
  EXPERIMENT=E2 python train.py --experiment E2 --variant "$V" --stage 1 --all-folds --pseudo
  EXPERIMENT=E2 python train.py --experiment E2 --variant "$V" --stage 2 --all-folds \
    --require-stage1
  EXPERIMENT=E2 python predict.py --experiment E2 --variant "$V"
done

echo ">>> [E3.final] 4-variant ensemble (OOF + test)"
EXPERIMENT=E2 python ensemble.py --experiment E2 --mode both

echo ">>> [E3.stats] Final karşılaştırmalar"
python stats.py summary --experiments E2 --variant v1_mse_cls_1024
for V in "${OTHER_VARIANTS[@]}"; do
  python stats.py summary --experiments E2 --variant "$V"
done

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP E3 tamamlandı. REPLİKASYON TAMAMLANDI."
echo ""
echo "FİNAL ÇIKTI:"
echo "  models/E2/ensemble_test_result.json  — Ensemble QWK"
echo "  models/E2/ensemble_oof_result.json   — OOF QWK + per-model"
echo "  report/ablation_summary.csv          — Tüm deneylerin özeti"
echo ""
echo "Sıradaki iş: akademik_rapor_final.md'yi gerçek sayılarla doldur."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
