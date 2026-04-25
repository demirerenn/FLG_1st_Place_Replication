#!/usr/bin/env bash
# =====================================================================
# STEP mini-E3 — 2-variant ensemble (v1 + v2_ordinal_mean_1024), ~13-15 saat
# =====================================================================
# Amaç: H₃ (ensemble katkısı) hipotezinin **yön testi**. Tam 4-variant E3
# (~60 saat) yerine, çeşitlilik-optimal v2_ordinal_mean_1024 eklentisiyle
# 2-variant ensemble oluştur; FLG'nin +0.005–+0.010 ensemble iddiasının
# yönünün ASAP 2.0 açık setinde korunup korunmadığını ölç.
#
# Protokol tercihi:
#   - v2 E1-tarzı eğitilir (Stage-1 Persuade + Stage-2 Kaggle-Only),
#     PSEUDO-LABEL YOK.
#   - Gerekçe: H₂ belirsiz çıktı (±0.005 gürültü bandı; § 6.1);
#     ensemble testini pseudo-label karmaşasından arındırmak için
#     saf "two-staged ensemble" protokolünü seçiyoruz. Δ₃m = ensemble_E1(v1,v2)
#     − E1_v1 olarak formüle edilir.
#   - v1 E1 ağırlıkları/tahminleri ZATEN mevcut (models/E1/v1_mse_cls_1024/).
#     Bu script yalnızca v2'yi eğitir + ensemble.py ile iki varyant
#     arasında ortalama alır.
#
# Önkoşul:
#   - E1 v1 tamamlanmış olmalı (models/E1/v1_mse_cls_1024/{oof.npy,test_pred.npy}).
#
# Çıktılar:
#   - models/E1/v2_ordinal_mean_1024/...        — yeni v2 checkpoint ve OOF/test
#   - models/E1/ensemble_oof_result.json         — v1+v2 OOF ensemble QWK
#   - models/E1/ensemble_test_result.json        — v1+v2 test ensemble QWK
#   - models/E1/ensemble_test_predictions.csv    — satır-bazlı test tahminleri
#   - logs/E1/mini_E3.log                        — tam akış logu
#
# Karar kapısı (koşu sonrası):
#   - ensemble_test_qwk > v1_test_qwk (0.8222) ?
#     evet → H₃ yön doğrulandı; tezde "mini-ensemble kazancı" olarak raporla
#     hayır → tek varyant v1 tez için final sonuç; 4-variant E3 de zayıf
#              sinyal verme olasılığı yüksek
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"

V="v2_ordinal_mean_1024"
export EXPERIMENT=E1

mkdir -p "../logs/E1"
LOG="../logs/E1/mini_E3.log"

# Önkoşul kontrolü
V1_OOF="../models/E1/v1_mse_cls_1024/oof.npy"
V1_TEST="../models/E1/v1_mse_cls_1024/test_pred.npy"
if [[ ! -f "$V1_OOF" ]] || [[ ! -f "$V1_TEST" ]]; then
  echo "HATA: v1 E1 OOF/test bulunamadı." >&2
  echo "  Beklenen: $V1_OOF" >&2
  echo "  Beklenen: $V1_TEST" >&2
  echo "mini-E3'ten önce E1 v1 tamamlanmış olmalı." >&2
  exit 1
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG"
echo "STEP mini-E3 başlıyor — $(date -u +%FT%TZ)"          | tee -a "$LOG"
echo "  Varyant eklenen : $V"                               | tee -a "$LOG"
echo "  Protokol        : E1-tarzı (Stage-1 + Stage-2, pseudo YOK)" | tee -a "$LOG"
echo "  Baseline        : v1_mse_cls_1024 (E1 OOF QWK 0.8170, test 0.8222)" | tee -a "$LOG"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG"

echo ""                                                     | tee -a "$LOG"
echo ">>> [mini-E3.1] $V Stage-1 (Persuade pre-train, 5 fold × 3 epoch)" | tee -a "$LOG"
echo "    Tahmini süre: ~6 saat"                            | tee -a "$LOG"
python train.py --experiment E1 --variant "$V" --stage 1 --all-folds \
  2>&1 | tee -a "$LOG"

echo ""                                                     | tee -a "$LOG"
echo ">>> [mini-E3.2] $V Stage-2 (Kaggle-Only fine-tune, 5 fold × 2 epoch)" | tee -a "$LOG"
echo "    Tahmini süre: ~5 saat  (require-stage1 aktif)"    | tee -a "$LOG"
python train.py --experiment E1 --variant "$V" --stage 2 --all-folds \
  --require-stage1 2>&1 | tee -a "$LOG"

echo ""                                                     | tee -a "$LOG"
echo ">>> [mini-E3.3] $V predict (OOF + test, 5 fold ortalaması)" | tee -a "$LOG"
echo "    Tahmini süre: ~2 saat"                            | tee -a "$LOG"
python predict.py --experiment E1 --variant "$V" \
  2>&1 | tee -a "$LOG"

echo ""                                                     | tee -a "$LOG"
echo ">>> [mini-E3.4] Ensemble — v1 + v2 (ensemble.py otomatik; v3/v4 yoksa atlanır)" | tee -a "$LOG"
python ensemble.py --experiment E1 --mode both \
  2>&1 | tee -a "$LOG"

echo ""                                                     | tee -a "$LOG"
echo ">>> [mini-E3.5] İstatistiksel özetler" | tee -a "$LOG"
# v2 tek varyant için özet (E1 altında v2 kayıtları)
python stats.py summary --experiments E1 --variant "$V" 2>&1 | tee -a "$LOG" || true
# Honest OOF (Kaggle-Only alt) — v2 için
python stats_honest.py summary --experiments E0 E1 E1p E2 --variant "$V" 2>&1 | tee -a "$LOG" || true

echo ""                                                     | tee -a "$LOG"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG"
echo "STEP mini-E3 tamamlandı — $(date -u +%FT%TZ)"         | tee -a "$LOG"
echo ""                                                     | tee -a "$LOG"
echo "İNCELEME NOKTALARI (karar kapısı):"                    | tee -a "$LOG"
echo "  models/E1/ensemble_oof_result.json   — OOF QWK per-model + ensemble" | tee -a "$LOG"
echo "  models/E1/ensemble_test_result.json  — Test QWK per-model + ensemble" | tee -a "$LOG"
echo "  logs/E1/mini_E3.log                  — tam akış"     | tee -a "$LOG"
echo ""                                                     | tee -a "$LOG"
echo "YORUMLAMA:"                                            | tee -a "$LOG"
echo "  v1 E1 test QWK (baseline)     : 0.8222"              | tee -a "$LOG"
echo "  ensemble_test_qwk (hedef)     : 0.825-0.830 bandı"   | tee -a "$LOG"
echo "  Δ₃m = ensemble − v1          : +0.005 – +0.010 beklenen" | tee -a "$LOG"
echo ""                                                     | tee -a "$LOG"
echo "EĞER:"                                                 | tee -a "$LOG"
echo "  Δ₃m > 0.005  → H₃ yön doğrulandı; tam 4-variant E3'ün" | tee -a "$LOG"
echo "                 maliyet-fayda değerlendirmesi güncel" | tee -a "$LOG"
echo "  Δ₃m ≈ 0      → Ensemble kazancı ASAP 2.0'da marjinal;" | tee -a "$LOG"
echo "                 tez tek varyant üzerinden sonlandırılır" | tee -a "$LOG"
echo "  Δ₃m < 0      → Sürpriz; v2 modelinin kalite sorunu"   | tee -a "$LOG"
echo "                 (v2 tek variant QWK'sını kontrol et)"  | tee -a "$LOG"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "$LOG"
