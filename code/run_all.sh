#!/usr/bin/env bash
# =====================================================================
# FLG 1st Place Replikasyonu — ASUS Ascent GX10 (GB10 Grace Blackwell)
# Container: aes-thesis-trainer:latest (FROM nvcr.io/nvidia/pytorch:25.12-py3)
# =====================================================================
# Tüm pipeline'ı tek komutla çalıştırır:
#   1) Veri hazırlığı + fold üretimi
#   2) Her varyant × fold için Stage-1 (Persuade) eğitimi
#   3) Her varyant × fold için Stage-2 (Kaggle-Only) fine-tune
#   4) Pseudo-label üretimi (Stage-2 ensemble)
#   5) Pseudo-label ile Stage-1'i tekrar (→ yeni Stage-2)
#   6) Tahmin + ensemble + final QWK
#
# Beklenen süre (tahmini): ~18–24 saat GB10 üstünde (bf16, batch=8, accum=2)
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p ../logs

echo ">>> [0] Ortam sağlaması (container içi)"
python -c "import torch, platform, os; \
print('python  :', platform.python_version()); \
print('arch    :', platform.machine()); \
print('torch   :', torch.__version__); \
print('cuda avail:', torch.cuda.is_available()); \
print('cuda ver :', torch.version.cuda); \
print('bf16 ok  :', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False); \
print('gpu     :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); \
print('gpu cap :', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None); \
print('mem GB  :', round(torch.cuda.get_device_properties(0).total_memory/1e9,1) if torch.cuda.is_available() else '-')"

echo ">>> [1] Veri hazırlığı"
python data_prep.py

VARIANTS=(v1_mse_cls_1024 v2_ordinal_mean_1024 v3_mse_attn_1536 v4_smoothl1_mean_1024)

echo ">>> [2] Stage-1 eğitimleri (Persuade 2.0)"
for V in "${VARIANTS[@]}"; do
  python train.py --variant "$V" --stage 1 --all-folds 2>&1 | tee -a "../logs/${V}_stage1.stdout"
done

echo ">>> [3] Stage-2 eğitimleri (Kaggle-Only)"
for V in "${VARIANTS[@]}"; do
  python train.py --variant "$V" --stage 2 --all-folds 2>&1 | tee -a "../logs/${V}_stage2.stdout"
done

echo ">>> [4] Pseudo-label üretimi (ensemble)"
python pseudo_label.py 2>&1 | tee -a ../logs/pseudo_label.stdout

echo ">>> [5] Pseudo-label ile Stage-1 (round 2) + Stage-2 (round 2)"
for V in "${VARIANTS[@]}"; do
  python train.py --variant "$V" --stage 1 --all-folds --pseudo 2>&1 | tee -a "../logs/${V}_stage1_pseudo.stdout"
  python train.py --variant "$V" --stage 2 --all-folds 2>&1 | tee -a "../logs/${V}_stage2_round2.stdout"
done

echo ">>> [6] OOF & test tahminleri"
python predict.py --all-variants 2>&1 | tee -a ../logs/predict.stdout

echo ">>> [7] Ensemble + threshold opt + QWK"
python ensemble.py --mode both 2>&1 | tee -a ../logs/ensemble.stdout

echo ">>> Pipeline tamamlandı. Sonuç: ../models/ensemble_test_result.json"
