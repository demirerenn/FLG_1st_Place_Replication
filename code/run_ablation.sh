#!/usr/bin/env bash
# =====================================================================
# run_ablation.sh  —  PROTOKOL BELGESİ (çalıştırılabilir DEĞİL)
# =====================================================================
# Bu dosya, bilimsel ablation protokolünün TEK PARÇA hâlidir.
# Tez raporunda referans (§5 Bilimsel Ablation Protokolü) olarak kullanılır.
# Yanlışlıkla 25-35 saatlik koşuyu başlatmamak için çalıştırılmaz.
# Her aşama için AYRI script'ler hazırlanmıştır:
#
#   step_0_verify.sh          — GPU + veri hazırlığı doğrulaması (≈10 dk)
#   step_E0_baseline.sh       — v1, Stage-2 only              (≈3 saat)
#   step_E1_twostaged.sh      — v1, Stage-1 + Stage-2         (≈5 saat)
#   step_E1p_stage1only.sh    — v1, Stage-1 only (LOO)        (≈3 saat)
#   step_E2_pseudo.sh         — v1, +pseudo round-2           (≈6 saat)
#   step_E3_ensemble.sh       — v2/v3/v4 + ensemble           (≈15 saat)
#
# Her script bittiğinde `stats.py summary` çıktısını yazdırır.
# Sonuca birlikte baktıktan SONRA bir sonrakine karar veririz.
# =====================================================================

echo "Bu dosya bir PROTOKOL BELGESİ'dir. Doğrudan çalıştırılamaz."
echo ""
echo "Aşamaları tek tek koşmak için:"
echo "  bash step_0_verify.sh"
echo "  bash step_E0_baseline.sh      # sonucu incele, karar ver, sonra ↓"
echo "  bash step_E1_twostaged.sh"
echo "  bash step_E1p_stage1only.sh"
echo "  bash step_E2_pseudo.sh"
echo "  bash step_E3_ensemble.sh"
echo ""
echo "Docker üzerinden:"
echo "  bash run_docker.sh step 0"
echo "  bash run_docker.sh step E0"
echo "  bash run_docker.sh step E1"
echo "  ..."
exit 1
