#!/usr/bin/env bash
# =====================================================================
# run_docker.sh — GX10 + aes-thesis-trainer:latest için tek-komut runner.
# =====================================================================
# Kullanım:
#   bash run_docker.sh                     # full pipeline (run_all.sh)
#   bash run_docker.sh data                # sadece data_prep.py
#   bash run_docker.sh train v1_mse_cls_1024 1 0
#   bash run_docker.sh bash                # interaktif kabuk
#
# Tam eşdeğeri ham docker run:
# docker run --rm -it \
#   --gpus all --ipc=host --shm-size=64g \
#   -v "$(cd ../ && pwd)":/workspace/Models \
#   -v aes_hf_cache:/workspace/.cache/huggingface \
#   -w /workspace/Models/FLG_1st_Place_Replication/code \
#   -e TOKENIZERS_PARALLELISM=false \
#   -e HF_HOME=/workspace/.cache/huggingface \
#   aes-thesis-trainer:latest \
#   bash run_all.sh
# =====================================================================
set -euo pipefail
cd "$(dirname "$0")"                     # .../FLG_1st_Place_Replication
MODELS_DIR="$(cd .. && pwd)"             # .../AES/Models

IMAGE="aes-thesis-trainer:latest"

# Cache volume'unu garantiye al
docker volume inspect aes_hf_cache >/dev/null 2>&1 || docker volume create aes_hf_cache >/dev/null

COMMON_ARGS=(
  --rm -it
  --gpus all
  --ipc=host
  --shm-size=64g
  -v "${MODELS_DIR}:/workspace/Models"
  -v aes_hf_cache:/workspace/.cache/huggingface
  -w /workspace/Models/FLG_1st_Place_Replication/code
  -e TOKENIZERS_PARALLELISM=false
  -e HF_HOME=/workspace/.cache/huggingface
  -e TRANSFORMERS_CACHE=/workspace/.cache/huggingface/transformers
  -e CUDA_VISIBLE_DEVICES=0
  -e PYTHONUNBUFFERED=1
  "${IMAGE}"
)

MODE="${1:-help}"
case "${MODE}" in
  step)
    # Tek aşamayı kontrollü koşmak için (önerilen): bash run_docker.sh step E0
    NAME="${2:?step adı: 0 | E0 | E1 | E1p | E2 | E3}"
    case "${NAME}" in
      0)    SCRIPT="step_0_verify.sh" ;;
      E0)   SCRIPT="step_E0_baseline.sh" ;;
      E1)   SCRIPT="step_E1_twostaged.sh" ;;
      E1p|E1ʹ) SCRIPT="step_E1p_stage1only.sh" ;;
      E2)   SCRIPT="step_E2_pseudo.sh" ;;
      mini_E3|mini-E3|miniE3) SCRIPT="step_mini_E3.sh" ;;
      E3)   SCRIPT="step_E3_ensemble.sh" ;;
      *)    echo "Bilinmeyen step: ${NAME}"; exit 1 ;;
    esac
    echo "▶ Koşuluyor: ${SCRIPT}"
    docker run "${COMMON_ARGS[@]}" bash "${SCRIPT}"
    ;;
  ablation)
    echo "UYARI: Tek komutta 25-35 saatlik tam koşu başlatılmak üzere."
    read -p "  Emin misin? (yes/no): " ok
    [[ "$ok" != "yes" ]] && { echo "İptal edildi. Adım adım için: $0 step 0"; exit 0; }
    docker run "${COMMON_ARGS[@]}" bash run_ablation.sh
    ;;
  all)
    echo "▶ Full pipeline çalışıyor…"
    docker run "${COMMON_ARGS[@]}" bash run_all.sh
    ;;
  data)
    docker run "${COMMON_ARGS[@]}" python data_prep.py
    ;;
  train)
    VAR="${2:?variant ismi}"
    STG="${3:?stage (1|2)}"
    FLD="${4:-}"
    if [[ -z "${FLD}" ]]; then
      docker run "${COMMON_ARGS[@]}" python train.py --variant "${VAR}" --stage "${STG}" --all-folds
    else
      docker run "${COMMON_ARGS[@]}" python train.py --variant "${VAR}" --stage "${STG}" --fold "${FLD}"
    fi
    ;;
  predict)
    docker run "${COMMON_ARGS[@]}" python predict.py --all-variants
    ;;
  ensemble)
    docker run "${COMMON_ARGS[@]}" python ensemble.py --mode both
    ;;
  pseudo)
    docker run "${COMMON_ARGS[@]}" python pseudo_label.py
    ;;
  stats)
    shift
    docker run "${COMMON_ARGS[@]}" python stats.py "$@"
    ;;
  stats_honest)
    shift
    docker run "${COMMON_ARGS[@]}" python stats_honest.py "$@"
    ;;
  verify)
    # Eleştiri sonrası leak-free test QWK doğrulaması (~10 dk)
    docker run "${COMMON_ARGS[@]}" python verify_critique.py
    ;;
  bash|shell)
    docker run "${COMMON_ARGS[@]}" bash
    ;;
  build)
    docker build -t "${IMAGE}" .
    ;;
  help|*)
    cat <<EOF
FLG Replikasyon — Docker Runner

ÖNERİLEN (adım adım, kontrollü):
  $0 step 0          → GPU + veri doğrulaması         (~10 dk)
  $0 step E0         → Baseline (Stage-2 only)        (~3 saat)
  $0 step E1         → Two-staged (Stage-1 + 2)       (~5 saat)
  $0 step E1p        → Stage-1 only (inference-only)  (~1-2 saat)
  $0 step E2         → +Pseudo-label round-2          (~6 saat)
  $0 step mini_E3    → 2-variant ensemble (v1+v2)    (~13-15 saat)
  $0 step E3         → 4-variant ensemble             (~15 saat)

YARDIMCI:
  $0 data            → sadece data_prep.py
  $0 bash            → interaktif kabuk
  $0 stats ARGS...   → stats.py (örn: stats summary --experiments E0 E1)
  $0 stats_honest ARGS... → stats_honest.py (Kaggle-Only alt OOF, honest metrik)
  $0 build           → image'i yeniden kur

GELİŞMİŞ (dikkat):
  $0 ablation        → tüm adımları tek komutla (25-35 saat) — onaylı
  $0 all             → run_all.sh (ablation değil, tek tam pipeline)
  $0 train V S [F]   → tek varyant/stage (debug)
  $0 predict | ensemble | pseudo
EOF
    [[ "${MODE}" == "help" ]] && exit 0 || exit 1
    ;;
esac
