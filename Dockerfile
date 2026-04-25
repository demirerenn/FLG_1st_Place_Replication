# =====================================================================
# aes-thesis-trainer  — FLG 1st Place Replikasyonu
# Hedef: ASUS Ascent GX10 (NVIDIA GB10 Grace Blackwell, ARM64, DGX OS)
# =====================================================================
# NVIDIA PyTorch container 25.12-py3:
#   - PyTorch 2.x ARM64 / CUDA 12.6+
#   - FlashAttention, Apex, NCCL, transformers-engine zaten kurulu
#   - Blackwell (sm_100) ve bfloat16 desteği
# =====================================================================
FROM nvcr.io/nvidia/pytorch:25.12-py3

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/.cache/huggingface \
    TRANSFORMERS_CACHE=/workspace/.cache/huggingface/transformers \
    TOKENIZERS_PARALLELISM=false \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace

# NVIDIA image zaten torch barındırdığı için torch'u *yeniden kurmayız*.
# Sadece eksik paketler:
RUN pip install --no-cache-dir \
        "transformers>=4.41,<5" \
        "tokenizers>=0.19" \
        "sentencepiece>=0.1.99" \
        "accelerate>=0.30" \
        "safetensors>=0.4" \
        "scikit-learn>=1.3" \
        "scipy>=1.11" \
        "pandas>=2.0" \
        "numpy>=1.26" \
        "tqdm>=4.66"

# Proje kodu container'a kopyalanmaz; `docker run -v …:/workspace/repo …` ile
# bind-mount edilir. Böylece kod güncellemelerinde imajı yeniden kurmak gerekmez.

# Varsayılan entrypoint: bash (kullanıcı istediği script'i çalıştırır)
CMD ["/bin/bash"]
