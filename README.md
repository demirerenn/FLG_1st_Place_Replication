# FLG (1. Yer) Çözümünün ASAP 2.0 Üzerinde Bileşen-Bazlı Replikasyonu

**Component-wise replication of the FLG (1st place) solution on ASAP 2.0**

> Bu repo, Kaggle *Learning Agency Lab — Automated Essay Scoring 2.0*
> yarışmasının birinci yer çözümünü (Limburg, 2024 — FLG) açık ASAP 2.0
> veri seti üzerinde bileşen-bazında yeniden üretmekte ve her mimari
> kararın izole katkısını **kontrollü ablation deneyleri** ve **formel
> istatistiksel testler** ile ölçmektedir. Tam akademik rapor için
> [`report/akademik_rapor_final.md`](report/akademik_rapor_final.md)
> dosyasına bakınız.

[![Python](https://img.shields.io/badge/python-3.10-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-bf16-ee4c2c)](https://pytorch.org/)
[![DeBERTa V3](https://img.shields.io/badge/backbone-DeBERTa--v3--large-1f6feb)](https://huggingface.co/microsoft/deberta-v3-large)
[![License](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey)](#lisans)

---

## Öz

Çalışma, FLG çözümünün üç temel bileşenini — *iki-aşamalı eğitim*,
*pseudo-label* ve *4-variant ensemble* — açık ASAP 2.0 veri seti
üzerinde sistematik olarak test eder. Beş ablation koşusu (E0, E1, E1ʹ,
E2, mini-E3) DeBERTa V3 Large backbone'u ile, 5-fold StratifiedGroupKFold
protokolü altında yürütülmüştür. Karşılaştırmalar **honest OOF QWK**
(yalnız Kaggle-Only alt kümesi) ve **test QWK** (1000 bootstrap %95 CI)
metrikleri üzerinden Wilcoxon signed-rank ve paired Cohen's d ile
yapılmıştır. Çalışmanın metodolojik katkısı, transfer-learning
ablation'larında kaynak-karışım OOF metriğinin **validation seçilim
biası** ile sistematik şekilde şişebildiğinin ampirik gösterimi (E1ʹ
için +0.069 QWK) ve **honest OOF protokolünün** bir düzeltme önerisi
olarak sunulmasıdır.

## Abstract

This repository accompanies a component-wise replication of the FLG
(1st place) solution of the Kaggle ASAP 2.0 competition. Five ablation
runs measure the isolated contribution of each architectural component
through formal statistical testing on the open ASAP 2.0 dataset
(17,307 train + 7,421 test). Findings include strong support for
two-stage fine-tuning, inconclusive evidence for pseudo-labeling, and
no measurable gain from a 2-variant ensemble. The work additionally
documents a selection-bias inflation in mixed-source OOF metrics and
proposes an *honest OOF* correction.

---

## 1. Ana Bulgular

| Hipotez | Bileşen | Δ Honest OOF | Δ Test QWK | Wilcoxon p | Cohen d | Karar |
|---|---|---|---|---|---|---|
| **H₁** | Stage-1 Persuade ön-eğitim (E1 − E0) | +0.0107 | +0.0123 | < 0.05 | büyük (+) | **Kabul** |
| **H₁ᵦ** | Stage-2 Kaggle-Only ince-ayar (E1 − E1ʹ) | +0.0364 | +0.0248 | **0.031** | **+2.48** | **Güçlü Kabul** |
| **H₂** | Pseudo-label (E2 − E1) | +0.0046 | −0.0030 | ≈ 0.5 | küçük | Belirsiz |
| **H₃ₘ** | 2-variant mini-ensemble | — | −0.0005 | — | gürültü içinde | Desteklenmedi |

Tek-varyant (v1) test QWK = **0.8222**, mini-ensemble (v1+v2) test
QWK = **0.8210**; FLG referans değeri (private LB) 0.8438. Aradaki
~0.022 QWK farkın bir bölümü 4-variant tam ensemble'ın test edilmemesinden
(maliyet kısıtı), bir bölümü ise private LB ↔ açık test dağılım
farkından kaynaklanır.

> **Kritik gözlem:** Yalnız Stage-1 ön-eğitimli bir model (E1ʹ),
> Kaggle dağılımına Stage-2-only baseline'dan (E0) bile *daha kötü*
> genelliyor (test QWK 0.7974 < 0.8099). Stage-1'i Stage-2 olmadan
> kullanmak net olarak zararlıdır; iki aşama da gereklidir.

## 2. Veri Seti

ASAP 2.0 (Crossley vd., 2025), yedi prompt'ta yazılmış 24.728
argümantatif essay içerir. Replikasyonun kritik gözlemi, train
verisinin iki kaynağa ayrılabilmesidir:

| Kaynak | Train | Test |
|---|---:|---:|
| Persuade 2.0 (kamuya açık) | 12.873 | 0 |
| Kaggle-Only (yeni essay'ler) | 4.434 | 7.421 |
| **Toplam** | **17.307** | **7.421** |

Eşleştirme MD5 hash karşılaştırmasıyla yapılmıştır. Test setinin %100'ü
Kaggle-Only kaynaklı olduğu için her modelin test QWK değeri yalnız
bu dağılımı yansıtır. Lisans: CC BY 4.0.

## 3. Metodolojik Özet

- **Backbone:** `microsoft/deberta-v3-large` (435M parametre).
- **Varyantlar:** v1 (MSE + CLS pooling, max_len=1024) — birincil;
  v2 (Ordinal BCE + mean pooling, max_len=1024) — mini-ensemble.
- **CV protokolü:** 5-fold StratifiedGroupKFold, gruplama anahtarı
  `prompt_name`. Fold ataması iki aşama arasında sabit.
- **Stage-1 (Persuade pre-train):** 3 epoch, LR 1e-5, layer-wise
  LR decay 0.9, cosine warmup %10.
- **Stage-2 (Kaggle-Only fine-tune):** 2 epoch, LR 8e-6.
- **Pseudo-label:** Fold-özel OOF formülasyonu (§3.4 raporda).
  Confirmation bias'a karşı her essay kendi fold'unun Stage-2
  modelinden etiket alır.
- **Threshold optimizasyonu:** Bootstrap (n=30, frac=0.8) +
  Nelder-Mead, K−1=5 eşik. Test etiketleri **asla** kullanılmaz.
- **Karar metrikleri:** Honest OOF QWK (yalnız Kaggle-Only) ve test
  QWK (1000 bootstrap %95 CI). Toplam OOF arşiv amaçlıdır.
- **İstatistik:** Wilcoxon signed-rank (n=5 fold), paired Cohen's d.
  H kabulü için iki koşulun da sağlanması gerekir: (a) OOF ve test
  QWK aynı yönde anlamlı; (b) |d| ≥ 0.5.

## 4. Honest OOF Protokolü — Bu Çalışmanın Metodolojik Katkısı

Train iki kaynaktan geldiği için 5-fold CV her iki kaynağı birlikte
fold'lar. Stage-1'in Persuade fold-f'yi **kendi validation seti**
olarak kullanması (best-epoch seçimi buna göre) bu alt kümedeki OOF
QWK'yı sistematik olarak şişirir. E1ʹ ablation'ında bu şişme **+0.069
QWK** ile sayısal olarak tespit edilmiştir (Persuade alt OOF = 0.8434
vs Kaggle-Only alt OOF = 0.7744).

Çözüm: hipotez kararları daima honest OOF (= yalnız Kaggle-Only alt
küme; test ile aynı dağılım) üstünden verilir. Implementasyon:
[`code/stats_honest.py`](code/stats_honest.py). Detaylı analiz:
[`report/E1p_findings.md`](report/E1p_findings.md).

## 5. Repo Yapısı

```
FLG_1st_Place_Replication/
├── README.md                        — Bu dosya
├── Dockerfile                       — aes-thesis-trainer:latest tarifi
├── docker-compose.yml               — Compose alternatifi
├── run_docker.sh                    — Tek-komut Docker entrypoint
├── .dockerignore / .gitignore       — Build & VCS dışlama listeleri
├── code/                            — Tüm Python ve shell altyapısı
│   ├── config.py                    — Tek-merkez konfigürasyon
│   ├── data_prep.py                 — Persuade vs Kaggle-Only ayrımı + foldlar
│   ├── dataset.py                   — PyTorch Dataset
│   ├── model.py                     — DeBERTa regressor (MSE & ordinal)
│   ├── metrics.py                   — QWK + Nelder-Mead threshold opt
│   ├── train.py                     — İki-aşamalı eğitim döngüsü
│   ├── pseudo_label.py              — Fold-özel OOF pseudo-label
│   ├── predict.py / predict_stage1_only.py
│   ├── ensemble.py                  — Çok-varyant birleştirici
│   ├── stats.py                     — Klasik OOF + paired Wilcoxon + d + bootstrap
│   ├── stats_honest.py              — Honest OOF analizi (bu çalışmanın katkısı)
│   ├── verify_critique.py           — Self-kritik doğrulama
│   ├── step_*.sh                    — Her ablation adımı için tek-komut script
│   ├── run_all.sh / run_ablation.sh
│   └── requirements.txt
└── report/
    ├── akademik_rapor_final.md      — Tam akademik rapor (Türkçe + EN abs.)
    ├── E1p_findings.md              — E1ʹ paradoksunun analizi
    ├── E2_clean_protocol.md         — Pseudo-label OOF düzeltme kaydı
    ├── ablation_honest_oof.csv      — Tüm deneylerin kaynak-bazlı OOF kırılımı
    ├── ablation_summary.csv         — Test QWK + bootstrap CI özeti
    └── compare_*_vs_*.json          — İkili karşılaştırma detayları
```

> **Not:** `models/`, `data/` ve `logs/` klasörleri büyük ikili
> dosyalar (~60 GB checkpoint, ~65 MB CSV) içerdiğinden git'lenmez.
> Tüm türetilmiş artefaktlar `code/data_prep.py` ve `code/step_*.sh`
> ile ham ASAP 2.0 + Persuade 2.0 corpus'larından yeniden üretilebilir.

## 6. Replikasyon Talimatları

### 6.1 Donanım

Tüm eğitim ASUS Ascent GX10 (NVIDIA GB10 Grace Blackwell Superchip,
128 GB unified LPDDR5x, ARM Grace 20-core, DGX OS) üzerinde, tek-GPU,
`torch.bfloat16` autocast altında, effective batch = 16 (mikro 8 ×
gradient accumulation 2) ile yürütülmüştür.

### 6.2 Docker İmajının Hazırlanması

```bash
docker build -t aes-thesis-trainer:latest .
```

### 6.3 Kontrollü Ablation — Adım-adım (önerilen)

Her adımdan sonra karar kapısı (≥ eşik QWK, std bandı) kontrol edilir.

```bash
bash run_docker.sh step 0          # GPU + veri doğrulama         (~10 dk)
bash run_docker.sh step E0         # Baseline (Stage-2 only)      (~3 saat)
bash run_docker.sh step E1         # İki-aşamalı                  (~22 saat)
bash run_docker.sh step E1p        # Stage-1 only inference       (~2 saat)
bash run_docker.sh step E2         # +Pseudo-label round-2        (~18 saat)
bash run_docker.sh step E3         # 4-variant ensemble (opsiyonel, ~90-100 saat)
```

### 6.4 Tek-komut Tam Pipeline

```bash
bash run_docker.sh ablation        # ~25-35 saat — onay sorar
```

### 6.5 Ham `docker run` Eşdeğeri

```bash
docker run --rm -it \
  --gpus all --ipc=host --shm-size=64g \
  -v "$(pwd)/..":/workspace/Models \
  -v aes_hf_cache:/workspace/.cache/huggingface \
  -w /workspace/Models/FLG_1st_Place_Replication/code \
  -e TOKENIZERS_PARALLELISM=false \
  aes-thesis-trainer:latest \
  bash run_all.sh
```

## 7. Çıktı Dosyaları

| Tür | Konum | İçerik |
|---|---|---|
| Tam rapor | `report/akademik_rapor_final.md` | Tez sürümü akademik rapor |
| Honest OOF | `report/ablation_honest_oof.csv` | Kaynak-bazlı OOF QWK kırılımı |
| Test QWK | `report/ablation_summary.csv` | Test QWK + bootstrap CI |
| İkili kıyas | `report/compare_*_vs_*.json` | Δ, Wilcoxon p, Cohen d |
| Checkpoint | `models/{Exx}/.../` | Stage-1/Stage-2 ağırlıkları |
| Tahminler | `models/{Exx}/.../oof.npy, test_pred.npy` | Fold-bazlı çıktılar |
| Meta | `models/{Exx}/.../run_meta.json` | Hiperparametre + ortam |
| Loglar | `logs/{Exx}/...` | Per-fold eğitim/çıkarsama logları |

## 8. Sınırlılıklar

1. **FLG çözümünün tam detayları eksik;** her varyantın max_len /
   pooling / seed kombinasyonu literatür referanslarıyla (Ridley vd.,
   2021; Yang vd., 2020) makul değerlerle doldurulmuştur.
2. **Kaggle private test seti açık değildir;** değerlendirme açık ASAP
   2.0 test setinde (7.421 Kaggle-Only essay) yapılır.
3. **5-fold Wilcoxon güç düşüklüğü;** p-değerleri kesin sonuç değil,
   destek yönüne dair sinyaldir. Effect size ve bootstrap CI birincil
   karar ölçütleridir.
4. **4-variant tam ensemble (H₃) test edilmedi;** ~90–100 saat GPU
   maliyeti ve mini-E3'ün negatif sinyali nedeniyle gelecek çalışmaya
   bırakılmıştır (§9 raporda).

## 9. Atıf

Bu repoyu veya çalışmasını referans verirken aşağıdaki biçimi
kullanabilirsiniz:

```bibtex
@misc{demir2026flg_asap2_replication,
  author       = {Eren Demir},
  title        = {FLG (1st Place) Solution — Component-wise Replication
                  on ASAP 2.0},
  year         = {2026},
  howpublished = {Akademik replikasyon raporu},
  note         = {report/akademik_rapor_final.md}
}
```

Birincil referans:

> Limburg, F. (2024). *1st Place Solution — Trust CV (and LB a bit)*.
> Kaggle Learning Agency Lab — Automated Essay Scoring 2.0.

Tam kaynakça için raporun §Kaynakça bölümüne bakınız.

## 10. Lisans

- **Kod:** MIT lisansı altında (aksi belirtilmedikçe).
- **ASAP 2.0 ve Persuade 2.0 corpus'ları:** CC BY 4.0
  (Crossley vd., 2024, 2025). Bu çalışma yalnız açık kaynakların
  ilişkilendirilmesini yapar; ek veri toplanmamıştır.
- **Akademik rapor (`report/`):** CC BY 4.0.

## 11. İletişim

Yöntemsel sorular ve replikasyon sorunları için issue açabilirsiniz.
Pseudo-label, honest OOF ve ensemble diversity üzerine ileri
tartışmalar için raporun §7 (Tartışma) ve §9 (Gelecek Çalışmalar)
bölümleri başlangıç noktasıdır.
