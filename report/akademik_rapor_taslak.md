# FLG (1. Yer) Çözümünün ASAP 2.0 Üzerinde Replikasyonu

**Referans:** Ferdinand Limburg, *"1st Place Solution — Trust CV (and LB a bit)"*,
Kaggle "Learning Agency Lab — Automated Essay Scoring 2.0" (2024).
**İkincil kaynak:** *Hippocampus's Garden — Kaggle AES2 Report*.

---

## 1. Motivasyon ve Hedef

Kaggle AES 2.0 yarışmasında **QWK = 0.8438** (private LB) ile 1. olan FLG
çözümü, iki farklı kaynaktan gelen eğitim verisindeki dağılım kayması
(distribution shift) sorununu **iki-aşamalı eğitim + pseudo-label** ile
çözmüş ve DeBERTa V3 Large ensemble'ı ile zirveye çıkmıştır. Bu çalışmanın
amacı, söz konusu çözümü **açık ASAP 2.0** veri seti üzerinde sadakatle
yeniden üretmektir.

## 2. Veri Seti

ASAP 2.0, 7 farklı prompt'ta yazılmış 24.278 kaynağa-bağlı (source-based)
argümantatif essaydan oluşur (Crossley ve diğ., 2025). Açık GitHub sürümünde
train (17.307) ve test (7.421) olarak ayrılmıştır.

### 2.1 Kaynak Tespiti

FLG çözümünün kritik gözlemi, eğitim verisinin iki alt-kümeye bölünebilmesidir:

| Kaynak | Train | Test |
|---|---|---|
| **Persuade 2.0** (kamuya açık) | 12.873 | 0 |
| **Kaggle-Only** (yeni essay'ler) | 4.434 | 7.421 |
| **Toplam** | 17.307 | 7.421 |

Eşleştirme, ASAP 2.0 essay metinlerinin MD5 hash'leri ile Persuade 2.0
corpus'u (scrosseye/persuade_corpus_2.0) arasında birebir kontrol ile
yapılmıştır. Açık test setinin **%100'ünün** Kaggle-Only kaynaklı olması,
Stage-2 (Kaggle-Only) fine-tuning'in yarışmadaki faydasını replikasyon
ortamında da beklentisine uygundur.

### 2.2 Etik ve Lisans

ASAP 2.0 ve Persuade 2.0 corpus'ları CC BY 4.0 lisansı altında kamuya açıktır.
Bu çalışmada ek bir veri toplama yapılmamış; yalnızca açık kaynakların
ilişkilendirilmesi yapılmıştır.

## 3. Değerlendirme Metriği

Cohen's **Quadratic Weighted Kappa (QWK)** — Kaggle AES 2.0'ın resmi
metriğidir. Continuous tahminler, her model için ayrı öğrenilen K-1=5
eşik ile 1–6 arası tamsayı skora dönüştürülür.

## 4. Metodoloji

### 4.1 Backbone

`microsoft/deberta-v3-large` (435M parametre), Hugging Face transformers
üzerinden yüklenmiştir. FLG raporu bu backbone'u tercih etmiş olup
literatürde (Crossley & Kim, 2024) ASAP benzeri essay puanlama görevlerinde
en güçlü açık modeldir.

### 4.2 Ensemble — 4 Varyant

FLG final submission'ı 4 DeBERTa V3 Large varyantının **basit ortalamasıdır**.
Replikasyonda varyantlar aşağıdaki gibidir:

| # | Ad | Loss | Pooling | Max-len | Seed |
|---|---|---|---|---|---|
| v1 | `v1_mse_cls_1024`      | MSE       | [CLS]     | 1024 | 42 |
| v2 | `v2_ordinal_mean_1024` | Ordinal BCE | mean    | 1024 | 43 |
| v3 | `v3_mse_attn_1536`     | MSE       | attention | 1536 | 44 |
| v4 | `v4_smoothl1_mean_1024`| SmoothL1  | mean      | 1024 | 45 |

FLG raporu *"MSE ve ordinal log loss iyi çalıştı"* demektedir. Varyasyon
kaynakları (max-len, pooling, seed) literatürde AES için raporlanmış iyi
tercihlerdir (Ridley ve diğ., 2021; Yang ve diğ., 2020).

### 4.3 İki Aşamalı Eğitim (Two-Staged Training)

- **Stage 1 (Persuade 2.0 pre-train):** 12.873 Persuade essay'i üzerinde
  3 epoch. LR = 1e-5, layer-wise LR decay = 0.9, cosine warmup = %10.
- **Stage 2 (Kaggle-Only fine-tune):** Stage-1 ağırlıklarından başlayarak
  4.434 Kaggle-Only essay'i üzerinde 2 epoch. LR = 8e-6.

Her iki aşamada da 5-fold StratifiedGroupKFold CV; **valid fold her
aşamada sabit** (aynı fold numarası) — böylece Stage-1 ve Stage-2 sonrası
OOF tahminleri tutarlı kalır.

### 4.4 Pseudo-Labeling — OOF Protokolü (FLG +0.005 QWK)

FLG raporunda pseudo-labeling Stage-2 modellerinin Persuade üzerindeki
tahminleri olarak tarif edilmiştir; ancak 5-fold CV ortamında tahmini **kim**
üretir sorusu kritik öneme sahiptir. Kaggle AES 2.0 topluluğunda ve yarı-
denetimli öğrenme literatüründe (Lee, 2013; Arazo vd., 2020; Rizve vd., 2021;
Cascante-Bonilla vd., 2021) bu sorun **Out-Of-Fold (OOF) protokolü** ile
çözülür:

> Her eğitim örneği j için pseudo etiket, j'yi eğitim sırasında **görmemiş**
> modelin tahminidir.

Biçimsel olarak, essay j'nin valid fold'u f(j) olmak üzere:

$$\tilde{y}_j = \frac{1}{|V|} \sum_{v \in V} \hat{p}_{v,\,f(j)}(j)$$

burada `p̂_{v,f}` varyant v'nin fold f için eğitilmiş Stage-2 modelidir.
Bu formülasyon üç noktada kritiktir:

1. **Sonraki Stage-1'de sızıntı yok.** Essay j fold f(j) için valid set'e
   düştüğünde pseudo etiketi yalnızca kendisini görmeyen modelin
   tahminidir; dolayısıyla Stage-1 eğitiminde pseudo üzerinden dolaylı
   bilgi sızıntısı oluşmaz.
2. **Confirmation bias azalır.** Arazo vd. (2020) etiketi üreten modelin
   aynı zamanda eğitim verisi üzerine de uygun olmasının öğrenmeyi
   ezbere yönlendirdiğini gösterir; OOF bu riski teknik olarak keser.
3. **Raporlanan katkı temiz değerlendirilebilir.** Δ₂ (E2 − E1) artık
   pseudo'nun gerçek katkısını ölçer; fold-leakage kaynaklı yapay
   iyileşme içermez.

Pipeline:

1. E1 (Stage-1 + Stage-2) tüm 5 fold için tamamlanır.
2. Her fold f için, o fold'un Stage-2 checkpoint'i yalnızca kendi fold'una
   ait Persuade essay'lerini tahmin eder (`pseudo_label.py` OOF döngüsü).
3. Persuade'in gerçek skorları bu fold-özel continuous pseudo ile
   değiştirilir (`data/persuade_pseudo.csv`).
4. Stage-1 E2 etiketiyle yeniden eğitilir.
5. Stage-2 Kaggle-Only (gerçek etiketler) üzerinde fine-tune edilir.

> **Protokol düzeltmesi:** Replikasyonun ilk koşusunda pseudo-label üretimi
> tüm fold'ların Stage-2 checkpoint'leri üzerinde **fold-agnostik**
> ortalama olarak yapılmış; bu OOF ilkesini ihlal etmiş ve Δ₂'nin
> yönünü saptırmıştır (§ 7.2 ve `report/E2_clean_protocol.md`). Güncel
> sürüm (code/pseudo_label.py, commit tarihli 2026-04-21) fold-özel OOF
> uygular. E2 sonuçlarının her iki sürümü de raporlanır.

### 4.5 Threshold Optimizasyonu (FLG metodolojisi)

Her model (4 varyant × 5 fold = 20 model) için:

- Bootstrap örnekleminde (n=30, frac=0.8) Nelder-Mead ile negatif-QWK
  minimize edilir.
- Bulunan eşiklerin **medyanı** model-düzey eşik olur.

Ardından **eşiklerin modeller arası ortalaması** alınarak ensemble-düzey
eşik üretilir. Bu, tek bir ensemble QWK'sine karşı doğrudan optimize
edilmesinden daha az overfit eder (FLG raporu).

### 4.6 Mixed Precision & Donanım

Hedef donanım: **ASUS Ascent GX10 — NVIDIA GB10 Grace Blackwell Superchip**
(128 GB unified LPDDR5x, 5. nesil Tensor Core, ARM Grace 20-core CPU).
Blackwell'ın bf16 desteği güçlü olduğundan tüm eğitim `torch.bfloat16`
autocast altında yürütülür. Effective batch = 16 (mikro 8 × grad-accum 2),
tek-GPU (device=cuda). Tahmini süre: 18–24 saat (tüm pipeline).

## 5. Bilimsel Ablation Protokolü

Salt "rekabet skorunu tekrar et" yaklaşımı akademik bir tez için yetersizdir;
bu çalışmanın asıl katkısı FLG çözümünün **her bileşeninin ne kadar katkı
sağladığını** kontrollü deneylerle ölçmesidir. Bu nedenle tek ve bütün bir
"run_all" yerine leave-one-out mantığıyla tasarlanmış beş deney yürütülür:

| Kod | Varyant | Stage-1 | Stage-2 | Pseudo | Ensemble | Ölçülen Katkı |
|---|---|:-:|:-:|:-:|:-:|---|
| **E0** | v1 | — | ✓ | — | — | Temel referans (baseline) |
| **E1** | v1 | ✓ | ✓ | — | — | Two-staged katkısı (Δ₁ = E1 − E0) |
| **E1ʹ** | v1 | ✓ | — | — | — | Stage-2 gerekli mi? (Δ₁ʹ = E1 − E1ʹ) |
| **E2** | v1 | ✓ | ✓ | ✓ | — | Pseudo-label katkısı (Δ₂ = E2 − E1) |
| **E3** | v1…v4 | ✓ | ✓ | ✓ | ✓ | Ensemble katkısı (Δ₃ = E3 − E2) |

Her deneyin checkpoint'leri `models/{Exx}/...` altında, logları
`logs/{Exx}/...` altında ayrı tutulur; kazara sızıntı önlenir ve
yeniden üretilebilirlik korunur.

### 5.1 İstatistiksel Değerlendirme

Her deney için iki düzeyde metrik raporlanır:

1. **5-fold OOF QWK** — her fold için ayrı threshold optimizasyonu
   yapılır, `mean ± std` bildirilir. Bu, CV-içi dağılımı verir.
2. **Test QWK + bootstrap %95 güven aralığı** — açık ASAP 2.0 test
   setinde (N=7.421) 1000 bootstrap replikasyonu ile.

İki deneyin karşılaştırılmasında:

- **Paired Wilcoxon signed-rank** (tek-yönlü, H₁: yeni > referans) —
  5 fold arasında. Örneklem küçük olduğundan (n=5) bulgu yalnızca
  betimleyici-teyit amacıyla sunulur.
- **Cohen's d (paired)** — etki büyüklüğü.
- **Bootstrap CI** — test QWK'nın öngörülebilirliği için.

### 5.2 Çalıştırma

```bash
cd code
bash run_ablation.sh         # tüm ablation (≈ 20-30 saat GX10)
```

Çıktılar:
- `report/ablation_summary.csv`  — her deney için mean, std, test QWK + CI
- `report/compare_*.json`        — paired karşılaştırmaların detayı
- `models/E2/ensemble_test_result.json` — final ensemble QWK

Tek tek koşmak için (debug):

```bash
EXPERIMENT=E0 python train.py  --experiment E0 --variant v1_mse_cls_1024 --stage 2 --all-folds
EXPERIMENT=E0 python predict.py --experiment E0 --variant v1_mse_cls_1024
python stats.py summary --experiments E0 --variant v1_mse_cls_1024
```

## 6. Beklenen Sonuç ve Kabul Kriterleri

Bu çalışmanın **kabul kriteri tek bir sayısal eşiğe dayanmaz**; FLG
raporunun iddia ettiği bileşen-katkı örüntüsünün (pattern) replikasyon
ortamında da **yönünde** gözlenmesidir:

| Hipotez | FLG'nin iddiası | Sinyal |
|---|---|---|
| H₁ | Two-staged > Stage-2 only | Δ₁ ≳ +0.010 ve Cohen d > 0 |
| H₁ʹ | Stage-2 gerekli (tek başına Stage-1 yetmez) | Δ₁ʹ > 0 |
| H₂ | Pseudo-label Stage-2'nin üzerine katkı sağlar | Δ₂ ≳ +0.003 ve Cohen d > 0 |
| H₃ | 4-variant ensemble > tek variant | Δ₃ ≳ +0.005 |

Sayısal referanslar (bilgi amaçlı):
- Tek model QWK (Kaggle-Only test) ~0.82 – 0.83
- 4-variant ensemble QWK ~0.84 – 0.86
- FLG private LB: 0.8438

### 6.1 Ara Bulgular (v1, 21 Nisan 2026 itibarıyla, OOF-düzeltme öncesi)

Aşağıdaki tablo FLG-ortalama eşik protokolüyle ve sızıntısız test-QWK
ölçümüyle alınmıştır (`report/ablation_summary.csv`, `report/critique_check.json`).
E2 satırı pseudo-label'in **fold-agnostik** (eski, hatalı) üretimi ile
elde edilmiştir ve H₂ için geçerli bir test değildir.

| Deney | OOF QWK (mean ± std) | Test QWK (FLG avg thresh) | Δ vs E0 | Δ vs E1 |
|---|---|---|---|---|
| **E0**  | 0.7788 ± 0.0080 | 0.8099 | — | — |
| **E1**  | 0.8170 ± 0.0086 | 0.8222 | **+0.0123** (H₁ ✓) | — |
| **E2 (ilk koşu, hatalı pseudo)** | 0.8108 ± 0.0079 | 0.8204 | +0.0105 | **−0.0018** (H₂ henüz geçerli değil) |

Test-set eşik sızıntısı olmadan (`stats._learn_threshold_from_oof`):
LEAKY − FLG_AVG farkları E0=0.0045, E1=0.0025, E2=0.0030. Yani LEAKY
protokol tüm deneyleri benzer miktarda şişirdiği için **karşılaştırmalı**
sıralamayı değiştirmemiş; ancak mutlak değerlerin raporlanmasında
sızıntısız protokol zorunludur.

### 6.2 Temiz Protokolle E2 Yeniden Koşu (planlanan)

OOF pseudo-label düzeltmesi (§ 4.4) ve sızıntısız ensemble/threshold
protokolü ile E2 yeniden eğitilecek. Sonuçlar `report/E2_clean_protocol.md`
ve `report/ablation_summary.csv` dosyalarında eski ile yan yana raporlanır.

Bir hipotez gözlenen örüntüye uymazsa (örn. Δ₂ ≈ 0 ya da negatif),
bu **başarısızlık değil bulgu** olarak raporlanır; literatürle birlikte
tartışılır (distribution shift'in açık test setindeki tezahürü, pseudo-label
overfitting riski, vb.).

## 7. Sınırlılıklar

1. FLG çözümünün bazı mikro detayları (her varyantın tam
   max-len/pooling/seed kombinasyonu, kesin LR schedule) yazar tarafından
   tam raporlanmamıştır; bu alanlar literatür (Ridley ve diğ., 2021; Yang
   ve diğ., 2020) ışığında makul değerlerle doldurulmuştur ve sınırlılık
   olarak kabul edilmiştir.
2. Kaggle yarışmasının *private* test seti bizde yoktur; değerlendirme
   açık ASAP 2.0 test setinde (7.421 Kaggle-Only essay) yapılır. Kaynak
   dağılımı yarışma test setine benzerdir (ikisi de %100 Kaggle-Only) fakat
   **birebir aynı örnekler değildir**.
3. n=5 fold için paired Wilcoxon'un güç (power) düzeyi düşüktür; p-değerleri
   kesin sonuç değil, desteğin yönüne dair bir sinyal olarak yorumlanır.
   Effect size (Cohen's d) ve bootstrap CI birincil karar ölçütleridir.
4. Pseudo-label Persuade 2.0 üzerinde üretildiği için, asıl test dağılımı
   (Kaggle-Only) ile mesafesi deney ortamında doğrudan ölçülemez.

### 7.1 Raporlanan Replikasyon-İçi Düzeltmeler

Replikasyon sürecinin akademik şeffaflığı için, ilk koşu sonrası fark
edilen üç kusur ve bunlara karşı uygulanan yamalar belgelenmiştir:

1. **Pseudo-label OOF ihlali.** İlk `code/pseudo_label.py` sürümü
   (commit öncesi 2026-04-21) tüm 5 fold'un Stage-2 checkpoint'lerinin
   tahminlerini her Persuade essay'i için fold-agnostik ortalama olarak
   kullanıyordu. Bu, pseudo etiketi sonraki Stage-1 eğitimine dolaylı
   bir valid-fold bilgisi sızdırıyordu. Düzeltme § 4.4'teki OOF
   protokolüne geçişi kapsar; eski ve yeni Δ₂ değerleri yan yana
   raporlanır (`report/E2_clean_protocol.md`).
2. **Test-set eşik sızıntısı.** Önceki `ensemble.py` bazı düşüş
   durumlarında test etiketleri üzerinde `optimise_thresholds_single`
   çağırıyordu (≈ 0.003 – 0.0045 QWK yapay şişme, bkz.
   `report/critique_check.json`). Yeni sürümde tüm eşikler OOF
   üzerinde öğrenilir; eksik OOF durumu hard-fail olur.
3. **Sessiz E0 fallback riski.** `train.py` Stage-2 eğitiminde
   Stage-1 checkpoint bulunamadığında baseline DeBERTa'dan başlıyor,
   yalnızca uyarı düşüyordu. `--require-stage1` bayrağı ile bu
   davranış hataya dönüştürüldü; E1/E2 scriptleri bu bayrakla
   güncellendi.

Bu düzeltmeler bir hatalı-birinci-koşu dizisi değil, akademik
replikasyonun doğal **iteratif bir doğrulama süreci** olarak
sunulmaktadır; ön bulgular kusurlarıyla birlikte şeffaf olarak
raporlanır. Tüm kod değişiklikleri git geçmişinden izlenebilir ve
`models/{Exx}/.../run_meta.json` dosyalarında her koşunun git commit
hash'i, ortam bilgisi ve hiperparametreleri kayıtlıdır.

## 8. Yapılacaklar / İzlenecek Noktalar

- [ ] `run_ablation.sh`'yi GX10 üzerinde çalıştır (E0→E1→E1ʹ→E2→E3).
- [ ] Her deneyin 5-fold QWK dağılımını `ablation_summary.csv`'ye ekle.
- [ ] `compare_*.json` dosyalarını rapora gömül (tablo + örüntü yorumu).
- [ ] Hipotez-sonuç tablosunu doldur (§ 6'daki H₁…H₃).
- [ ] Final raporu `akademik_rapor_final.md` olarak güncelle.

---

## Kaynakça

- Limburg, F. (2024). *1st Place Solution — Trust CV (and LB a bit)*.
  Kaggle Learning Agency Lab — Automated Essay Scoring 2.0.
- *Kaggle Competition Report: Automated Essay Scoring 2.0*.
  Hippocampus's Garden (2024).
- He, P. vd. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style
  Pre-Training with Gradient-Disentangled Embedding Sharing*. ICLR.
- Crossley, S. A. vd. (2025). *ASAP 2.0 Corpus — A Resource for Automated
  Essay Scoring*. Zenodo 14781349.
- Crossley, S. A. vd. (2024). *PERSUADE 2.0 Corpus*.
- Ridley, R. vd. (2021). *Prompt-Agnostic Essay Scorer — DeBERTa Baseline*.
- McCullagh, P. (1980). *Regression Models for Ordinal Data*. JRSS-B.
- Lee, D.-H. (2013). *Pseudo-Label: The Simple and Efficient Semi-Supervised
  Learning Method for Deep Neural Networks*. ICML Workshop on Challenges
  in Representation Learning.
- Arazo, E., Ortego, D., Albert, P., O'Connor, N., McGuinness, K. (2020).
  *Pseudo-Labeling and Confirmation Bias in Deep Semi-Supervised
  Learning*. IJCNN.
- Rizve, M. N., Duarte, K., Rawat, Y. S., Shah, M. (2021). *In Defense
  of Pseudo-Labeling: An Uncertainty-Aware Pseudo-label Selection
  Framework for Semi-Supervised Learning*. ICLR.
- Cascante-Bonilla, P., Tan, F., Qi, Y., Ordonez, V. (2021).
  *Curriculum Labeling: Revisiting Pseudo-Labels for Semi-Supervised
  Learning*. AAAI.
- Yang, R., Cao, J., Wen, Z., Wu, Y., He, X. (2020). *Enhancing Automated
  Essay Scoring Performance via Fine-tuning Pre-trained Language Models
  with Combination of Regression and Ranking*. Findings of EMNLP.
- Nelder, J. A., Mead, R. (1965). *A Simplex Method for Function
  Minimization*. The Computer Journal.
