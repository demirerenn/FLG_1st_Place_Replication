# FLG (1. Yer) Çözümünün ASAP 2.0 Üzerinde Bileşen-Bazlı Replikasyonu

**Referanslar:**
Limburg, F. (2024). *1st Place Solution — Trust CV (and LB a bit)*,
Kaggle Learning Agency Lab — Automated Essay Scoring 2.0.

**Yazar:** Eren Demir · **Tarih:** Nisan 2026 · **Sürüm:** Final
**İlgili belgeler:** `E1p_findings.md`, `E2_clean_protocol.md`,
`ablation_honest_oof.csv`, `compare_honest_E1p_vs_E1.json`.

---

## Öz

Bu çalışma, Kaggle "Learning Agency Lab — Automated Essay Scoring 2.0"
yarışmasının 1. yer çözümünü (Limburg, 2024 — FLG) **bileşen-bazında**
yeniden üretmeyi ve her bileşenin katkısını kontrollü ablation
deneyleriyle istatistiksel olarak ölçmeyi amaçlamaktadır. ASAP 2.0 açık
veri seti (17.307 train + 7.421 test) üzerinde DeBERTa V3 Large
mimarisi kullanılarak beş ablation koşusu gerçekleştirilmiştir: baseline
(E0), two-staged eğitim (E1), Stage-1-only ablation (E1ʹ), two-staged +
OOF pseudo-label (E2) ve 2-variant mini-ensemble. Honest OOF metriği
(yalnız Kaggle-Only alt kümesi) ve test QWK (1000 bootstrap güven
aralığı) ile karşılaştırmalar yapılmıştır. Bulgular: (i) Stage-1
Persuade ön-eğitiminin izole katkısı Δ₁ = +0.011 honest OOF, +0.012
test QWK (H₁ kabul); (ii) Stage-2 Kaggle-Only ince-ayarının izole
katkısı Δ₁ᵦ = +0.036 honest OOF, +0.025 test QWK, Wilcoxon p = 0.031,
Cohen d = +2.48 (H₁ᵦ güçlü kabul); (iii) pseudo-label'ın ek katkısı
Δ₂ ≈ 0 ± 0.005 QWK (H₂ belirsiz); (iv) 2-variant ensemble'ın katkısı
Δ₃ₘ = −0.0005 test QWK (H₃ₘ desteklenmedi). Ek olarak, iki-aşamalı
eğitim ablation'larında **kaynak-karışım OOF metriğinin seçilim biası
ile sistematik şekilde şişebildiği** (E1ʹ için +0.069 QWK) ampirik olarak
gösterilmiş ve honest-OOF metodolojik düzeltmesi önerilmiştir.

**Anahtar kelimeler:** otomatik essay puanlama, ASAP 2.0, DeBERTa V3,
ablation analizi, iki-aşamalı eğitim, pseudo-label, ensemble, QWK,
validation seçilim biası.

## Abstract

This study presents a **component-wise replication** of the 1st-place
solution (Limburg, 2024 — FLG) of the Kaggle "Learning Agency Lab —
Automated Essay Scoring 2.0" competition, measuring the isolated
contribution of each architectural component through controlled
ablation experiments with formal statistical testing. Using the open
ASAP 2.0 dataset (17,307 train + 7,421 test) with DeBERTa V3 Large
backbone, five ablation runs were executed: baseline (E0), two-staged
training (E1), Stage-1-only ablation (E1ʹ), two-staged + OOF pseudo-
label (E2), and a 2-variant mini-ensemble. Comparisons use honest OOF
(Kaggle-Only subset) and test QWK with 1000-bootstrap 95% CIs. Findings:
(i) Stage-1 Persuade pre-training contributes Δ₁ = +0.011 honest OOF,
+0.012 test QWK (H₁ supported); (ii) Stage-2 Kaggle-Only fine-tuning
contributes Δ₁ᵦ = +0.036 honest OOF, +0.025 test QWK, Wilcoxon p =
0.031, Cohen d = +2.48 (H₁ᵦ strongly supported); (iii) pseudo-label
contribution Δ₂ ≈ 0 ± 0.005 QWK (H₂ inconclusive); (iv) 2-variant
ensemble contribution Δ₃ₘ = −0.0005 test QWK (H₃ₘ not supported).
Furthermore, the **mixed-source OOF metric is shown to systematically
inflate through selection bias** in two-stage training ablations (+0.069
QWK inflation observed in E1ʹ), motivating a methodological correction
toward source-restricted honest OOF metrics.

**Keywords:** automated essay scoring, ASAP 2.0, DeBERTa V3,
ablation analysis, two-staged training, pseudo-label, ensemble, QWK,
validation selection bias.

---

## 1. Giriş

Otomatik essay puanlama (AES), büyük dil modellerinin eğitim-
değerlendirme süreçlerindeki en olgun uygulama alanlarından biridir.
Kaggle'ın 2024'te düzenlediği "Learning Agency Lab — Automated Essay
Scoring 2.0" yarışmasında birinci olan Limburg'un (2024; bundan sonra
"FLG") çözümü, iki-aşamalı eğitim, pseudo-label ve 4-variant ensemble
kombinasyonunu DeBERTa V3 Large backbone'u ile birleştirerek QWK
0.8438 private LB skoruna ulaşmıştır. FLG'nin özgün yarışma raporu, bu
üç bileşenin ensemble'a yaklaşık +0.015, +0.005 ve +0.005–+0.010 QWK
katkı yaptığını belirtmektedir. Ancak bu rakamlar yarışma-içi
raporlardır; bileşenlerin **izole istatistiksel katkıları** ve
**açık-kaynaklı ASAP 2.0 veri setindeki davranışları** sistematik olarak
analiz edilmemiştir.

Bu çalışmanın amacı FLG çözümünün tam skorunu yeniden üretmek değil;
her mimari bileşenin katkısını **kontrollü ablation'larla ve formel
istatistiksel testlerle** ölçmektir. Bu yaklaşım, katkıları literatür
tartışmasına açar, gelecekteki çalışmalar için her bileşenin maliyet-
fayda dengesini netleştirir ve transfer-learning ablation
metodolojisinde ortaya çıkan ince bir sorunu (§3.5) gün yüzüne çıkarır.

Tez üç katkı hedefler: (1) FLG çözümünün bileşenlerinin ASAP 2.0 açık
setindeki davranışlarının bilimsel karakterizasyonu; (2) transfer-
learning ablation metrikleri için **honest OOF protokolünün** öneri
olarak sunulması; (3) replikasyon sürecinin akademik şeffaflıkla
belgelenmesi.

## 2. Veri Seti

ASAP 2.0 (Crossley vd., 2025) yedi farklı prompt'ta yazılmış 24.728
argümantatif essay içeren bir corpus'tur. Açık GitHub sürümünde train
(17.307) ve test (7.421) olarak ayrılmıştır. Replikasyonun kritik
gözlemi, train verisinin iki alt-kümeye bölünebilmesidir:

| Kaynak | Train | Test |
|---|---|---|
| Persuade 2.0 (kamuya açık) | 12.873 | 0 |
| Kaggle-Only (yeni essay'ler) | 4.434 | 7.421 |
| **Toplam** | **17.307** | **7.421** |

Eşleştirme, essay metinlerinin MD5 hash'leri ile Persuade 2.0 corpus'u
(scrosseye/persuade_corpus_2.0) arasında birebir karşılaştırmayla
yapılmıştır. Test setinin %100'ü Kaggle-Only kaynaklı olduğundan, her
modelin test QWK değeri yalnız Kaggle dağılımını yansıtır.

**Etik ve lisans:** ASAP 2.0 ve Persuade 2.0 corpus'ları CC BY 4.0
lisansı altında kamuya açıktır. Çalışmada ek veri toplanmamış, yalnız
açık kaynakların ilişkilendirilmesi yapılmıştır.

## 3. Metodoloji

### 3.1 Değerlendirme Metriği — Quadratic Weighted Kappa

Cohen's Quadratic Weighted Kappa (QWK), Kaggle AES 2.0 yarışmasının
resmi metriğidir. Continuous tahminler, Nelder-Mead ile öğrenilen
K−1=5 eşik ile 1–6 arası tamsayı skora dönüştürülür; ardından
yargıçlar-arası uyum ölçütü olarak yorumlanır. QWK ∈ [−1, 1], değer
yükseldikçe uyum artar.

### 3.2 Backbone ve Varyantlar

`microsoft/deberta-v3-large` (He vd., 2023; 435M parametre) Hugging
Face transformers üzerinden yüklenir. FLG'nin raporunda belirtilen
4 varyant replikasyonun hedefidir; ancak maliyet kısıtları nedeniyle
bu çalışma birincil varyant olarak v1 (MSE loss + CLS pooling +
max_len=1024) üzerinden hipotez testlerini yürütür; mini-ensemble
amacıyla ikinci bir varyant (v2: ordinal BCE + mean pooling + aynı
max_len) eğitilir (§6.5).

| Varyant | Loss | Pooling | Max-len | Seed | Kullanım |
|---|---|---|---|---|---|
| v1  | MSE | CLS | 1024 | 42 | Birincil ablation serisi (E0–E2) |
| v2  | Ordinal BCE | mean | 1024 | 43 | Mini-ensemble (§6.5) |

### 3.3 İki Aşamalı Eğitim (Two-Staged Training)

- **Stage-1 (Persuade 2.0 pre-train):** 12.873 Persuade essay'i,
  3 epoch, LR = 1×10⁻⁵, layer-wise LR decay = 0.9, cosine warmup
  oranı = %10. Valid set: Persuade fold-f.
- **Stage-2 (Kaggle-Only fine-tune):** Stage-1 ağırlıklarından
  başlayarak 4.434 Kaggle-Only essay'i, 2 epoch, LR = 8×10⁻⁶.
  Valid set: Kaggle-Only fold-f.

Her iki aşama da 5-fold StratifiedGroupKFold CV protokolünü kullanır
(prompt_name gruplama kolonu). Fold numarası iki aşama arasında sabit
kalır — bir essay Stage-1'de hangi fold'taysa Stage-2'de de aynı
fold'tadır. Bu, OOF tahminlerinin tutarlılığını korur.

### 3.4 Pseudo-Label Protokolü (Fold-Özel OOF)

E1 sonrası opsiyonel bir üçüncü iyileştirme, Persuade verisinin gerçek
etiketlerinin E1 modelinin tahminleriyle değiştirilip Stage-1'in
yeniden eğitilmesidir. Fold-leakage'a karşı her essay j için pseudo
etiket, j'nin ait olduğu fold'un (f(j)) Stage-2 modelinden alınır:

$$\tilde{y}_j = \frac{1}{|V|} \sum_{v \in V} \hat{p}_{v,\,f(j)}(j)$$

burada `p̂_{v,f}` varyant v'nin fold f için eğitilmiş Stage-2 modelidir.
Bu formülasyon, Lee (2013), Arazo vd. (2020), Rizve vd. (2021) ve
Cascante-Bonilla vd. (2021) tarafından tartışılan confirmation bias
problemine karşı standart savunmayı uygular.

### 3.5 OOF Ölçümünün Kompozisyonu ve Seçilim Biası Düzeltmesi

Train verisi iki kaynaktan geldiği için (§2), 5-fold CV her iki kaynağı
birlikte fold'lar. Ana metrik olarak "toplam OOF QWK" seçilirse şu
sorun ortaya çıkar: Stage-1 bileşeninin Persuade fold-f'yi **kendi
validation seti** olarak kullanması (best-epoch seçimi buna göre
yapılır), bu alt kümedeki OOF QWK'yı optimistik (validation selection-
biased) hâle getirir. Stage-1 checkpoint'inin doğrudan OOF'a
konulduğu ablation'larda (E1ʹ) toplam OOF metriğinde +0.06 QWK'ya
kadar şişme gözlenir (Şekil 2).

Bu gözlem literatürde "validation selection bias" (Perlich &
Świrszcz, 2011) ve "leakage through evaluation protocol" (Kaufman vd.,
2012) başlıkları altında tartışılmaktadır. Düzeltme olarak bu çalışmada
iki tutarlı ölçü benimsenmiştir:

1. **Test QWK** (N=7.421, %100 Kaggle-Only; hiçbir modelin eğitim
   verisinde değildir; 1000-bootstrap ile %95 CI).
2. **Honest OOF QWK** = yalnız Kaggle-Only alt kümesinde (4.434 essay)
   fold-bazlı threshold opt + QWK. Seçilim biası yapısal olarak
   dışlanmıştır; test seti ile aynı dağılımdadır. `stats_honest.py`
   implemente eder.

Toplam OOF arşiv amacıyla raporlanır; ancak hipotez kararları honest
metrikler üstünden verilir.

### 3.6 Threshold Optimizasyonu (FLG Protokolü)

Her model (varyant × fold) için continuous tahminleri 1–6 tamsayıya
dönüştüren K−1=5 eşik, bootstrap örneklemesi (n=30, frac=0.8) ile
Nelder-Mead altında negatif-QWK minimizasyonu yapılarak öğrenilir;
medyan alınır. Ensemble'da her modelin kendi eşiğinin **varyantlar-
arası ortalaması** kullanılır (FLG protokolü). Test etiketleri eşik
optimizasyonunda **asla** kullanılmaz.

### 3.7 Donanım ve Mixed Precision

Tüm eğitim ASUS Ascent GX10 üzerinde, NVIDIA GB10 Grace Blackwell
Superchip (128 GB unified LPDDR5x) ile yürütülmüştür. `torch.bfloat16`
autocast altında, effective batch = 16 (mikro batch 8 × gradient
accumulation 2), tek GPU (device=cuda). Replikasyonda kullanılan tüm
kod Docker konteyner imajı içinde paketlenmiştir
(`aes-thesis-trainer:latest`; Dockerfile repo kök dizinindedir).

## 4. Deney Protokolü

Bileşen-bazlı ablation protokolü, FLG çözümünün her mimari kararının
izole katkısını ölçmek için tasarlanmıştır.

| Kod | Stage-1 | Stage-2 | Pseudo | Ensemble | Test edilen hipotez |
|---|:-:|:-:|:-:|:-:|---|
| E0       | — | ✓ | — | — | Baseline referans |
| E1       | ✓ | ✓ | — | — | H₁: Stage-1 ön-eğitim katkısı |
| E1ʹ      | ✓ | — | — | — | H₁ᵦ: Stage-2 ince-ayar katkısı |
| E2       | ✓ | ✓ | ✓ | — | H₂: Pseudo-label katkısı |
| mini-E3  | ✓ | ✓ | — | ✓ (2) | H₃ₘ: 2-variant ensemble katkısı |

Her deneyin checkpoint'leri `models/{Exx}/.../` altında, logları
`logs/{Exx}/...` altında, `run_meta.json` ile (hiperparametreler, ortam
bilgisi, per-epoch kayıtlar) izlenir.

## 5. İstatistiksel Değerlendirme

Paired-örneklemli deneyler (aynı 5 fold, iki protokol) Wilcoxon
signed-rank testi ile, tek-yönlü alternatif hipotezi H₁: yeni > baz
olacak şekilde karşılaştırılır. Etki büyüklüğü paired Cohen's d ile
raporlanır. Test QWK'sı 1000-bootstrap ile %95 güven aralığı
hesaplanır. Bir hipotez "kabul" sayılır ancak iki koşul sağlanırsa:
(a) honest OOF ve test QWK aynı yönde anlamlı fark gösterir,
(b) Cohen's d büyüklüğü ≥ 0.5 ve aynı yönlüdür. Aksi halde hipotez
"belirsiz" ya da "desteklenmedi" olarak raporlanır.

Not: n=5 fold için Wilcoxon'un istatistiksel gücü sınırlıdır; p > 0.05
"fark yok" değil, "bu örneklemde saptayamıyoruz" olarak yorumlanır.
Effect size ve bootstrap CI birincil karar ölçütleridir.

## 6. Bulgular

### 6.1 Deney Özet Tablosu

| Deney | Honest OOF (mean ± std) | Test QWK [CI%95] | Toplam OOF (arşiv) |
|---|---|---|---|
| E0        | 0.8001 ± 0.0086 | 0.8099 [0.8015, 0.8179] | 0.7788 ± 0.0080 |
| E1 (v1)   | 0.8108 ± 0.0102 | 0.8222 [0.8143, 0.8301] | 0.8170 ± 0.0086 |
| E1 (v2)   | 0.8143 ± 0.0082 | 0.8187 [0.8108, 0.8264] | 0.8158 ± 0.0120 |
| E1ʹ       | 0.7744 ± 0.0149 | 0.7974 [0.7885, 0.8054] | 0.8347 ± 0.0029 (şişmiş) |
| E2        | 0.8154 ± 0.0071 | 0.8192 [0.8112, 0.8272] | 0.8129 ± 0.0058 |
| mini-E3 (v1+v2) | — (§6.5)     | **0.8210** | 0.8146 (global thresh) |

**Şekil 1** bileşen katkılarının (Δ değerleri) honest OOF ve test QWK
ölçümlerini yan yana sunar.

![Şekil 1. Bileşen katkılarının karşılaştırması](figures/fig1_component_contributions.png)

### 6.2 H₁ — Stage-1 Persuade Ön-Eğitiminin Katkısı (KABUL)

**Soru:** Stage-1 Persuade ön-eğitimi, sadece Kaggle-Only üzerinde
eğitilen Stage-2 baseline'ına kıyasla QWK kazancı sağlar mı?

**Kurgu:** E0 (Stage-2 only) vs E1 (Stage-1 + Stage-2), aynı 5 fold.

**Sonuç:** Δ₁ = E1 − E0 = **+0.0107** honest OOF (5/5 fold pozitif,
Wilcoxon p < 0.05), **+0.0123** test QWK (CI'lar ayrı). Cohen d büyük
pozitif. **H₁ kabul edilmiştir.**

**Yorum:** Persuade corpus'undan öğrenilen genel essay-skorlama
sezgisi, Kaggle-Only dağılımına transfer olabilmektedir. Ancak katkının
büyüklüğü toplam OOF'ta ölçülen +0.038'den belirgin daha küçüktür
(§6.4); saf Stage-1 etkisi yaklaşık +0.011 QWK mertebesindedir.

### 6.3 H₁ᵦ — Stage-2 Kaggle-Only İnce-Ayarının Katkısı (GÜÇLÜ KABUL)

**Soru:** Stage-1 ön-eğitim tek başına yeterli midir, yoksa Stage-2
ince-ayarın ayrı bir izole katkısı var mıdır?

**Kurgu:** E1ʹ (yalnız Stage-1 checkpoint, inference-only) vs E1
(Stage-1 + Stage-2). E1'in Stage-1 ağırlıkları E1ʹ için birebir
yeniden kullanılır; dolayısıyla karşılaştırma Stage-2 fine-tune'un
**saf** katkısını matematiksel olarak izole eder.

**Sonuç:** Δ₁ᵦ = E1 − E1ʹ = **+0.0364** honest OOF, **+0.0248** test
QWK. Wilcoxon p = **0.031** (5-fold n ile bile %5 anlamlılık
eşiğinin altında); Cohen d = **+2.48** ("çok büyük etki"). 5/5 fold
pozitif delta. Test CI'ları ayrı (E1 [0.8143, 0.8301] vs E1ʹ
[0.7885, 0.8054]). **H₁ᵦ güçlü biçimde kabul edilmiştir.**

**Ek kritik gözlem:** E1ʹ test QWK = 0.7974 < E0 test QWK = 0.8099.
Yani **yalnız Persuade ön-eğitimli bir model, Kaggle dağılımına Stage-
2-only baseline'ından bile kötü genelliyor**. Stage-1'i Stage-2 olmadan
kullanmak net şekilde zararlıdır; iki aşamanın ikisi de gereklidir.

### 6.4 H₂ — Pseudo-Label'ın Ek Katkısı (BELİRSİZ)

**Soru:** Persuade'in gerçek etiketleri E1 modelinin fold-özel OOF
tahminleriyle değiştirilerek Stage-1 yeniden eğitilirse, bu ek bir
QWK kazancı getirir mi? (FLG raporunda +0.005 QWK iddiası.)

**Kurgu:** E1 vs E2 (pseudo-label ile Stage-1 yeniden + Stage-2
yeniden). Pseudo etiket üretimi §3.4'teki fold-özel OOF protokolüne
göre yapılmıştır.

**Sonuç:** Δ₂ = E2 − E1 = **+0.0046** honest OOF, **−0.0030** test
QWK. İki ölçüm zıt yönde; her ikisinin büyüklüğü ±0.005 gürültü
bandında. Wilcoxon p ≈ 0.5 (anlamlı değil); Cohen d küçük.
**H₂ belirsizdir** — ne kabul ne red.

**Yorum:** FLG'nin +0.005 iddiası bu ölçüm kurgusunun ayırt
edebileceği eşiğin altında kalmıştır. "Pseudo-label zararlı" iddiası
yanlış olur; doğru yorum "bu örneklem büyüklüğünde ve tek-varyant
kurgusunda saptanabilir bir etki bulunmamıştır". Uygulama açısından,
pseudo-label'in getirdiği ek kod karmaşıklığı ve ~10 saatlik eğitim
yatırımının ASAP 2.0 açık setindeki getirisi ölçülemez.

### 6.5 H₃ₘ — 2-Variant Mini-Ensemble'ın Katkısı (DESTEKLENMEDİ)

**Soru:** Aynı veriyi iki farklı mimari varyantla eğitip tahminleri
ortalamak, tek-varyant v1'in üzerinde QWK kazancı sağlar mı? (FLG'nin
4-variant ensemble'ının alt-protokolü.)

**Kurgu:** v1 (E1'de mevcut: MSE + CLS pooling) vs v1+v2 ensemble
(v2: E1-tarzı eğitildi; ordinal BCE + mean pooling). Ensemble
aritmetik ortalama (0.5-0.5 ağırlık). Tüm eşikler OOF üzerinde
öğrenildi.

**Sonuç:** Tek varyant test QWK'ları: v1 = 0.8215, v2 = 0.8197.
Ensemble test QWK = **0.8210**. Δ₃ₘ = ensemble − v1 = **−0.0005**.
OOF tarafında ensemble v2'nin +0.0016 üstünde (global-threshold
protokolünde) ancak bu küçük kazanç test'e yansımadı.
**H₃ₘ desteklenmemiştir** — yön hafif negatif, büyüklük gürültü
içinde.

**Yorum:** v1 ve v2 aynı DeBERTa V3 Large backbone'u, aynı veriyi,
aynı iki-aşamalı eğitim protokolünü paylaşır. Farkları yalnız loss ve
pooling seçimiyle sınırlıdır. Test tahminleri arasındaki korelasyon
yüksek olduğundan (ensemble output CSV analizinden ≈ 0.98) ağırlıklı
ortalama sadece varyansı düşürür; bias'ı etkilemez. Dietterich (2000)
ve Kuncheva & Whitaker (2003) çerçevesinde bu sonuç beklenen bir
davranıştır: ensemble kazancı, varyant sayısından çok tahminler arası
**disagreement** (çelişki) ile ölçeklenir.

FLG'nin 4-variant ensemble'ı muhtemelen v3'ün (max_len=1536 + attention
pooling) ve v4'ün (SmoothL1 + farklı seed) daha geniş diversity'sine
yaslanmaktadır. Tam 4-variant E3 koşusu bu çalışmada gerçekleştirilmemiş;
gerekçeleri §8'de tartışılmıştır.

### 6.6 Kaynak-Bazlı OOF Kompozisyonu — E1ʹ Paradoksunun Çözümü

E1ʹ deneyinin ilk gözlenen paradoksu — toplam OOF'ta E1'i +0.018 QWK
geçmesine karşın test QWK'da E1'in 0.025 altında kalması — Şekil 2'de
sunulan kaynak-bazlı kırılımla açıklanmaktadır.

![Şekil 2. OOF seçilim biası](figures/fig2_bias_inflation.png)

E1ʹ için Persuade alt OOF QWK = 0.8434, Kaggle-Only alt OOF QWK =
0.7744, fark +0.0690 QWK. Bu fark, Stage-1'in Persuade-fold-f'yi kendi
validation seti olarak kullanıp best-epoch seçimi yapmasından
kaynaklanan seçilim biasının sayısal ispatıdır. Diğer deneylerde
(E0/E1/E2) Stage-2 fine-tune Stage-1 üstüne yazıldığından bu bias
pratik olarak sıfırlanır: E1 bias_inflation = +0.006, E2 = −0.003,
E0 = −0.021 (E0 Persuade'i hiç görmediği için o alt kümede zaten
zayıf).

Bu bulgu § 3.5'teki honest OOF metriği kararının ampirik doğrulamasıdır
ve kendi başına bir metodolojik katkıdır: transfer-learning ablation'larında
OOF kompozisyonunun hangi aşamanın validation setini içerdiği,
karşılaştırma sonuçlarını sistematik olarak etkileyebilir.

## 7. Tartışma

### 7.1 Bileşen Katkılarının Sentezi

Şekil 3, FLG raporundaki iddialar ile bu çalışmanın ASAP 2.0 açık
setindeki ölçümlerini yan yana sunar.

![Şekil 3. FLG vs bu çalışma](figures/fig3_flg_vs_ours.png)

Bu çalışmanın bulgusu, FLG'nin üç bileşen iddiasının birinin güçlü
biçimde, birinin kısmen replike edildiğini, birinin ise ASAP 2.0 açık
setinde anlamlı sinyal üretmediğini göstermektedir:

- **Two-staged training (H₁ + H₁ᵦ):** Δ₁ = +0.012 test (H₁ kabul) +
  Δ₁ᵦ = +0.025 test (H₁ᵦ güçlü kabul). FLG'nin raporladığı +0.015
  kazancın asimetrik olarak Stage-2 lehine dağıldığı gösterilmiştir.
- **Pseudo-label (H₂):** Δ₂ ≈ 0 ± 0.005 QWK. FLG'nin +0.005 iddiası
  saptanamadı; ne kabul ne red edilebilir.
- **2-variant ensemble (H₃ₘ):** Δ₃ₘ = −0.0005 test QWK; desteklenmedi.
  FLG'nin 4-variant kazancı 2-variant alt-protokolüne transfer olmadı.

Tek-varyant tez final test QWK'sı **0.8222**; mini-ensemble **0.8210**.
FLG hedefi 0.8438'e aradaki yaklaşık 0.022 QWK fark, 4-variant tam
replikasyonun (bu çalışmanın kapsamı dışında) getirebileceği potansiyel
kazançla, private LB vs açık test dağılım farkı gibi başka faktörlerin
birleşiminden kaynaklanabilir.

### 7.2 Mimari Çıkarım — Stage-2'nin Belirleyici Rolü

H₁ᵦ'nin güçlü kabul edilmesi (Δ₁ᵦ = +0.025 test, Cohen d = +2.48) bu
replikasyonun en güçlü bulgusudur. Bu, FLG'nin two-staged mimarisinde
**ağır iş yükünün Stage-2 ince-ayar tarafından taşındığını** gösterir.
Stage-1 küçük ama tutarlı bir katkı ekler; Stage-2 olmadan Stage-1
kullanmak net zarar verir (E1ʹ test < E0 test). Bu bulgu, pratik
uygulayıcılar için şu çıkarımı verir: kaynak sınırlı bir senaryoda,
öncelik Stage-2 (hedef dağılımda ince-ayar) olmalı; Stage-1 ön-eğitim
mevcut kaynaklarla birlikte gelir.

### 7.3 Ensemble Diversity'nin Rolü

H₃ₘ'nin desteklenmemesi, ensemble kazancının **varyant sayısından
değil tahminler arası çelişkiden** geldiğini hatırlatır (Dietterich,
2000; Kuncheva & Whitaker, 2003). Aynı backbone'u paylaşan varyantlar
için loss ve pooling farkları yetersiz diversity sağlayabilir; daha
geniş mimari farklılıklar (max_len, attention mekanizması seçimi,
eğitim seed'leri) gerekli olabilir. Bu bulgu, FLG'nin 4-variant
tasarımının yalnız sayı değil, seçilmiş çeşitliliğin bir fonksiyonu
olabileceğini düşündürür.

### 7.4 Metodolojik Katkı — Honest OOF Protokolü

E1ʹ paradoksunun çözümü (§6.6), transfer-learning ablation'larında OOF
kompozisyonunun titiz seçimini gerektiren genel bir uyarıdır. Bu
çalışmanın önerisi: iki-aşamalı eğitim ablation'larında OOF, her zaman
**son-aşamanın hedef dağılımına** sınırlandırılmalıdır (bu çalışmada
Kaggle-Only). Karışım OOF arşiv amacıyla tutulabilir ama hipotez
kararları honest metrik üstünden verilmelidir. Bu öneri `stats_honest.py`
ile implemente edilmiş ve E1ʹ üzerinden ampirik olarak doğrulanmıştır
(+0.060 bias ölçüldü).

## 8. Sınırlılıklar

1. **FLG çözümünün tam detayları eksik.** Her varyantın tam
   max_len/pooling/seed kombinasyonu, kesin LR schedule'ı FLG raporunda
   belirtilmemiştir; literatür referanslarıyla (Ridley vd., 2021;
   Yang vd., 2020) makul değerlerle doldurulmuştur.
2. **Kaggle private test yok.** Değerlendirme açık ASAP 2.0 test
   setinde (7.421 Kaggle-Only essay) yapılır. Kaynak dağılımı yarışma
   test setine benzerdir ama birebir aynı örnekler değildir.
3. **5-fold Wilcoxon güç düşüklüğü.** n=5 için p-değerleri kesin sonuç
   değil, desteğin yönüne dair sinyaldir. Effect size ve bootstrap CI
   birincil karar ölçütleridir.
4. **Pseudo-label dağılım mesafesi ölçülemedi.** Pseudo Persuade üstünde
   üretilip Stage-1'de kullanıldığından, asıl hedef dağılımı
   (Kaggle-Only) ile mesafesi doğrudan ölçülememiştir.
5. **4-variant ensemble (H₃) test edilmedi.** 2-variant mini-ensemble
   negatif sinyal verdiğinden, tam 4-variant replikasyonun (~90-100
   saat GPU) getirisi belirsiz kabul edilmiştir. v3 ve v4'ün ek
   diversity getirip getirmeyeceği bu çalışmada bilinmemektedir.
6. **Ensemble ağırlıkları sabit.** 0.5-0.5 yerine OOF üstünde öğrenilen
   non-negative weighted ensemble denenmemiştir; +0.001–0.003 QWK
   ince-ayar kazanç olasılığı mevcut ancak temel bulguları
   değiştirmeyecektir.

## 9. Sonuç ve Gelecek Çalışmalar

Bu çalışma, FLG (2024) 1. yer AES 2.0 çözümünün bileşen-bazlı
replikasyonunu ASAP 2.0 açık veri setinde gerçekleştirmiş; her bileşenin
katkısını kontrollü ablation'lar ve formel istatistiksel testlerle
ölçmüştür. Dört hipotezden üçü test edilip sonuçlandırılmış, bir
hipotez ise maliyet kısıtı nedeniyle ileri çalışmalara bırakılmıştır.

Ana bulgu, FLG mimarisinin **Stage-2 ince-ayar tarafından** belirlendiği,
Stage-1'in küçük ama tutarlı bir katkı sağladığı; pseudo-label ve
2-variant ensemble'ın ise ASAP 2.0 açık setinde anlamlı sinyal
üretmediğidir. Ek olarak, iki-aşamalı eğitim ablation'larında
kaynak-karışım OOF metriğinin seçilim biası ile şişebildiği ampirik
olarak gösterilmiş; honest OOF alternatif metriği önerilmiştir.

**Gelecek çalışmalar:**

- **Tam 4-variant E3.** v3 (max_len=1536 + attention) ve v4 (SmoothL1 +
  farklı seed) eklenerek FLG'nin tam ensemble protokolünün ASAP 2.0
  açık setinde replike edilip edilemeyeceğinin testi. ~90-100 saat
  GPU; mini-E3'ün negatif sinyali verildiğinde getirinin belirsiz
  olduğu not edilmelidir.
- **Learned-weight ensemble.** 0.5-0.5 sabit ağırlık yerine OOF
  üstünde non-negative least squares ile ağırlık öğrenme. Beklenen
  kazanç +0.001–0.003 QWK.
- **Pseudo-label varyasyonları.** Threshold-ile-yuvarlanmış discrete
  pseudo, confidence-weighted pseudo (Rizve vd., 2021), Stage-1 epoch
  azaltma gibi alternatiflerin H₂'yi kurtarıp kurtaramayacağının testi.
- **Metodoloji makaleleri.** (a) Honest OOF protokolünün transfer-
  learning ablation'larındaki genel geçerliliği (E1ʹ paradoksu +
  bias_inflation tablosu temelinde); (b) Ensemble diversity'nin DeBERTa
  tabanlı AES modellerinde nicel karakterizasyonu (mini-E3 negatif
  bulgusu temelinde) ayrı yayınlar olarak geliştirilebilir.

---

## Kaynakça

- Limburg, F. (2024). *1st Place Solution — Trust CV (and LB a bit)*.
  Kaggle Learning Agency Lab — Automated Essay Scoring 2.0.
- *Kaggle Competition Report: Automated Essay Scoring 2.0*. Hippocampus's
  Garden (2024).
- He, P. vd. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style
  Pre-Training with Gradient-Disentangled Embedding Sharing*. ICLR.
- Crossley, S. A. vd. (2025). *ASAP 2.0 Corpus — A Resource for
  Automated Essay Scoring*. Zenodo 14781349.
- Crossley, S. A. vd. (2024). *PERSUADE 2.0 Corpus*.
- Ridley, R. vd. (2021). *Prompt-Agnostic Essay Scorer — DeBERTa
  Baseline*.
- McCullagh, P. (1980). *Regression Models for Ordinal Data*. JRSS-B.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral
  Sciences* (2nd ed.). Lawrence Erlbaum Associates.
- Lee, D.-H. (2013). *Pseudo-Label: The Simple and Efficient Semi-
  Supervised Learning Method for Deep Neural Networks*. ICML Workshop
  on Challenges in Representation Learning.
- Arazo, E. vd. (2020). *Pseudo-Labeling and Confirmation Bias in Deep
  Semi-Supervised Learning*. IJCNN.
- Rizve, M. N. vd. (2021). *In Defense of Pseudo-Labeling: An
  Uncertainty-Aware Pseudo-label Selection Framework for
  Semi-Supervised Learning*. ICLR.
- Cascante-Bonilla, P. vd. (2021). *Curriculum Labeling: Revisiting
  Pseudo-Labels for Semi-Supervised Learning*. AAAI.
- Yang, R. vd. (2020). *Enhancing Automated Essay Scoring Performance
  via Fine-tuning Pre-trained Language Models with Combination of
  Regression and Ranking*. Findings of EMNLP.
- Nelder, J. A., Mead, R. (1965). *A Simplex Method for Function
  Minimization*. The Computer Journal.
- Dietterich, T. G. (2000). *Ensemble Methods in Machine Learning*.
  MCS 2000 Workshop.
- Kuncheva, L. I., Whitaker, C. J. (2003). *Measures of Diversity in
  Classifier Ensembles and Their Relationship with the Ensemble
  Accuracy*. Machine Learning, 51.
- Breiman, L. (2001). *Random Forests*. Machine Learning, 45.
- Perlich, C., Świrszcz, G. (2011). *On Cross-Validation and Stacking:
  Building Seemingly Predictive Models on Random Data*. ACM SIGKDD
  Explorations Newsletter, 12(2).
- Kaufman, S. vd. (2012). *Leakage in Data Mining: Formulation,
  Detection, and Avoidance*. ACM TKDD, 6(4).
- Wilcoxon, F. (1945). *Individual Comparisons by Ranking Methods*.
  Biometrics Bulletin, 1(6).

---

## Ek A — Replikasyon-İçi Protokol Düzeltmeleri

Replikasyon sürecinin akademik şeffaflığı için, ilk koşular sonrası
fark edilen ve düzeltilen metodolojik sorunlar:

**A.1 Pseudo-label fold-leakage (2026-04-21 düzeltildi).**
İlk `pseudo_label.py` sürümü 5 fold'un Stage-2 checkpoint'lerinin
fold-agnostik ortalamasını kullanıyordu; bu sonraki Stage-1'e dolaylı
valid bilgisi sızdırıyordu. Güncel sürüm § 3.4'teki fold-özel OOF
protokolünü uygular.
Bkz. `report/E2_clean_protocol.md`.

**A.2 Test-set eşik sızıntısı (2026-04-21 düzeltildi).**
Önceki `ensemble.py` bazı fallback durumlarında test etiketlerinde
threshold optimizasyonu çalıştırabiliyordu (≈+0.003–0.0045 QWK yapay
şişme). Güncel sürümde tüm eşikler OOF üstünde öğrenilir; eksik OOF
durumu hard-fail.

**A.3 Sessiz E0 fallback riski (2026-04-21 düzeltildi).**
`train.py` Stage-2 eğitiminde Stage-1 checkpoint bulunamadığında
baseline DeBERTa'dan devam ediyordu. `--require-stage1` bayrağı ile
bu davranış hataya dönüştürüldü.

**A.4 Kaynak-karışım OOF seçilim biası (2026-04-23 düzeltildi).**
E1ʹ koşusu ile tespit edildi: toplam OOF E1'i +0.018 geçerken test
E1'in 0.025 altındaydı. Analiz Stage-1 validation seçilim biasını
ortaya çıkardı (§6.6). Düzeltme: `code/stats_honest.py` yazıldı,
ana metrik honest Kaggle-Only alt OOF oldu.
Bkz. `report/E1p_findings.md`.

**A.5 E1ʹ wrapper tasarım kararı.**
E1ʹ ablation'ı için (a) Stage-1'i yeniden eğitmek veya (b) E1'in
Stage-1 checkpoint'lerini inference-only kullanmak seçenekleri arasında
(b) tercih edildi: aynı seed ve hiperparametrelerle yeniden eğitim
matematiksel olarak aynı ağırlıkları üretir; duplicate ~3 saat GPU
yükünden kaçınılır; Stage-2'nin Stage-1 üstüne eklediği katkı
bit-seviyesinde izole edilir.

## Ek B — Koşu Operasyonel Özeti

| Deney | Koşu tarihi | Toplam süre | Donanım | Log |
|---|---|---|---|---|
| E0        | 2026-04-18 | ~3 saat    | GX10 / GB10 | `logs/E0/` |
| E1        | 2026-04-18/19 | ~22 saat | GX10 / GB10 | `logs/E1/` |
| E2 (hatalı) | 2026-04-20 | ~8 saat  | GX10 / GB10 | `logs/E2/` (arşiv) |
| E2 (temiz) | 2026-04-22 | ~18 saat | GX10 / GB10 | `logs/E2/` |
| E1ʹ       | 2026-04-22/23 | 2h 18m | GX10 / GB10 | `logs/E1p/predict_stage1_only.log` |
| mini-E3   | 2026-04-23/24 | 27h 20m | GX10 / GB10 | `logs/E1/mini_E3.log` |

Donanım: ASUS Ascent GX10, NVIDIA GB10 Grace Blackwell Superchip,
128 GB unified LPDDR5x. Tüm koşular Docker imajı
`aes-thesis-trainer:latest` içinde gerçekleştirilmiştir. Her koşunun
hiperparametreleri ve per-epoch metrikleri `models/{Exx}/.../run_meta.json`
dosyalarında kayıtlıdır.

## Ek C — Üretilen Çıktı Dosyaları

**Raporlar:**
- `report/akademik_rapor_final.md` — bu belge
- `report/E1p_findings.md` — E1ʹ paradoks analizinin akademik kaydı
- `report/E2_clean_protocol.md` — pseudo-label OOF düzeltme kaydı
- `report/ablation_honest_oof.csv` — tüm deneylerin kaynak-bazlı OOF
  kırılımı
- `report/ablation_summary.csv` — test QWK + bootstrap CI özeti
- `report/compare_*_vs_*.json` — ikili karşılaştırmaların detayları

**Figürler:**
- `report/figures/fig1_component_contributions.png`
- `report/figures/fig2_bias_inflation.png`
- `report/figures/fig3_flg_vs_ours.png`

**Kod:**
- `code/train.py`, `predict.py`, `ensemble.py`, `pseudo_label.py`,
  `stats.py` — temel eğitim/çıkarsama/istatistik altyapısı
- `code/stats_honest.py` — honest OOF analizi (bu çalışmanın katkısı)
- `code/predict_stage1_only.py` — E1ʹ inference-only wrapper
- `code/step_*.sh` — her deney için tek-komut shell script'leri
- `run_docker.sh` — Docker entrypoint; tüm deneyler buradan çağrılır

**Model çıktıları:**
- `models/{E0,E1,E1p,E2}/v1_mse_cls_1024/{oof.npy, test_pred.npy, run_meta.json}`
- `models/E1/v2_ordinal_mean_1024/` — mini-ensemble v2 checkpoint'leri
  ve tahminleri
- `models/E1/ensemble_{oof,test}_result.json` — mini-E3 ensemble
  metrikleri

---

*Belge sürümü: Final-1, 2026-04-24.
Bu belge, tez savunması için hazırlanmış akademik replikasyon raporunun
son sürümüdür. Önceki sürümler (`akademik_rapor_taslak.md`) arşiv
amacıyla korunmaktadır.*
