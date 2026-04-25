# E1ʹ — Stage-1-only Ablation Bulguları (Paradoks, Analiz, Honest Sonuçlar)

**Tarih:** 2026-04-23
**Yazan:** Replikasyon otomasyonu (akademik iz bırakma amaçlı kayıt)
**İlgili deney:** E1ʹ — Stage-1 checkpoint'leri ile yalnız-inference
**Referans koşu:** `logs/E1p/predict_stage1_only.log`, `models/E1p/v1_mse_cls_1024/run_meta.json`
**Referans veriler:** `report/compare_E1p_vs_E1.json`, `report/compare_honest_E1p_vs_E1.json`,
`report/ablation_honest_oof.csv`

Bu belge, E1ʹ deneyinin sürecini, gözlenen "OOF-test paradoksunu", bu
paradoksun sistematik kaynağını, doğru değerlendirme protokolünün seçimini
ve nihai honest bulguları — akademik şeffaflık için — yan yana tutar.
Ana akademik rapor (`akademik_rapor_taslak.md`) § 6.2'den bu belgeye atıfla
referans verir.

---

## 1. Araştırma Sorusu ve Hipotez

FLG (1. yer) çözümünün iki-aşamalı eğitim mimarisinin kazancı H₁ ile
doğrulanmıştı: Δ₁ = E1 − E0 > 0. Ancak bu toplu kazancın hangi aşamadan
geldiği ayrıştırılmamıştı. E1ʹ deneyi bu soruya yanıt aramak için
tasarlandı:

> H₁ᵦ: Δ₁ʹ = E1 − E1ʹ > 0  (Stage-2 fine-tune'un izole katkısı pozitif)

E1ʹ'nin işlevsel tanımı: "Stage-1 (Persuade 2.0 ön-eğitim) tamamlanmış
ama Stage-2 (Kaggle-Only fine-tune) hiç yapılmamış" durumdaki modelin
performansını ölçmek. Matematiksel olarak, E1'in 5 fold Stage-1 checkpoint'i
(`models/E1/v1_mse_cls_1024/fold{0..4}/stage1/pytorch_model.bin`)
yeniden eğitim yapılmadan doğrudan inference'a sokulur.

### 1.1 Beklenen yön

Literatür ve FLG raporundaki bilgi doğrultusunda E1ʹ test QWK'sının
E1'in altında, E0 ile benzer veya biraz üstünde olması beklendi. Çünkü:

- Persuade 2.0 ve Kaggle-Only aynı değerlendirme rubriğini paylaşır; Stage-1
  genelleyici bir "essay-skorlama prior"ı öğrenmiş olmalı.
- Ancak Stage-1 Kaggle-Only'nin özel dağılım özelliklerine (örneklem dengesi,
  prompt dağılımı, yıllık konvansiyon değişiklikleri) adapte değildir.
- Dolayısıyla Stage-2'nin kattığı ince-ayar pozitif ama modest (~+0.01 QWK)
  olmalıydı.

---

## 2. Yöntem — `predict_stage1_only.py`

Mevcut `predict.py`'ye dokunmadan, yalnız-inference için özel bir wrapper
yazıldı (`code/predict_stage1_only.py`). Fark iki noktadadır:

1. `_load_model` yerine `_load_stage1_model` kullanılır; checkpoint yolu
   `models/{source_exp}/{variant}/fold{f}/stage1/pytorch_model.bin`.
   Mevcut `predict.py` line 88 ve 107'deki hard-coded `stage=2` atlanır.
2. `source_experiment=E1` argümanı ile E1'in Stage-1 ağırlıkları okunur;
   `EXPERIMENT=E1p` env değişkeni ile çıktı ayrı bir klasöre yazılır
   (E1/E2 çıktılarını korumak için).

E1ʹ yeniden eğitim yapmaz; bu seçim hem ~3 saatlik duplicate Stage-1
eğitiminden kurtulmak hem de Stage-2'nin üzerine eklediği katkıyı
bit-seviyesinde izole etmek içindir (Stage-1 ağırlıkları E1 ile birebir
aynı).

**Koşu:** 2026-04-22 21:50 → 2026-04-23 00:08 UTC, toplam 2h 18m
(5 fold OOF inference ≈ 46 dk, 5 fold test inference ≈ 1h 32m).

---

## 3. Gözlenen Sonuçlar ve İlk Paradoks

`stats.py compare --base E1p --new E1` çıktısı (toplam OOF üzerinden):

```
── E1p → E1 (v1_mse_cls_1024) ──
Per-fold E1p: [0.8317, 0.8333, 0.8378, 0.833,  0.8377]
Per-fold E1 : [0.808,  0.8197, 0.8255, 0.8079, 0.8242]
E1p: mean = 0.8347 ± 0.0029
E1 : mean = 0.8170 ± 0.0086
Δ   (new−base): −0.0176 ± 0.0062
Wilcoxon p    : 1.0000  (H1: E1 > E1p)
Cohen's d     : −2.838
```

`stats.py summary` çıktısının aynı anında üretilmiş test QWK'ları:

```
  E0  oof 0.7788  test 0.8099
  E1  oof 0.8170  test 0.8222
  E1p oof 0.8347  test 0.7974
  E2  oof 0.8129  test 0.8192
```

Paradoks: E1ʹ **OOF'ta** E1'in çok üstünde (+0.018 QWK), Cohen d = −2.8
(yani istatistiksel olarak "çok büyük etki"); fakat aynı model **test'te**
E1'den belirgin olarak düşük (−0.025 QWK) ve CI'lar çakışmıyor
(E1 test CI [0.8143, 0.8301] vs E1ʹ test CI [0.7885, 0.8054]).

Dahası, E1ʹ test QWK = 0.7974, E0 test QWK = 0.8099'dan bile düşük.
Yani "sadece Persuade ön-eğitimi yeter, Kaggle'ı atla" yolu test dağılımında
açıkça zararlıdır — Persuade ile eğitilmiş model Kaggle-Only dağılımına
Stage-2-only baseline'dan bile kötü genelleme yapıyor.

Bu paradoks iki ölçümün farklı örneklem kaynaklarından beslendiğinin
sinyaliydi; arkasındaki mekanizmanın anlaşılması gerekiyordu.

---

## 4. Paradoksun Kaynağı — Seçilim Biası

### 4.1 OOF'un kompozisyonu

`stats.per_fold_qwk` fonksiyonu tüm `LABELED_TRAIN_CSV` (17.307 satır)
üzerinde çalışır. Bu satırların kaynak dağılımı:

| Kaynak | N | Rol (E1ʹ için) |
|---|---|---|
| Persuade 2.0 | 12.873 | Stage-1'in eğitim + kendi validation seti |
| Kaggle-Only  | 4.434  | Stage-1 hiç görmedi |
| **Toplam**   | 17.307 | |

`per_fold_qwk`'nin her fold f için yaptığı şey: fold-f'in TÜM essay'lerini
(Persuade + Kaggle-Only) al, üstünde threshold'u optimize et, QWK hesapla.
Oran: her fold ≈ 2.574 Persuade + 887 Kaggle-Only = 3.461 essay.

### 4.2 Stage-1 eğitiminde Persuade-fold-f'nin rolü

`train.py`'nin Stage-1 döngüsü, fold f için:

- Training data: Persuade fold ≠ f  (≈ 10.299 essay)
- **Validation data: Persuade fold == f (≈ 2.574 essay)**
- Epoch sonlarında val_qwk ölçülür; `final_best_val_qwk` üzerinde **best
  epoch seçilir** (E1 Stage-1 fold1 run_meta'sına göre: ep0→0.8039,
  ep1→0.8173, ep2→0.8196; best = ep2).

Yani E1'in Stage-1 checkpoint'i, Persuade-fold-f'deki performansı
optimize edecek şekilde seçilmiştir. Buna "validation selection bias"
denir (model en iyi validation skoruyla kaydedilir; bu validation verisi
üzerinde raporlanan performans optimistiktir).

### 4.3 Kaynak bazlı kırılım — sayısal ispat

`stats_honest.py summary` çıktısından:

| Deney | Toplam OOF | Persuade alt | **Kaggle-Only alt** | bias_inflation |
|---|---|---|---|---|
| E0  | 0.7788 | 0.7748 | 0.8001 | −0.0214 |
| E1  | 0.8170 | 0.8213 | 0.8108 | +0.0063 |
| **E1ʹ** | **0.8347** | **0.8434** | **0.7744** | **+0.0603** |
| E2  | 0.8129 | 0.8145 | 0.8154 | −0.0025 |

E1ʹ için Persuade alt QWK (0.8434) ile Kaggle-Only alt QWK (0.7744)
arasında **+0.069 QWK** fark var. Bu, Stage-1'in Persuade-fold-f üzerinde
seçilim biası yaşadığının ve Kaggle-Only üzerinde seçilmediği için "ham
genelleme" değerinin ne kadar düştüğünün sayısal ispatıdır.

Kıyas için: E0, E1, E2 için `bias_inflation` gürültü bandında (±0.022);
hiçbirinde Stage-1 checkpoint'i doğrudan OOF'a konulmadığı için seçilim
biası oluşmuyor. Yani bias_inflation'ın büyüklüğü, bir deneyin içyapısıyla
(Stage-1 valid seti = OOF) sistematik olarak ilintili — tek seferlik
rastlantı değil.

Not: E0'ın bias_inflation değerinin negatif (−0.021) olması, E0'ın
yalnız Kaggle-Only üzerinde eğitildiği için Persuade'in E0 için bir
out-of-distribution set olmasından; Persuade alt QWK'sının düşük olması
Kaggle alt QWK'sını toplam ortalamaya doğru aşağıya çekmiyor, aksine
olsa olsa şişiriyor olurdu — ama tersi yönde etki sürpriz değil çünkü
Persuade alt çok daha kalabalık.

### 4.4 Test ile tutarlılık

E1ʹ için Kaggle-Only alt OOF = 0.7744, test = 0.7974. Aradaki 0.023
fark, CV → test geçişinde normal örneklem gürültüsü bandıdır (test
örneklem büyüklüğü 7.421, CI ±0.01). Aynı büyüklük sinyali veriyorlar.
Yani paradoks çözümlü: toplam OOF'un E1ʹ'deki şişmesi artefakt idi;
honest OOF (Kaggle-Only alt) ve test QWK birbirini doğruluyor.

---

## 5. Honest Protokol ve Nihai Bulgu

### 5.1 Değerlendirme protokolü kararı

Yukarıdaki analiz ışığında, bundan sonra raporda "ana karşılaştırma
metriği" olarak iki tutarlı ölçü kullanılacaktır:

- **Test QWK** — %100 Kaggle-Only test (7.421 essay). Hiçbir modelin
  eğitim verisinde değildir; bootstrap %95 CI ile raporlanır.
- **Honest OOF** — Kaggle-Only alt OOF (4.434 essay). Stage-1-only
  ablation'larında da seçilim biası içermez; FLG'nin yarışma
  değerlendirme dağılımıyla birebir uyumludur (yarışma private test
  de Kaggle-Only'dir).

Toplam OOF (17.307 karışık) artık ana metrik değildir; `stats.py summary`
çıktısı arşiv amacıyla saklanır ancak akademik raporda karşılaştırma
tablosundan çıkarılır. Bunun yerine `stats_honest.py summary` çıktısının
`oof_kaggle_mean` sütunu kullanılır.

### 5.2 Honest karşılaştırma — Δ₁ʹ

`stats_honest.py compare --base E1p --new E1` çıktısı:

```
── HONEST (E1p → E1, Kaggle-Only alt OOF) ──
Per-fold E1p: [0.7884, 0.7720, 0.7794, 0.7826, 0.7499]
Per-fold E1 : [0.8186, 0.8012, 0.8010, 0.8237, 0.8094]
E1p: mean = 0.7744 ± 0.0149
E1 : mean = 0.8108 ± 0.0102
Δ   (new−base): +0.0364 ± 0.0147
Wilcoxon p    : 0.0312  (H1: E1 > E1p)
Cohen's d     : +2.476
```

**H₁ᵦ güçlü biçimde KABUL.** Paired Wilcoxon p = 0.031, 5 fold
örneklem boyutuyla klasik %5 anlamlılık eşiğinin altında. Cohen's d =
+2.48 ("çok büyük etki" kategorisi). Fold bazlı 5/5 pozitif delta:
tüm fold'larda E1 > E1p.

Yani Stage-2 Kaggle-Only fine-tune'un, Stage-1 üstüne eklediği izole
katkı ~+0.036 QWK (honest OOF), +0.025 QWK (test). Bu, FLG'nin two-staged
mimarisinde Stage-2'nin yüksek değerde bir bileşen olduğunun
istatistiksel kanıtıdır.

### 5.3 H₁ ve H₂'nin honest protokolde revizyonu

Honest metrik önceki bulguları da tekrar ölçmemizi gerektirir:

| Karşılaştırma | Toplam OOF (eski, biased) | Honest OOF | Test | Yorum |
|---|---|---|---|---|
| **Δ₁ = E1 − E0** | +0.0382 | **+0.0107** | +0.0123 | H₁ kabul; ancak toplam OOF kazancı abartmıştı. Gerçek katkı ~+0.011 QWK. |
| **Δ₁ʹ = E1 − E1ʹ** | −0.0176 (ters yön) | **+0.0364 (p=0.031)** | +0.0248 | H₁ᵦ güçlü kabul. |
| **Δ₂ = E2 − E1** | −0.0042 | **+0.0046** | −0.0030 | H₂ kararsız — ±0.005 gürültü bandı. |

H₂'nin yeni yorumu (önceki "reddedildi" ifadesinden daha olgun):
pseudo-label'in ASAP 2.0 açık setindeki katkısı, hem honest OOF hem
test QWK için ±0.005 bandında. Ne anlamlı biçimde pozitif ne de anlamlı
biçimde negatif. Doğru akademik ifade: *"H₂ bu örneklem büyüklüğüyle
ne kabul ne red edilebilir; pseudo-label katkısı mevcut deney düzeneğinde
saptanamayacak kadar küçüktür."*

---

## 6. Akademik Katkılar

### 6.1 Bilimsel

- **H₁ᵦ kanıtlandı (yeni):** Stage-2 fine-tune'un Stage-1 üstüne eklediği
  katkı istatistiksel olarak anlamlıdır (Δ₁ʹ = +0.036 honest OOF,
  Wilcoxon p = 0.031, Cohen d = +2.48).
- **H₁ sayısal olarak revize edildi:** Saf Stage-1 katkısı +0.038 değil
  +0.011 QWK (honest metrik + test QWK birbirini doğruluyor).
- **H₂ yorumu olgunlaştı:** pseudo-label'in ASAP 2.0'daki katkısı
  saptanabilir büyüklüğün altında; "reddedildi" yerine "belirsiz /
  sıfıra yakın".

### 6.2 Metodolojik

Transfer learning ablation'ında kaynak-karışım OOF'un **deneyin yapısına
bağlı olarak sistematik şişme yarattığı** sayısal olarak gösterildi
(`bias_inflation` sütunu, E1ʹ için +0.060). Bu, literatürde
"validation selection bias" ve "leakage through evaluation protocol"
başlıkları altında tartışılan genel sorunun, iki-aşamalı eğitim-
değerlendirme mimarilerindeki tezahürüdür (krş. Perlich & Świrszcz, 2011;
Kaufman vd., 2012).

Çıkarım: Stage-1 + Stage-2 gibi aşamalı mimarilerin ablation
çalışmalarında, OOF alt kümesi olarak sadece **son-aşamanın hedef
dağılımı** (bu çalışmada Kaggle-Only) seçilmeli; Stage-1'in training
dağılımı (Persuade 2.0) OOF'tan çıkarılmalıdır.

### 6.3 Replikasyonun içsel tutarlılığı

Honest metrik ile:

- Δ₁ (E0→E1):  +0.011 OOF, +0.012 test — birebir tutarlı
- Δ₁ʹ (E1ʹ→E1): +0.036 OOF, +0.025 test — aynı yönde, aynı büyüklük bandı
- Δ₂ (E1→E2):  +0.005 OOF, −0.003 test — gürültü bandı (|Δ| < 0.005)

Tüm deneylerde OOF ve test karşılaştırma yönleri aynıdır; protokol
artık içsel olarak tutarlı. Bu tutarlılık, replikasyonun güvenilirliğinin
teknik bir kalite göstergesidir.

---

## 7. İzlenebilirlik

**Dosyalar (değişiklik ve yeni):**

- Yeni: `code/predict_stage1_only.py` — Stage-1 checkpoint üzerinden
  Kaggle-Only OOF + test inference wrapper'ı.
- Yeni: `code/stats_honest.py` — Kaggle-Only alt OOF üzerinde fold-bazlı
  QWK, paired Wilcoxon, Cohen d; `compare` ve `summary` alt-komutları.
- Güncellendi: `code/step_E1p_stage1only.sh` — inference-only akış
  (eski sürüm Stage-1'i yeniden eğitiyordu; 2026-04-22'de inference-only
  sürüme geçildi).
- Güncellendi: `run_docker.sh` — `stats_honest` mode eklendi; E1p süre
  tahmini güncellendi.
- Değişmeyen: `predict.py`, `train.py`, `config.py`, `stats.py`,
  `ensemble.py`, `pseudo_label.py`, `dataset.py`, `metrics.py`, `model.py`.

**Log ve çıktı dosyaları:**

- `logs/E1p/predict_stage1_only.log` — inference log (2h 18m)
- `models/E1p/v1_mse_cls_1024/run_meta.json` — run metadata
- `models/E1p/v1_mse_cls_1024/oof.npy` — 17.307 OOF tahmini (float32)
- `models/E1p/v1_mse_cls_1024/test_pred.npy` — 7.421 test tahmini (float32)
- `report/compare_E1p_vs_E1.json` — eski (toplam OOF) karşılaştırma
- `report/compare_honest_E1p_vs_E1.json` — **honest karşılaştırma**
- `report/ablation_honest_oof.csv` — 4 deneyin kaynak-bazlı OOF kırılımı

Akademik rapor `akademik_rapor_taslak.md` § 6.2'den bu belgeye atıfla
referans verir. Honest metrik kullanımının metodolojik gerekçesi
§ 4.3.1'de ayrıca özetlenir.
