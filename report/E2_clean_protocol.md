# E2 — Temiz OOF Protokolü Geçişi (Patch Kayıt Belgesi)

**Tarih:** 2026-04-21
**Yazan:** Replikasyon otomasyonu (akademik iz bırakma amaçlı kayıt)
**İlgili deney:** E2 (Pseudo-label round-2, v1_mse_cls_1024)
**Neden kayıtlı?** FLG 1. yer çözümünün replikasyonu sırasında ilk E2
koşusunda pseudo-label üretim kodunun OOF (Out-Of-Fold) ilkesini ihlal
ettiği tespit edilmiştir. Akademik şeffaflık için ilk koşu sonuçları,
tespit edilen kusur, uygulanan yama ve temiz koşunun sonuçları bu belgede
yan yana tutulur.

---

## 1. Tespit — İlk E2 Koşusunun Kusuru

### 1.1 İlk `code/pseudo_label.py` davranışı (hatalı)

Her Persuade essay j için pseudo etiket:

```
pseudo_j = (pred_{v, fold=0}(j) + ... + pred_{v, fold=4}(j)) / 5
```

Yani her essay **5 fold'un hepsinden** tahmin alıp ortalaması alınıyordu.
5 fold'dan 4'ü essay j'yi kendi eğitim verisinde görmüş olduğundan,
pseudo etiket büyük ölçüde "eğitim-iç" tahmindir; OOF değildir.

### 1.2 Sonraki Stage-1 üzerindeki etkisi

Stage-1 E2 eğitimi fold f için yapıldığında:
- Training: Persuade essay'leri (fold ≠ f), **fold-leaked pseudo**'larla.
- Valid: Persuade essay'leri (fold == f), gerçek skorlarla.

Pseudo etiket büyük ölçüde fold-f'nin Stage-2 modelinin tahminini de
içerdiğinden (5'inden biri), valid fold bilgisi pseudo etiketler üstünden
dolaylı olarak Stage-1 eğitim setine sızmış oluyor. Bu, Stage-1'in valid
fold'u fark etmesine, pseudo'lar nedeniyle overfit eğilimine yol açabilir.

### 1.3 Beklenen yön ve gözlenen yön

- FLG iddiası: Δ₂ = E2 − E1 ≈ +0.005 QWK.
- İlk koşu (fold-agnostik pseudo): Δ₂ (OOF) = −0.0062; Δ₂ (test FLG-avg) =
  **−0.0018**. Hipotez H₂ kabul edilememiş; ancak bu gözlem pseudo'nun
  işe yaramadığı anlamına gelmiyor — protokol kusuru yüzünden geçerli bir
  test değil.

---

## 2. Yama — OOF Protokolüne Geçiş

### 2.1 Yeni formül

```
pseudo_j = (1/|V|) · Σ_{v ∈ V} pred_{v, f(j)}(j)
```

Yani essay j için yalnızca **kendi fold'u f(j)**'nun Stage-2 modelinin
(varyantlar ortalamasıyla) tahmini alınır. Model f(j), eğitim sırasında
essay j'yi görmediğinden tahmin gerçekten out-of-fold'dur.

### 2.2 Değiştirilen dosyalar

| Dosya | Değişiklik |
|---|---|
| `code/pseudo_label.py` | OOF döngüsü: her fold için yalnızca o fold'a ait Persuade essay'lerine kendi Stage-2 checkpoint'i ile tahmin. |
| `code/ensemble.py` | Test-eşik sızıntısı kaldırıldı; OOF-türevli eşikler zorunlu. |
| `code/train.py` | `--require-stage1` bayrağı: Stage-2 için Stage-1 checkpoint eksikse hard-fail. `run_meta.json` üretimi (hparams + env + git commit + per-epoch). |
| `code/step_E1_twostaged.sh`, `code/step_E2_pseudo.sh`, `code/step_E3_ensemble.sh` | `--require-stage1` eklendi; pseudo log dosyası takip edildi. |
| `report/akademik_rapor_taslak.md` | § 4.4 OOF protokolü + literatür referansları; § 6.1 ara bulgular; § 7.1 replikasyon-içi düzeltmeler alt bölümü. |

### 2.3 Literatür zemini

- **Lee (2013)** — pseudo-label'ın SSL için ilk formalizasyonu.
- **Arazo vd. (2020)** — confirmation bias analizi; OOF/held-out
  tahminler bunu azaltır.
- **Rizve vd. (2021, UPS)** — belirsizlik tabanlı OOF pseudo seçimi.
- **Cascante-Bonilla vd. (2021, Curriculum Labeling)** — pseudo eğitimi
  zamana yayarak bias riskini azaltır.

Kaggle AES2 topluluğunda OOF pseudo-label üretimi public top-10
notebook'larda yaygın olarak kullanılmıştır (2024).

---

## 3. Yeniden Koşu ve Karşılaştırma

### 3.1 Plan

1. `data/persuade_pseudo.csv` ve `data/persuade_pseudo.meta.json` dosyaları
   temiz protokolle yeniden üretilir.
2. E2 Stage-1 (pseudo) ve Stage-2 (Kaggle-Only, gerçek) 5 fold için
   yeniden eğitilir. Tüm koşular `logs/E2/{variant}_stage{s}_fold{f}.log`
   dosyalarına ve `models/E2/{variant}/fold{f}/stage{s}/run_meta.json`'a
   işlenir.
3. `predict.py` OOF + test tahminlerini üretir.
4. `stats.py compare --base E1 --new E2` ve `stats.py summary` sonuçları
   `report/` altına kaydedilir.

### 3.2 Sonuç tablosu (doldurulacak)

| Protokol | OOF QWK (mean ± std) | Test QWK (FLG avg) | Δ₂ vs E1 (OOF) | Δ₂ vs E1 (Test) | Wilcoxon p | Cohen d |
|---|---|---|---|---|---|---|
| İlk koşu (fold-agnostik pseudo) | 0.8108 ± 0.0079 | 0.8204 | −0.0062 | −0.0018 | (bkz. `report/compare_E1_vs_E2.json`) | (bkz.) |
| Temiz OOF koşu | *[yeniden eğitimden sonra doldurulacak]* | | | | | |

### 3.3 Yorum için rehber

- Temiz koşuda Δ₂ ≥ +0.003 ve Cohen d > 0 ise **H₂ kabul**.
- Δ₂ ≈ 0 veya hafif pozitif ise, pseudo'nun katkısı ASAP 2.0 açık
  setinde Kaggle *private* setine kıyasla kısmen törpülenmiş; bu bulgu
  tez kapsamında dağılım kayması olarak yorumlanır.
- Δ₂ < 0 sürarsa, pseudo-label bu veri kümesinde net bir kazanç
  sağlamıyor; teze Δ₁ ve Δ₃'e odaklanan bir argümantasyon eklenir.

---

## 4. İzlenebilirlik

- **Git commit (pseudo_label.py yaması öncesi):** *(koşu öncesi git log'a bakınız)*
- **Git commit (pseudo_label.py yaması sonrası):** *(koşu öncesi git log'a bakınız)*
- **Eski pseudo dosyası (yedek):** `data/persuade_pseudo.csv` dosyası ilk
  koşunun ardından silinmişti (log'a göre 2026-04-19 üretildi ve E2
  Stage-1 eğitiminde kullanıldı, ardından temizlendi). Yeniden üretim
  sonrası yeni dosya aynı adla kaydedilecek; meta JSON ayrı dosyada
  (`persuade_pseudo.meta.json`) ve `models/E2/v1_mse_cls_1024/run_meta.json`
  zincirinde izlenebilir olacak.
- **E2 ilk koşu log'ları:** `logs/E2/predict.log`, `logs/E1/pseudo_label.log`
  (şu an mevcut — 2026-04-19/20 tarihli).
- **Kritik denetim raporu:** `report/critique_check.json` — leak-vs-nonleak
  QWK farkları (tüm E0/E1/E2 için).

Bu kayıt, akademik rapor `akademik_rapor_taslak.md` § 7.1 altından
atıfla referans verilir.
