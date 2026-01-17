# Fraud_detection
Fraud_detection
# Gelişmiş Fraud Detection Sistemi (v2.0)

Bu proje, **yüksek derecede dengesiz (imbalanced)** finansal işlem verileri üzerinde çalışan, üretime yakın bir **fraud (sahtecilik) tespit sistemi**dir. Amaç yalnızca yüksek skor üretmek değil; **operasyonel maliyeti düşük**, **müşteri deneyimini bozmayan** ve **gerçek hayatta çalışabilir** bir karar mekanizması kurmaktır.

Sistem; denetimli öğrenme, denetimsiz anomali tespiti ve **dinamik eşikleme** yaklaşımlarını tek bir mimaride birleştirir.

---

## 📌 Temel Felsefe

Klasik fraud projeleri şunları yapar:

* Tek model kurar
* Sabit eşik (0.5) kullanır
* ROC-AUC ile övünür

Bu proje **bunların hepsini bilinçli şekilde reddeder**.

Buradaki temel varsayımlar:

* Fraud nadirdir → PR-AUC ve False Positive Rate kritiktir
* Her işlem aynı riskte değildir → eşik **dinamik** olmalıdır
* Model tek başına yeterli değildir → **koruma katmanları** gerekir

---

## 🧱 Sistem Mimarisi (Özet)

1. **Feature Engineering**

   * Zaman tabanlı özellikler (saat, gece, hafta sonu)
   * Tutar tabanlı dönüşümler (log, sqrt, uç değer bayrakları)
   * Kritik V değişkenleri arasında etkileşimler

2. **Base Modeller (Denetimli)**

   * XGBoost (class imbalance uyumlu)
   * MLP (derin non-lineer yapı)
   * ElasticNet Logistic Regression (stabil ve yorumlanabilir)

3. **OOF (Out-of-Fold) Tahminler**

   * StratifiedKFold ile veri sızıntısı engellenir
   * Her model yalnızca görmediği veriyi tahmin eder

4. **Olasılık Kalibrasyonu**

   * Tüm modeller Isotonic Calibration ile düzeltilir
   * Skorlar “olasılık” gibi davranır

5. **PR-AUC Tabanlı Ağırlıklı Oylama**

   * Her model, performansına göre ağırlık alır
   * Tek modele bağımlılık yoktur

6. **Mahalle Denetimi (LOF)**

   * İşlem, benzer komşularına göre değerlendirilir
   * İyi komşuları olan işlemler korunur

7. **Global Anomali Tespiti (Isolation Forest)**

   * Veri genelinde izole kalan davranışlar yakalanır

8. **Dinamik Eşikleme**

   * Her işlem için farklı karar barajı
   * Tutar ↑ → eşik ↓ (daha hassas)
   * Normal davranış ↑ → eşik ↑ (daha korumacı)

9. **Çoklu Koruma Katmanları**

   * Mahalle koruması
   * Global normallik koruması
   * Düşük tutar koruması

---

## 📊 Kullanılan Veri

Dataset: Credit Card Fraud Dataset (ULB)

Kaynak: Kaggle – ULB Machine Learning Group

Link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Toplam işlem: ~284.000

Fraud oranı: %0.17 civarı (aşırı dengesiz veri)

⚠️ Not: Dataset dosyası (~150 MB) boyutu nedeniyle GitHub reposuna bilinçli olarak eklenmemiştir.
---

## 🎯 Performans Sonuçları (Dinamik Eşik)

* **ROC-AUC:** 0.9827
* **PR-AUC:** 0.8242
* **Fraud Recall:** %76.83
* **Fraud Precision:** %87.30
* **False Positive Rate:** %0.0193
* **F1-Score:** 0.8173

### Bu ne demek?

* Alarm verdiğin işlemlerin büyük kısmı gerçekten fraud
* Normal müşteriyi neredeyse hiç rahatsız etmiyorsun
* Bilinçli olarak “her fraud’u yakalayayım” hırsı yok
* Sistem **operasyon dostu**

---

## ⚖️ Sabit Eşik vs Dinamik Eşik

Sabit eşik (0.5):

* Daha fazla false positive
* Daha fazla müşteri sürtünmesi

Dinamik eşik:

* False positive’lerde ciddi düşüş
* Fraud yakalama gücü korunuyor

Bu fark, sistemin **asıl değeridir**.

---

## 🧪 Neden Bu Kadar Karmaşık?

Çünkü gerçek dünya karmaşık.

Fraud:

* Lineer değildir
* Tek kalıba girmez
* Zamana ve bağlama duyarlıdır

Bu sistem, "tek model = tek karar" basitliğini özellikle aşmak için tasarlanmıştır.

---

## 🚀 Production Kullanımı

Proje sonunda:

* Tüm modeller **full data** ile yeniden eğitilir
* `predict_fraud_advanced()` fonksiyonu ile:

  * Tahmin
  * Risk skoru
  * İstenirse detaylı karar açıklaması alınır

Model ve yardımcı bileşenler `joblib` ile kaydedilir.

---

## 🔐 Veri Sızıntısı Önlemleri

* StratifiedKFold
* OOF predictions
* Kalibrasyon **fold içinde**
* Test verisine bakarak ağırlık/threshold ayarı yok

Bu proje “güzel görünen ama sahte” sonuç üretmez.

---

## 🧠 Kimler İçin?

* Fraud / Risk / AML analistleri
* Data Scientist adayları
* Gerçek hayata yakın portföy projesi arayanlar
* Model metriklerini ezbere değil, **anlamıyla** kullananlar

---

## ⚠️ Not

Bu proje akademik bir oyuncak değildir.
Ancak canlı sistem için **iş kuralları**, **maliyet fonksiyonu** ve **regülasyon** katmanlarıyla birlikte düşünülmelidir.

Model güçlüdür; karar hâlâ insana aittir.

---

## 🧭 Kısa Özet

> Bu sistem şunu söyler:
> “Her yüksek skor fraud değildir.
> Her fraud da aynı şekilde yakalanmamalıdır.”

Ve buna göre davranır.
Metin Kaan Temizer
