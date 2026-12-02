# Telco Müşteri Kaybı (Churn) Tahmini

Bir telekomünikasyon şirketinde hangi müşterilerin ayrılacağını tahmin eden ve modelin kararlarını **SHAP** ile açıklayan makine öğrenmesi projesi. Altı sınıflandırma modeli aynı koşullarda karşılaştırılmış, en iyi sonucu **XGBoost** vermiştir.

> Sakarya Üniversitesi · Bilgisayar Mühendisliği · Makine Öğrenmesi Dersi · Proje / Performans Ödevi · Kasım 2026

## Öne Çıkan Sonuçlar

Daha önce hiç görülmemiş test verisinde (1.409 müşteri) XGBoost:

| Metrik | Değer |
|--------|-------|
| F1 | **0,632** |
| Recall | **0,781** |
| ROC-AUC | **0,841** |
| Precision | 0,531 |

- Test verisindeki 374 ayrılan müşterinin **292'si** doğru tespit edilmiştir (her 100 ayrılan müşteriden yaklaşık 78'i).
- Hiçbir şey öğrenmeyen modeller (herkese "kaldı" diyen: F1 = 0, rastgele tahmin: F1 ≈ 0,29) açık farkla geçilmiştir.
- Proje başında konan hedefler (F1 ≥ 0,60, ROC-AUC ≥ 0,84) XGBoost ve Random Forest ile sağlanmıştır.

## Veri Seti

- **Kaynak:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) · IBM'in örnek veri seti, dosya adı `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Boyut:** 7.043 müşteri, 21 sütun (1 kimlik, 1 hedef, 19 özellik)
- **Hedef:** `Churn`. Müşteri son ay içinde ayrıldı mı? 5.174 kaldı (%73,5), 1.869 ayrıldı (%26,5), yani veri dengesiz.
- **Özellikler:** demografik bilgiler, aldığı hizmetler (internet, telefon, ek hizmetler), sözleşme ve ödeme bilgileri, abonelik süresi ve ücretler.

Veri seti repoya eklenmemiştir. İndirip notebook ile aynı klasöre koymanız gerekir.

## Yöntem

**1. Veri hazırlama**
- `TotalCharges` metin olarak okunuyordu ve 11 satırda boşluk karakteri (gizli eksik değer) vardı. Bunlar henüz ilk faturası kesilmemiş müşterilerdi (`tenure = 0`), değer 0 ile dolduruldu.
- Kategorik değişkenler kodlandı (ikili sütunlar 0/1, `InternetService`, `Contract` ve `PaymentMethod` için one-hot).
- Dört yeni özellik türetildi (`tenure_group`, `total_services`, `auto_payment`, `avg_monthly_charge`). Diğerleri başka sütunlarla birebir örtüştüğü için (VIF, korelasyon) yalnızca `tenure_group` tutuldu.
- Dört yöntemle (korelasyon, VIF, mutual information, Random Forest önemi) özellik seçimi yapıldı: **27 özellikten 22'si** seçildi.

**2. Veri bölme ve sızıntı önlemi**
- Hiçbir işlemden önce %80 eğitim (5.634) / %20 test (1.409) olarak, sınıf oranı korunarak (stratified) bölündü.
- Ölçekleme, dengeleme ve model seçimi yalnızca eğitim verisinde ve her CV katında yeniden yapıldı (`Pipeline`). Test verisi yalnızca en sonda bir kez kullanıldı.

**3. Sınıf dengeleme: SMOTE-NC**
- Klasik SMOTE, 0/1 sütunlarda anlamsız ara değerler (0,38 gibi) ürettiği için karışık veri tiplerine uygun **SMOTE-NC** kullanıldı.
- XGBoost'un test recall'ı SMOTE-NC olmadan 0,51, SMOTE-NC ile 0,78'dir. F1 skoru altı modelin tamamında yükselmiştir (XGBoost: 0,573 → 0,632).

**4. Modeller ve optimizasyon**
- Logistic Regression, KNN, Decision Tree, Random Forest, SVM ve XGBoost
- Stratified 5-Fold CV ile GridSearchCV, ana ölçüt F1, toplam 153 hiperparametre kombinasyonu
- Varsayılan ayarlı Decision Tree ve Random Forest eğitimde F1 ≈ 0,996 alıp CV'de 0,51–0,60'ta kalarak ezberliyordu. Optimizasyon ezber farkını 0,02–0,06'ya indirdi.

## Sonuçlar

Test verisi (n = 1.409), test F1'e göre sıralı:

| Model | CV F1 | Precision | Recall | F1 | ROC-AUC |
|-------|-------|-----------|--------|----|---------|
| **XGBoost** | 0,6325 | 0,5309 | 0,7807 | **0,6320** | 0,8413 |
| Random Forest | 0,6366 | 0,5380 | 0,7380 | 0,6223 | 0,8434 |
| Decision Tree | 0,6107 | 0,5213 | 0,7540 | 0,6164 | 0,8222 |
| Logistic Regression | 0,6314 | 0,5107 | 0,7674 | 0,6132 | 0,8339 |
| SVM | 0,6297 | 0,5026 | 0,7727 | 0,6091 | 0,8334 |
| KNN | 0,6102 | 0,4667 | 0,8610 | 0,6053 | 0,8302 |

Seçilen XGBoost parametreleri: `learning_rate=0.03`, `max_depth=3`, `n_estimators=200`, `subsample=0.8`, `min_child_weight=1`.

Modeller birbirine çok yakındır (test F1 0,605–0,632). Verinin kendisinde bir performans tavanı var: bazı müşterilerin ayrılma sebebi (şikâyet, rakip teklifi, taşınma) veri setinde yok. Yorumlanabilirlik öncelikliyse Logistic Regression, F1'den yalnızca yaklaşık 0,02 kaybederek da seçilebilirdi.

## Açıklanabilir Yapay Zekâ (SHAP)

XGBoost modeline TreeSHAP uygulanmıştır. Churn riskini en çok etkileyen özellikler:

| Özellik | Ortalama \|SHAP\| | Etki |
|---------|------------------|------|
| `Contract_Two_year` | 0,588 | Riski azaltır ↓ |
| `tenure` | 0,447 | Riski azaltır ↓ |
| `InternetService_Fiber_optic` | 0,313 | Riski artırır ↑ |
| `Contract_One_year` | 0,309 | Riski azaltır ↓ |
| `PaperlessBilling` | 0,167 | Riski artırır ↑ |
| `TechSupport` | 0,164 | Riski azaltır ↓ |
| `PaymentMethod_Electronic_check` | 0,163 | Riski artırır ↑ |

- Uzun sözleşme riski en çok azaltan faktördür, kısa abonelik süresi ise en çok artıranlardan.
- `tenure` etkisi doğrusal değildir: ilk aylarda risk en yüksektir, yaklaşık 10–12. aydan sonra düşmeye başlar.
- Teknik destek ve online güvenlik hizmeti alan müşteriler daha sadıktır.
- **Hata analizi:** Kaçırılan 82 müşteri "sadık müşteri" gibi görünüyordu (medyan abonelik 28 ay). Yanlış alarmlar ise ayrılanlarla neredeyse aynı profildeydi. Hatalar iki sınıfın profillerinin örtüştüğü bölgede toplanıyor.
- **Tutarlılık:** XGBoost SHAP sıralaması, Permutation Importance ile ilk 10 özelliğin 9'unda, Random Forest SHAP ile 8'inde ortaktır (Spearman 0,91 / 0,82).

## Şirkete Öneriler

1. Aylık sözleşmeli müşterileri indirimli kampanyalarla uzun sözleşmeye yönlendirmek
2. İlk 12 aya özel hoş geldin ve memnuniyet takibi programı
3. Fiber optik hizmetin fiyat/kalite dengesini incelemek
4. Elektronik çekle ödeyenleri otomatik ödemeye teşvik etmek
5. Riskli müşterilere online güvenlik ve teknik destek hizmetini deneme olarak sunmak
6. Modeli her ay çalıştırıp SHAP açıklamalarıyla kişiye özel teklif listesi çıkarmak

## Kısıtlar

- Veri seti kurgusal ve tek bir zaman kesitidir. Sonuçlar gerçek bir şirkete doğrudan genellenemez.
- Karar eşiği varsayılan 0,5 olarak bırakılmıştır. Kampanya maliyeti biliniyorsa maliyete göre optimize edilebilir.
- Gelecek çalışma fikirleri: LightGBM/CatBoost, stacking, Optuna ile hiperparametre araması, hayatta kalma analizi (survival analysis).

## Kurulum ve Çalıştırma

Python 3.11 ile geliştirilmiştir, tüm rastgele işlemlerde `random_state = 42` kullanılmıştır.

```bash
git clone <repo-adresi>
cd <klasör-adı>
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost statsmodels shap jupyter
```

1. Veri setini Kaggle'dan indirip `WA_Fn-UseC_-Telco-Customer-Churn.csv` dosyasını `main.ipynb` ile aynı klasöre koyun.
2. `jupyter notebook main.ipynb` ile açıp baştan sona çalıştırın.
3. Grafikler `figures/` klasörüne kaydedilir. Hiperparametre araması (6 model, 153 kombinasyon, 5 katlı CV) bizim bilgisayarımızda yaklaşık 2,5 dakika sürdü.

## Proje Yapısı

```
├── main.ipynb                               # tüm kod, açıklamalı
├── WA_Fn-UseC_-Telco-Customer-Churn.csv     # Kaggle'dan indirilir
├── figures/                                 # notebook çalışınca oluşur
└── README.md
```

## Kullanılan Teknolojiler

Python · pandas · NumPy · scikit-learn · imbalanced-learn (SMOTE-NC) · XGBoost · SHAP · statsmodels (VIF) · Matplotlib · Seaborn

## Ekip

| Üye | Görev |
|-----|-------|
| Emirhan Çoruh | Problem tanımı, veri seti, eksik veri düzeltme, encoding |
| Berke Gürbüz | Feature engineering, ölçekleme, feature selection, keşifsel veri analizi, SMOTE-NC |
| Muhammed Emin Kol | Model kurulumu, hiperparametre optimizasyonu, overfitting analizi, test değerlendirmesi |
| Mustafa Can Avcı | SHAP analizi, hata analizi ve tutarlılık kontrolü, model karşılaştırması, sonuç ve öneriler |

## Kaynaklar

- BlastChar (2018). *Telco Customer Churn*. Kaggle.
- Chawla ve ark. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16.
- Chen & Guestrin (2016). XGBoost: A scalable tree boosting system. *KDD '16*.
- Lundberg & Lee (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
- Lundberg ve ark. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2(1).
