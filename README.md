# 🛡️ IoT ve Uç Cihaz Güvenliği: Mikrodenetleyiciye Uygun Botnet (Mirai / Bashlite) Tespiti

Bu proje, düşük bellek ve işlem gücüne sahip mikrodenetleyiciler (ESP32, STM32, Arduino vb.) üzerinde çalışabilecek, **TinyML** tabanlı hafif bir **Botnet Tespit Sistemi** geliştirmeyi amaçlamaktadır. Gerçek IoT ağ trafiği verileri kullanılarak eğitilen **Küçük MLP (Multi-Layer Perceptron)** modeli, kuantizasyon (quantization) ile sıkıştırılarak doğrudan gömülü sistemlere aktarılmaya hazır hale getirilmiştir.

---

## 📌 Proje Özeti
* **Alan:** IoT ve Uç Cihaz Güvenliği (TinyML)
* **Hedef:** Normal ağ trafiği ile Mirai ve Bashlite (Gafgyt) botnet saldırılarını ayırt etmek (İkili Sınıflandırma)
* **Model:** Küçük MLP (`15 → 16 → 8 → 1`)
* **Veri Seti:** N-BaIoT (Danmini Doorbell cihazı)

---

## 📊 Veri Seti ve Ön İşleme
Projede **N-BaIoT** veri setinden alınan 3 temel trafik dosyası kullanılmıştır:
* `1.benign.csv` (Normal Trafik — Etiket: `0`) — 20.000 örnek
* `1.mirai.syn.csv` (Mirai Saldırısı — Etiket: `1`) — 10.000 örnek
* `1.gafgyt.combo.csv` (Bashlite Saldırısı — Etiket: `1`) — 10.000 örnek

**Uygulanan Adımlar:**
1. **Dengeleme:** Toplam 40.000 satırlık dengeli bir veri seti oluşturuldu (%80 Eğitim, %20 Test).
2. **Özellik Seçimi:** Mikrodenetleyici RAM kullanımını düşürmek için `SelectKBest (f_classif)` ile 115 ağ özelliği en ayırt edici **15 özelliğe** indirildi.
3. **Ölçeklendirme:** Tüm özellikler `MinMaxScaler` ile `[0, 1]` aralığına normalize edildi.

---

## 🧠 Model Mimarisi ve Optimizasyon
Mikrodenetleyici kısıtlarına uygun olarak tasarlanan yapay sinir ağı mimarisi:
* **Giriş Katmanı:** 15 Özellik
* **1. Gizli Katman:** 16 Nöron (`ReLU`)
* **2. Gizli Katman:** 8 Nöron (`ReLU`)
* **Çıkış Katmanı:** 1 Nöron (`Sigmoid`)

Eğitilen Keras modeli, **TensorFlow Lite (`TFLiteConverter`)** ve dinamik/temsili veri destekli kuantizasyon ile sıkıştırılmış, ardından mikrodenetleyicilere doğrudan gömülebilmesi için C++ header dosyasına (`model_data.h`) dönüştürülmüştür.

---

## 📈 Test ve Performans Sonuçları

8.000 örnekli test seti ve 1.000 örnekli TFLite çıkarım testi sonuçları:

| Metrik | Keras Modeli (`normal_model.h5`) | TFLite Kuantize Model (`botnet_mlp_quantized.tflite`) |
| :--- | :---: | :---: |
| **Model Boyutu** | 36.00 KB | **3.80 KB** (~9.5x küçülme) |
| **Doğruluk (Accuracy)** | %100.00 | **%100.00** |
| **Precision / Recall / F1** | 1.00 / 1.00 / 1.00 | 1.00 |
| **Ortalama Karar Süresi** | - | **2.55 mikrosaniye / paket** |

**Karmaşıklık Matrisi (Confusion Matrix — 8.000 Test Örneği):**
* Doğru Negatif (Normal → Normal): **3.997**
* Yanlış Pozitif (Normal → Botnet): **0**
* Yanlış Negatif (Botnet → Normal): **0**
* Doğru Pozitif (Botnet → Botnet): **4.003**

---

## 📁 Dosya Yapısı
```text
botnet_proje/
├── egitim.py                     # Veri işleme, model eğitimi, TFLite ve C++ dönüştürme kodu
├── normal_model.h5               # Eğitilmiş standart Keras modeli (36.00 KB)
├── botnet_mlp_quantized.tflite   # Mikrodenetleyiciye uygun kuantize model (3.80 KB)
├── model_data.h                  # ESP32 / Arduino / STM32 için C++ hex dizi dosyası
└── iot_botnet_proje_ozet_raporu.pdf # Teknik proje özet raporu
