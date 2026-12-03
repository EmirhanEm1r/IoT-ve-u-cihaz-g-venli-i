import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report, confusion_matrix

print("1. Veriler yükleniyor...")
benign = pd.read_csv("veri/1.benign.csv")
mirai = pd.read_csv("veri/1.mirai.syn.csv")
bashlite = pd.read_csv("veri/1.gafgyt.combo.csv")

# Etiketleme: 0 = Normal, 1 = Botnet Saldırısı
benign['label'] = 0
mirai['label'] = 1
bashlite['label'] = 1

# Veri setini dengeleme (Toplam 40.000 satır)
benign_sample = benign.sample(n=20000, random_state=42)
mirai_sample = mirai.sample(n=10000, random_state=42)
bashlite_sample = bashlite.sample(n=10000, random_state=42)

df = pd.concat([benign_sample, mirai_sample, bashlite_sample], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Özellikler ve Hedef
X = df.drop('label', axis=1)
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("2. En önemli 15 özellik seçiliyor ve ölçeklendiriliyor...")
selector = SelectKBest(score_func=f_classif, k=15)
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)

secilen_ozellikler = list(X.columns[selector.get_support()])
print("Seçilen 15 Özellik:", secilen_ozellikler)

scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train_selected)
X_test_scaled = scaler.transform(X_test_selected)

print("\n3. Küçük MLP modeli eğitiliyor...")
model = models.Sequential([
    layers.Input(shape=(15,)),
    layers.Dense(16, activation='relu'),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train_scaled, y_train, epochs=15, batch_size=64, validation_split=0.2, verbose=1)

print("\n4. Test sonuçları hesaplanıyor...")
y_pred = (model.predict(X_test_scaled) > 0.5).astype(int)
print("\n--- SINIFLANDIRMA RAPORU ---")
print(classification_report(y_test, y_pred, target_names=['Normal (0)', 'Botnet (1)']))
print("--- KARMAŞIKLIK MATRİSİ ---")
print(confusion_matrix(y_test, y_pred))

print("\n5. Model mikrodenetleyiciye (TFLite + Quantization) dönüştürülüyor...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

def representative_dataset():
    for i in range(500):
        yield [X_train_scaled[i:i+1].astype(np.float32)]

converter.representative_dataset = representative_dataset
tflite_model = converter.convert()

with open("botnet_mlp_quantized.tflite", "wb") as f:
    f.write(tflite_model)

model.save("normal_model.h5")
normal_boyut = os.path.getsize("normal_model.h5") / 1024
tflite_boyut = os.path.getsize("botnet_mlp_quantized.tflite") / 1024

print(f"\nNormal Keras Modeli Boyutu: {normal_boyut:.2f} KB")
print(f"Mikrodenetleyici (TFLite) Modeli Boyutu: {tflite_boyut:.2f} KB")

print("\n6. TFLite modeli hız ve doğruluk testi yapılıyor...")
interpreter = tf.lite.Interpreter(model_path="botnet_mlp_quantized.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

dogru_tahmin = 0
toplam_sure = 0
test_sayisi = 1000

for i in range(test_sayisi):
    input_data = X_test_scaled[i:i+1].astype(np.float32)
    baslangic = time.perf_counter()
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    cikti = interpreter.get_tensor(output_details[0]['index'])[0][0]
    bitis = time.perf_counter()
    
    toplam_sure += (bitis - baslangic)
    tahmin = 1 if cikti > 0.5 else 0
    if tahmin == y_test.iloc[i]:
        dogru_tahmin += 1

ortalama_sure_us = (toplam_sure / test_sayisi) * 1_000_000
print(f"TFLite Model Doğruluğu: %{(dogru_tahmin / test_sayisi) * 100:.2f}")
print(f"Paket Başına Ortalama Karar Süresi: {ortalama_sure_us:.2f} mikrosaniye")

# Mikrodenetleyici için C++ Header (.h) dosyası oluşturma
with open("botnet_mlp_quantized.tflite", "rb") as f:
    hex_data = f.read()

with open("model_data.h", "w") as f:
    f.write("const unsigned char botnet_model[] = {\n")
    f.write(", ".join(f"0x{b:02x}" for b in hex_data))
    f.write("\n};\n")
    f.write(f"const unsigned int botnet_model_len = {len(hex_data)};\n")

print("\nİŞLEM TAMAM! 'botnet_mlp_quantized.tflite' ve 'model_data.h' dosyaları oluşturuldu.")