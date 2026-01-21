import os 
import cv2 
import numpy as np
import matplotlib.pyplot as plt

# GÜNCEL YOL: Görseldeki 'İndirilenler' dizinine göre ayarlandı
base_path = r'C:\Users\muham\Downloads\archive\brain_tumor_dataset'

# Klasör isimleri (Küçük harf hassasiyetine dikkat)
categories = ['glioma', 'healthy', 'meningioma', 'pituitary']

if os.path.exists(base_path):
    print("Klasör başarıyla bulundu! Resimler yükleniyor...")
else:
    print("Hata: Klasör yolu hala yanlış. Lütfen klasörün üzerine sağ tıklayıp 'Yol olarak kopyala' de.")

plt.figure(figsize=(12, 8))

for i, category in enumerate(categories):
    folder_path = os.path.join(base_path, category)
    
    # Klasörün içindeki dosyaları al
    files = os.listdir(folder_path)
    
    # İlk dosyayı çek ve oku
    img_name = files[0]
    img_path = os.path.join(folder_path, img_name)
    
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # Renkleri düzelt

    plt.subplot(1, 4, i+1)
    plt.imshow(image)
    plt.title(category)
    plt.axis('off')

plt.show()

X = []
y = []

img_size = 150

print("tüm resimler okunuyor, bu işlem biraz zaman alabilir...")


for catagory in categories:
    
    folder_path = os.path.join(base_path, catagory)
    
    # 2. Kategorinin ismini sayıya çevirir (glioma -> 0, healthy -> 1 gibi)
    # Bilgisayarlar kelimeleri değil, bu sayıları eğitir.
    label = categories.index(catagory)

    # DİKKAT: Buradaki 'y.append(label)' satırını sildik! 
    for img_name in os.listdir(folder_path):
        try:
            # 3. Resmin tam yolunu bulur
            img_path = os.path.join(folder_path, img_name)

            # 4. 'cv2.imread': Resmi dosyadan okur ve piksel matrisine dönüştürür
            img = cv2.imread(img_path)

            
            img = cv2.resize(img, (img_size, img_size))

            # 6. VERİLERİ EKLEME (Burası kritik: Resim varsa etiket de var)
            X.append(img)   # Sayısal resim verisini X listesine atar
            y.append(label) # O resmin ne olduğunu (0, 1, 2...) y listesine atar

        except Exception as e:
            # Eğer dosya bozuksa veya resim değilse hata vermeden bir sonrakine geçer
            pass


X = np.array(X)
y = np.array(y)


X = X / 255.0

print(f"Bitti! Toplam {len(X)} resim ve {len(y)} etiket başarıyla yüklendi.")
print(f"Veri setinin yeni yapısı: {X.shape}") 


from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle

X,y = shuffle(X,y, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"eğitim seti: {len(X_train)} resim")
print(f"test seti: {len(X_test)} resim")

import tensorflow as tf 
from tensorflow.keras import layers, models

# --- 1. MODEL MİMARİSİ (BEYİN KURULUMU) ---

# models.Sequential: Katmanların sırayla birbirini izlediği boş bir model yapısı oluşturur.
model = models.Sequential()

# layers.Conv2D (32 filtre): 3x3 boyutundaki filtrelerle resimdeki temel özellikleri (kenar, doku) saptar.
# input_shape=(150, 150, 3): Modele girecek resimlerin 150x150 boyutunda ve 3 renk kanalına (RGB) sahip olduğunu belirtir.
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)))

# layers.MaxPooling2D: 2x2'lik alanlardaki en büyük piksel değerini seçerek resmi küçültür ve önemli bilgiyi korur.
model.add(layers.MaxPooling2D((2, 2)))

# layers.Conv2D (64 filtre): Daha derin katmanlarda daha karmaşık şekilleri ve tümör sınırlarını öğrenir.
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

# layers.Conv2D (128 filtre): En yüksek filtre sayısıyla en detaylı doku özelliklerini çıkarır.
model.add(layers.Conv2D(128, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))

# layers.Flatten: 2 boyutlu görsel özellik haritalarını tek bir düz sayı dizisi (vektör) haline getirir.
model.add(layers.Flatten())

# layers.Dense (128): 128 yapay nöron ile çıkarılan özellikler arasında derin bağlantılar kurup sınıflandırma mantığı geliştirir.
model.add(layers.Dense(128, activation='relu'))

# layers.Dense (4): Çıkış katmanıdır; 4 farklı sınıfımız olduğu için 4 nöron kullanılır.
# activation='softmax': Çıktıları olasılığa dönüştürür (Örn: %80 glioma, %10 sağlıklı vb.).
model.add(layers.Dense(4, activation='softmax'))

# model.summary: Kurulan bu mimariyi, parametre sayılarını ve katman özetlerini terminale yazdırır.
model.summary()


# --- 2. MODELİ DERLEME (ÖĞRENME AYARLARI) ---

# model.compile: Modelin hata payını nasıl hesaplayacağını ve kendini nasıl güncelleyeceğini belirler.
model.compile(
    # optimizer='adam': Modelin hatalardan ders çıkarıp ağırlıklarını en hızlı şekilde güncellemesini sağlayan algoritmadır.
    optimizer='adam', 
    # loss='sparse_categorical_crossentropy': Çok sınıflı (0,1,2,3) sınıflandırma problemleri için hata hesaplama yöntemidir.
    loss='sparse_categorical_crossentropy', 
    # metrics=['accuracy']: Eğitim sırasında modelin başarı yüzdesini (doğruluk oranını) takip etmemizi sağlar.
    metrics=['accuracy']
)

print("Model başarıyla derlendi, eğitime hazır!")

# Modeli eğitiyoruz
history = model.fit(
    X_train, y_train,        # Eğitim verileri ve etiketleri
    epochs=10,               # Veri setinin kaç kez baştan sona taranacağı
    validation_data=(X_test, y_test) # Her adımda test verisiyle başarı ölçümü
)

# Eğitim bittiğinde başarılı olduğunu yazdır
print("Eğitim tamamlandı!")

plt.figure(figsize=(12, 4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='eğitim başarısı')
plt.plot(history.history['val_accuracy'], label='test başarısı')
plt.title('model doğruluğu')
plt.xlabel('epoch')
plt.ylabel('doğruluk')
plt.legend()
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Eğitim Kaybı')
plt.plot(history.history['val_loss'], label='Test Kaybı')
plt.title('model kaybı')
plt.xlabel('epoch')
plt.ylabel('kayıp')
plt.legend()
plt.show()

import random

i = random.randint(0, len(X_test)-1)
sample_img = X_test[i]
true_label = y_test[i]

prediction = model.predict(np.expand_dims(sample_img, axis=0))

predicted_label = np.argmax(prediction)


print(f"Gerçek Sınıf: {categories[true_label]}")
print(f"Modelin Tahmini: {categories[predicted_label]}")

plt.imshow(sample_img)
plt.title(f"Gerçek: {categories[true_label]} | Tahmin: {categories[predicted_label]}")
plt.axis('off') # Resim etrafındaki eksen sayılarını gizler.
plt.show()

# Modeli bilgisayara bir dosya olarak kaydeder (Böylece eğitimi tekrarlamazsın).
model.save('beyin_tumoru_modeli.h5')
print("Model dosyası başarıyla oluşturuldu!")

# --- MODELİ KAYDETME ---
# Eğitilen modeli bilgisayara kaydeder, böylece saatlerce beklemene gerek kalmaz.
model.save('beyin_tumoru_modeli.h5')
print("Model başarıyla kaydedildi!")

# --- DIŞARIDAN YENİ BİR RESİM TEST ETME ---
def tek_resim_tahmin_et(resim_yolu):
    # cv2.imread: Test etmek istediğin resmi dosyadan okur.
    test_img = cv2.imread(resim_yolu)
    # cv2.resize: Resmi modelin alıştığı 150x150 boyutuna getirir.
    test_img = cv2.resize(test_img, (150, 150))
    # Normalleştirme: Piksel değerlerini 0-1 arasına çeker.
    test_img = test_img / 255.0
    # np.expand_dims: Tek resmi modelin beklediği 4 boyutlu yapıya (1, 150, 150, 3) çevirir.
    test_img = np.expand_dims(test_img, axis=0)

    # model.predict: Modelin resim hakkındaki tahmin olasılıklarını alır.
    tahmin = model.predict(test_img)
    # np.argmax: En yüksek olasılıklı sınıfın numarasını seçer.
    sinif_no = np.argmax(tahmin)
    
    print(f"Sonuç: {categories[sinif_no]}")
    print(f"Doğruluk Payı: %{np.max(tahmin)*100:.2f}")

# ÖRNEK KULLANIM:
# Buraya internetten indirdiğin veya bilgisayarındaki bir MR resminin yolunu yaz.
# tek_resim_tahmin_et(r'C:\kullanici\indirilenler\yeni_mr.jpg')

import cv2
import numpy as np

# --- DIŞARIDAN RESİM TEST ETME FONKSİYONU ---

def resim_teshis_et(dosya_yolu):
    # cv2.imread: Belirttiğin yoldaki resmi bilgisayar hafızasına yükler.
    test_resmi = cv2.imread(dosya_yolu)
    
    if test_resmi is None:
        print("Hata: Resim bulunamadı! Lütfen yolu kontrol et.")
        return

    # cv2.resize: Resmi modelin eğitimde öğrendiği 150x150 boyutuna getirir.
    test_resmi = cv2.resize(test_resmi, (150, 150))
    
    # Normalizasyon: Pikselleri 0-1 arasına çeker (Eğitimde böyle yapmıştık).
    test_resmi = test_resmi / 255.0
    
    # np.expand_dims: Tek bir resmi modelin beklediği (1, 150, 150, 3) formatına sokar.
    test_resmi = np.expand_dims(test_resmi, axis=0)

    # model.predict: Modelin resme bakıp 4 sınıf için verdiği olasılık puanlarını alır.
    tahminler = model.predict(test_resmi)
    
    # np.argmax: En yüksek olasılığa sahip sınıfın numarasını (0, 1, 2 veya 3) seçer.
    sonuc_no = np.argmax(tahminler)
    
    # Güven oranı: Modelin bu tahminden ne kadar emin olduğunu yüzde (%) olarak hesaplar.
    emin_olma_yuzdesi = np.max(tahminler) * 100

    print("-" * 30)
    print(f"MODELİN TEŞHİSİ: {categories[sonuc_no]}")
    print(f"EMİN OLMA ORANI: %{emin_olma_yuzdesi:.2f}")
    print("-" * 30)

# --- KULLANIM ---
# Aşağıdaki tırnak içine bilgisayarındaki herhangi bir MR resminin yolunu yapıştır.
# Örnek: r'C:\Users\muham\Downloads\yeni_tümör.jpg'
resim_yolu = r'C:\Users\muham\Downloads\test_tumor.png'
resim_teshis_et(resim_yolu)

# --- TEST ETME AŞAMASI ---

# 1. Kopyaladığın yolu buradaki tırnakların içine yapıştır (Baştaki 'r' harfini silme)
resim_yolu = r"C:\Users\muham\Downloads\test_tumor.png" 

# 2. Resmi okuyup hazırlayalım
test_img = cv2.imread(resim_yolu)
test_img = cv2.resize(test_img, (150, 150))
test_img = test_img / 255.0
test_img = np.expand_dims(test_img, axis=0)

# 3. Model tahmin etsin
tahmin = model.predict(test_img)
sonuc_indeks = np.argmax(tahmin)
oran = np.max(tahmin) * 100

# 4. Ekrana yazdıralım
print("\n" + "="*30)
print(f"TEŞHİS: {categories[sonuc_indeks]}")
print(f"GÜVEN ORANI: %{oran:.2f}")
print("="*30)






















