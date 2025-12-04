import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # TensorFlow loglarını azalt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import pandas as pd

# Matplotlib ayarları
import matplotlib
matplotlib.use('Agg')  # GUI olmadan çalışan backend
import matplotlib.pyplot as plt

import numpy as np

# Bellek temizleme
tf.keras.backend.clear_session()

# Veriyi yükle
from veri_olustur import X_train, X_test, y_train, y_test

# Model oluştur
model = Sequential([
    Dense(64, input_shape=(12,), activation='relu'),# 1. Gizli Katman
    Dropout(0.3),# Dropout Katmanı
    Dense(32, activation='relu'), # 2. Gizli Katman
    Dense(3, activation='softmax')# Çıkış Katmanı
])
# Model Derleme
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Dizin kontrolü
model_dir = "modeller"
os.makedirs(model_dir, exist_ok=True)

# Callback'ler
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

model_checkpoint = ModelCheckpoint(
    filepath=os.path.join(model_dir, 'en_iyi_model.keras'),
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

# Eğitim
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stop, model_checkpoint],
    verbose=1
)

# Grafikleri oluştur ve kaydet
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

ax1.plot(history.history['loss'], label='Eğitim Kaybı')
ax1.plot(history.history['val_loss'], label='Doğrulama Kaybı')
ax1.set_title('Eğitim ve Doğrulama Kaybı')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.legend()

ax2.plot(history.history['accuracy'], label='Eğitim Doğruluğu')
ax2.plot(history.history['val_accuracy'], label='Doğrulama Doğruluğu')
ax2.set_title('Eğitim ve Doğrulama Doğruluğu')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.legend()

plt.tight_layout()
plt.savefig("egitim_grafikleri.png")
plt.close(fig)  # Belleği temizle

# Değerlendirme
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns

# En iyi modeli yükle
best_model = tf.keras.models.load_model(os.path.join(model_dir, 'en_iyi_model.keras'))

# Tahmin yap
y_pred = best_model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

# Metrikler
print("\n" + "="*50)
print("Test Sonuçları:")
print(f"Accuracy: {accuracy_score(y_true, y_pred_classes):.4f}")
print("Classification Report:")
print(classification_report(y_true, y_pred_classes))

# Confusion Matrix
cm_fig = plt.figure(figsize=(8, 6))
sns.heatmap(
    confusion_matrix(y_true, y_pred_classes),
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=['Sınıf 0', 'Sınıf 1', 'Sınıf 2'],
    yticklabels=['Sınıf 0', 'Sınıf 1', 'Sınıf 2']
)
plt.title('Confusion Matrix')
plt.xlabel('Tahmin Edilen')
plt.ylabel('Gerçek')
plt.savefig("confusion_matrix.png")
plt.close(cm_fig)  # Belirli figürü kapat

print("Grafikler kaydedildi:", os.path.abspath("egitim_grafikleri.png"), "ve", os.path.abspath("confusion_matrix.png"))

# Classification report'u DataFrame'e çevir
report = classification_report(y_true, y_pred_classes, output_dict=True)
df_report = pd.DataFrame(report).transpose()

# Confusion matrix'i DataFrame yap
df_cm = pd.DataFrame(
    confusion_matrix(y_true, y_pred_classes),
    index=['Gerçek Sınıf 0', 'Gerçek Sınıf 1', 'Gerçek Sınıf 2'],
    columns=['Tahmin Sınıf 0', 'Tahmin Sınıf 1', 'Tahmin Sınıf 2']
)

# Excel dosyasına yaz
with pd.ExcelWriter('degerlendirme_sonuclari.xlsx') as writer:
    df_report.to_excel(writer, sheet_name='Classification Report')
    df_cm.to_excel(writer, sheet_name='Confusion Matrix')