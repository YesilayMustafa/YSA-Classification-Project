from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


# 1. Veri setini oluştur: 1200 örnek, 12 özellik, 3 sınıf, dengeli
X, y = make_classification(
    n_samples=1200,
    n_features=12,
    n_informative=10,      # sınıfları ayırmak için anlamlı özellik sayısı
    n_redundant=2,         # bilgi taşımayan ama korelasyonlu özellik
    n_classes=3,
    n_clusters_per_class=1,
    weights=[1/3, 1/3, 1/3],  # sınıflar dengeli
    random_state=42
)

# 2. Etiketleri one-hot encode et (Keras softmax için gerekli)
encoder = OneHotEncoder(sparse_output=False)
y_encoded = encoder.fit_transform(y.reshape(-1, 1))

# 3. Eğitim/test ayırımı (%80 - %20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y
)

# 4. Boyutları kontrol et
print(f"X_train sekli: {X_train.shape}")
print(f"X_test sekli: {X_test.shape}")
print(f"y_train sekli: {y_train.shape}")
print(f"y_test sekli: {y_test.shape}")
