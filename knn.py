import numpy as np
import pandas as pd

from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

# -----------------------------
# CONFIG
# -----------------------------
K_VALUES = [5, 10, 15]
FRAUD_THRESHOLD = 0.45
DROP_FEATURES = ["V4"]
TARGET = "Class"

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("creditcard.csv")

X = df.drop(columns=[TARGET] + DROP_FEATURES)
y = df[TARGET]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

fraud_idx = y[y == 1].index
normal_idx = y[y == 0].index

X_fraud = X_scaled[fraud_idx]
X_all = X_scaled

print("\n==============================")
print("KNN FRAUD UZAYI ANALİZİ (V4 YOK)")
print("==============================\n")

# -----------------------------
# LOOP OVER K VALUES
# -----------------------------
for k in K_VALUES:
    print(f"\n--- K = {k} ---")

    # -------------------------
    # 1️⃣ NEIGHBORHOOD ANALYSIS
    # -------------------------
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(X_all)

    distances, indices = nn.kneighbors(X_fraud)

    # remove self-neighbor
    neighbor_indices = indices[:, 1:]
    neighbor_distances = distances[:, 1:]

    fraud_neighbor_ratio = []
    mean_distances = []

    for neigh_idx, neigh_dist in zip(neighbor_indices, neighbor_distances):
        labels = y.iloc[neigh_idx]
        fraud_neighbor_ratio.append((labels == 1).mean())
        mean_distances.append(neigh_dist.mean())

    print(f"Fraud → Fraud komşu oranı : {np.mean(fraud_neighbor_ratio):.3f}")
    print(f"Fraud → Normal komşu oranı: {1 - np.mean(fraud_neighbor_ratio):.3f}")
    print(f"Fraud ortalama komşu mesafesi: {np.mean(mean_distances):.4f}")

    # -------------------------
    # 2️⃣ KNN CLASSIFICATION
    # -------------------------
    knn = KNeighborsClassifier(
        n_neighbors=k,
        weights="distance",
        metric="euclidean"
    )

    knn.fit(X_scaled, y)

    probas = knn.predict_proba(X_scaled)[:, 1]
    y_pred = (probas >= FRAUD_THRESHOLD).astype(int)

    cm = confusion_matrix(y, y_pred)
    report = classification_report(y, y_pred, digits=4)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

    fraud_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1])
    print(f"Fraud Recall: {fraud_recall:.4f}")

print("\nAnaliz tamamlandı.")
# =============================
# SABİTLER