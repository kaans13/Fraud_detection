# ablation_extended.py

import pandas as pd
import numpy as np
import itertools

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# =============================
# PARAMETRELER
# =============================
DATA_PATH = "creditcard.csv"
TARGET = "Class"

TOP_K_RATIOS = [0.005, 0.01]  # %0.5 ve %1
CRITICAL_FEATURES = [
    "V4", "V5", "V12", "V10", "V14",
    "V17", "Time", "V11", "V19", "Amount"
]


# =============================
# FONKSİYONLAR
# =============================
def recall_at_k(y_true, scores, k_ratio):
    k = int(len(scores) * k_ratio)
    idx = np.argsort(scores)[::-1][:k]
    return y_true.iloc[idx].sum() / y_true.sum()


def train_and_score(X_train, X_test, y_train):
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train_s, y_train)
    scores = model.predict_proba(X_test_s)[:, 1]

    return scores


# =============================
# VERİ
# =============================
df = pd.read_csv(DATA_PATH)
df[TARGET] = df[TARGET].astype(int)

ALL_FEATURES = [c for c in df.columns if c != TARGET]

X = df[ALL_FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    stratify=y,
    random_state=42
)


# =============================
# BASELINE
# =============================
baseline_scores = train_and_score(X_train, X_test, y_train)

baseline = {
    f"recall@{int(k*100)}%": recall_at_k(y_test, baseline_scores, k)
    for k in TOP_K_RATIOS
}
baseline["mean_fraud_score"] = baseline_scores[y_test == 1].mean()


# =============================
# 1️⃣ TÜM KRİTİKLER ÇIKARILMIŞ
# =============================
remaining = [f for f in ALL_FEATURES if f not in CRITICAL_FEATURES]

scores_all_removed = train_and_score(
    X_train[remaining],
    X_test[remaining],
    y_train
)

all_removed_result = {
    "removed": "ALL_CRITICAL",
    "mean_fraud_score": scores_all_removed[y_test == 1].mean(),
    "delta_mean_fraud_score":
        scores_all_removed[y_test == 1].mean() - baseline["mean_fraud_score"]
}

for k in TOP_K_RATIOS:
    r = recall_at_k(y_test, scores_all_removed, k)
    all_removed_result[f"recall@{int(k*100)}%"] = r
    all_removed_result[f"delta_recall@{int(k*100)}%"] = (
        r - baseline[f"recall@{int(k*100)}%"]
    )


# =============================
# 2️⃣ İKİLİ ABLATION
# =============================
pair_results = []

for f1, f2 in itertools.combinations(CRITICAL_FEATURES, 2):
    remaining = [f for f in ALL_FEATURES if f not in (f1, f2)]

    scores = train_and_score(
        X_train[remaining],
        X_test[remaining],
        y_train
    )

    row = {
        "removed": f"{f1} + {f2}",
        "mean_fraud_score": scores[y_test == 1].mean(),
        "delta_mean_fraud_score":
            scores[y_test == 1].mean() - baseline["mean_fraud_score"]
    }

    for k in TOP_K_RATIOS:
        r = recall_at_k(y_test, scores, k)
        row[f"recall@{int(k*100)}%"] = r
        row[f"delta_recall@{int(k*100)}%"] = (
            r - baseline[f"recall@{int(k*100)}%"]
        )

    pair_results.append(row)


# =============================
# SONUÇLAR
# =============================
results_df = pd.DataFrame(pair_results)
results_df = results_df.sort_values("delta_recall@1%", ascending=True)

results_df.to_csv("pairwise_ablation_results.csv", index=False)

pd.DataFrame([all_removed_result]).to_csv(
    "all_critical_removed_result.csv", index=False
)

print("ABLATION GENİŞLETİLDİ")
print("En yıkıcı ikililer:")
print(results_df.head(10))
print("\nTüm kritikler çıkarıldığında:")
print(all_removed_result)
