import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, auc, f1_score
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("GELİŞMİŞ FRAUD DETECTION SİSTEMİ v2.0")
print("Mahalle Denetimi + Dinamik Eşikler + Çoklu Koruma Katmanları")
print("="*80)

# ==================== VERİ YÜKLEME ====================
df = pd.read_csv('creditcard.csv')

print(f"\n📊 Dataset Bilgileri:")
print(f"   Toplam İşlem: {len(df):,}")
print(f"   Fraud: {df['Class'].sum()} (%{df['Class'].sum()/len(df)*100:.3f})")
print(f"   Normal: {(df['Class']==0).sum()} (%{(df['Class']==0).sum()/len(df)*100:.3f})")

# ==================== ÖZELLİK MÜHENDİSLİĞİ ====================
print("\n" + "="*80)
print("ÖZELLİK MÜHENDİSLİĞİ")
print("="*80)

X_original = df.drop('Class', axis=1).copy()
y = df['Class'].copy()

# Temel ölçeklendirme
scaler = StandardScaler()
X_scaled = X_original.copy()
X_scaled['Amount'] = scaler.fit_transform(X_original[['Amount']])
if 'Time' in X_scaled.columns:
    X_scaled['Time'] = scaler.fit_transform(X_original[['Time']])

# Zaman bazlı özellikler
print("\n🕒 Temporal features...")
if 'Time' in X_scaled.columns:
    X_scaled['Hour'] = (X_original['Time'] % (24*3600)) / 3600
    X_scaled['IsNight'] = ((X_scaled['Hour'] >= 22) | (X_scaled['Hour'] <= 6)).astype(int)
    X_scaled['DayOfWeek'] = ((X_original['Time'] / (24*3600)) % 7).astype(int)
    X_scaled['IsWeekend'] = (X_scaled['DayOfWeek'] >= 5).astype(int)

# Feature Interaction (en önemli V değişkenleri arası)
print("🔗 Feature interactions...")
important_v = ['V1', 'V3', 'V4', 'V10', 'V12', 'V14', 'V17']
for i in range(len(important_v)):
    for j in range(i+1, min(i+3, len(important_v))):
        f1, f2 = important_v[i], important_v[j]
        X_scaled[f'{f1}_x_{f2}'] = X_scaled[f1] * X_scaled[f2]

# Amount bazlı özellikler
print("💰 Amount features...")
X_scaled['Amount_Log'] = np.log1p(X_original['Amount'])
X_scaled['Amount_Sqrt'] = np.sqrt(X_original['Amount'])
X_scaled['Is_High_Amount'] = (X_original['Amount'] > X_original['Amount'].quantile(0.95)).astype(int)
X_scaled['Is_Low_Amount'] = (X_original['Amount'] < X_original['Amount'].quantile(0.05)).astype(int)

print(f"✓ Özellik sayısı: {X_scaled.shape[1]} (orijinal: {X_original.shape[1]})")

# ==================== BASE MODEL TANIMLAMA ====================
print("\n" + "="*80)
print("BASE MODELLER")
print("="*80)

scale_pos_weight = (y == 0).sum() / (y == 1).sum()

xgb_base = XGBClassifier(
    n_estimators=200,
    max_depth=7,
    learning_rate=0.03,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    tree_method='hist',
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    min_child_weight=5
)

mlp_base = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64, 32),
    activation='relu',
    solver='adam',
    alpha=0.005,
    batch_size=512,
    learning_rate='adaptive',
    max_iter=400,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=20,
    random_state=42
)

lr_base = LogisticRegression(
    penalty='elasticnet',
    C=0.05,
    solver='saga',
    l1_ratio=0.5,
    class_weight='balanced',
    max_iter=2000,
    random_state=42
)

print("✓ XGBoost, MLP, ElasticNet LogReg hazır")

# ==================== OUT-OF-FOLD PREDICTIONS ====================
print("\n" + "="*80)
print("CROSS-VALIDATION (VERİ SIZINTISI KORUNMASI)")
print("="*80)

n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
X_meta = np.zeros((len(X_scaled), 3))

print(f"\n{n_splits}-Fold Cross-Validation başlıyor...\n")

# XGBoost + Kalibrasyon
print("1/3 - XGBoost + Isotonic Calibration...")
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y)):
    xgb_fold = CalibratedClassifierCV(xgb_base, method='isotonic', cv=3)
    xgb_fold.fit(X_scaled.iloc[train_idx], y.iloc[train_idx])
    X_meta[val_idx, 0] = xgb_fold.predict_proba(X_scaled.iloc[val_idx])[:, 1]

xgb_roc = roc_auc_score(y, X_meta[:, 0])
precision, recall, _ = precision_recall_curve(y, X_meta[:, 0])
xgb_pr = auc(recall, precision)
print(f"   ✓ ROC-AUC: {xgb_roc:.4f} | PR-AUC: {xgb_pr:.4f}")

# MLP + Kalibrasyon
print("\n2/3 - MLP + Isotonic Calibration...")
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y)):
    mlp_fold = CalibratedClassifierCV(mlp_base, method='isotonic', cv=3)
    mlp_fold.fit(X_scaled.iloc[train_idx], y.iloc[train_idx])
    X_meta[val_idx, 1] = mlp_fold.predict_proba(X_scaled.iloc[val_idx])[:, 1]

mlp_roc = roc_auc_score(y, X_meta[:, 1])
precision, recall, _ = precision_recall_curve(y, X_meta[:, 1])
mlp_pr = auc(recall, precision)
print(f"   ✓ ROC-AUC: {mlp_roc:.4f} | PR-AUC: {mlp_pr:.4f}")

# Logistic Regression + Kalibrasyon
print("\n3/3 - Logistic Regression + Isotonic Calibration...")
for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y)):
    lr_fold = CalibratedClassifierCV(lr_base, method='isotonic', cv=3)
    lr_fold.fit(X_scaled.iloc[train_idx], y.iloc[train_idx])
    X_meta[val_idx, 2] = lr_fold.predict_proba(X_scaled.iloc[val_idx])[:, 1]

lr_roc = roc_auc_score(y, X_meta[:, 2])
precision, recall, _ = precision_recall_curve(y, X_meta[:, 2])
lr_pr = auc(recall, precision)
print(f"   ✓ ROC-AUC: {lr_roc:.4f} | PR-AUC: {lr_pr:.4f}")

# ==================== AĞIRLIKLI OYLAMA ====================
print("\n" + "="*80)
print("AĞIRLIKLI OYLAMA (PR-AUC Tabanlı)")
print("="*80)

weights = np.array([xgb_pr, mlp_pr, lr_pr])
weights = weights / weights.sum()

print(f"\nModel Ağırlıkları:")
print(f"  XGBoost:  {weights[0]:.3f}")
print(f"  MLP:      {weights[1]:.3f}")
print(f"  LogReg:   {weights[2]:.3f}")

weighted_scores = X_meta @ weights

# ==================== MAHALLE DENETİMİ (LOF) ====================
print("\n" + "="*80)
print("MAHALLE DENETİMİ (Local Outlier Factor)")
print("="*80)

print("\n🏘️  Komşu tabanlı anomali tespiti...")
lof_scores = np.zeros(len(X_scaled))

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y)):
    lof_detector = LocalOutlierFactor(
        n_neighbors=20,
        contamination=0.1,
        novelty=True,
        n_jobs=-1
    )
    lof_detector.fit(X_scaled.iloc[train_idx])
    scores = lof_detector.score_samples(X_scaled.iloc[val_idx])
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
    lof_scores[val_idx] = scores_norm

print(f"✓ LOF skorları hazır (1=normal komşular, 0=izole)")

# ==================== ISOLATION FOREST ====================
print("\n" + "="*80)
print("ISOLATION FOREST (Global Anomaly)")
print("="*80)

print("\n🌳 Global anomali tespiti...")
iso_scores = np.zeros(len(X_scaled))

for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y)):
    iso_fold = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination=float(df['Class'].sum()) / len(df),
        random_state=42 + fold_idx,
        n_jobs=-1
    )
    iso_fold.fit(X_scaled.iloc[train_idx])
    scores = iso_fold.score_samples(X_scaled.iloc[val_idx])
    scores_norm = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
    iso_scores[val_idx] = scores_norm

print(f"✓ Isolation Forest skorları hazır")

# ==================== DİNAMİK EŞİK + KORUMA MEKANİZMASI ====================
print("\n" + "="*80)
print("DİNAMİK EŞİK + ÇOKLU KORUMA KATMANLARI")
print("="*80)

# Amount normalize
amount_norm = (X_original['Amount'] - X_original['Amount'].min()) / \
              (X_original['Amount'].max() - X_original['Amount'].min() + 1e-10)

# Dinamik eşik hesaplama
# Yüksek LOF/ISO skoru = normal davranış = yüksek eşik (daha zor fraud damgası)
base_threshold = 0.50
dynamic_thresholds = base_threshold + (
    0.05 * lof_scores +        # İyi komşuları var = eşiği artır
    0.03 * iso_scores -        # Global'de normal = eşiği artır
    0.15 * amount_norm         # Yüksek tutar = eşiği azalt (daha hassas)
)
dynamic_thresholds = np.clip(dynamic_thresholds, 0.10, 0.45)
print(f"\n⚖️  Dinamik Eşik İstatistikleri:")
print(f"   Min: {dynamic_thresholds.min():.3f}")
print(f"   Max: {dynamic_thresholds.max():.3f}")
print(f"   Ortalama: {dynamic_thresholds.mean():.3f}")

# Final skorlara koruma katmanları uygula
final_scores = weighted_scores.copy()

# Katman 1: Mahalle koruması (iyi komşuları olanları koru)
neighborhood_protected = lof_scores > 0.9
final_scores[neighborhood_protected] *= 0.9

# Katman 2: Global normallik koruması
global_protected = iso_scores > 0.7
final_scores[global_protected] *= 0.9

# Katman 3: Düşük tutar koruması (küçük işlemler genelde masum)
low_amount = X_original['Amount'] < X_original['Amount'].quantile(0.25)
final_scores[low_amount] *= 0.9

print(f"\n🛡️  Koruma İstatistikleri:")
print(f"   Mahalle koruması:  {neighborhood_protected.sum():,} işlem")
print(f"   Global koruma:     {global_protected.sum():,} işlem")
print(f"   Düşük tutar:       {low_amount.sum():,} işlem")
print(f"   Toplam korunan:    {(neighborhood_protected | global_protected | low_amount).sum():,} işlem")

# Binary predictions (dinamik eşiklerle)
y_pred_dynamic = (final_scores >= dynamic_thresholds).astype(int)

# Sabit eşikle de test et (karşılaştırma için)
y_pred_fixed = (final_scores >= 0.5).astype(int)

# ==================== PERFORMANS ANALİZİ ====================
print("\n" + "="*80)
print("PERFORMANS SONUÇLARI")
print("="*80)

# Dinamik eşik sonuçları
cm_dynamic = confusion_matrix(y, y_pred_dynamic)
roc_auc = roc_auc_score(y, final_scores)
precision_arr, recall_arr, _ = precision_recall_curve(y, final_scores)
pr_auc_final = auc(recall_arr, precision_arr)

print(f"\n📊 Genel Metrikler:")
print(f"   ROC-AUC:  {roc_auc:.4f}")
print(f"   PR-AUC:   {pr_auc_final:.4f}")

print(f"\n📋 Confusion Matrix (Dinamik Eşik):")
print(cm_dynamic)
print(f"\n   True Negatives:   {cm_dynamic[0,0]:,}")
print(f"   False Positives:  {cm_dynamic[0,1]:,} ⚠️")
print(f"   False Negatives:  {cm_dynamic[1,0]:,} 🚨")
print(f"   True Positives:   {cm_dynamic[1,1]:,}")

fraud_recall = cm_dynamic[1,1] / (cm_dynamic[1,1] + cm_dynamic[1,0])
fraud_precision = cm_dynamic[1,1] / (cm_dynamic[1,1] + cm_dynamic[0,1]) if (cm_dynamic[1,1] + cm_dynamic[0,1]) > 0 else 0
fp_rate = cm_dynamic[0,1] / (cm_dynamic[0,0] + cm_dynamic[0,1])
f1 = f1_score(y, y_pred_dynamic)

print(f"\n🎯 Kritik Metrikler:")
print(f"   Fraud Recall:       {fraud_recall:.2%}")
print(f"   Fraud Precision:    {fraud_precision:.2%}")
print(f"   F1-Score:           {f1:.4f}")
print(f"   False Positive Rate: {fp_rate:.4%}")

# Sabit eşik ile karşılaştırma
cm_fixed = confusion_matrix(y, y_pred_fixed)
print(f"\n📊 Karşılaştırma (Sabit Eşik 0.5 vs Dinamik):")
print(f"   Sabit FP:   {cm_fixed[0,1]:,}")
print(f"   Dinamik FP: {cm_dynamic[0,1]:,} ({(cm_fixed[0,1]-cm_dynamic[0,1])/cm_fixed[0,1]*100:.1f}% iyileşme)")
print(f"   Sabit FN:   {cm_fixed[1,0]:,}")
print(f"   Dinamik FN: {cm_dynamic[1,0]:,}")

# ==================== DETAYLI RAPOR ====================
print("\n" + "="*80)
print("DETAYLI CLASSIFICATION REPORT")
print("="*80)
print(classification_report(y, y_pred_dynamic, target_names=['Normal', 'Fraud'], digits=4))

# ==================== FİNAL MODEL EĞİTİMİ ====================
print("\n" + "="*80)
print("PRODUCTION MODELLERİ EĞİTİLİYOR")
print("="*80)

print("\n📚 Tüm veri ile eğitim...")

xgb_final = CalibratedClassifierCV(xgb_base, method='isotonic', cv=3)
mlp_final = CalibratedClassifierCV(mlp_base, method='isotonic', cv=3)
lr_final = CalibratedClassifierCV(lr_base, method='isotonic', cv=3)

xgb_final.fit(X_scaled, y)
mlp_final.fit(X_scaled, y)
lr_final.fit(X_scaled, y)

lof_final = LocalOutlierFactor(n_neighbors=20, contamination=0.1, novelty=True, n_jobs=-1)
lof_final.fit(X_scaled)

iso_final = IsolationForest(
    n_estimators=200, max_samples=256,
    contamination=float(df['Class'].sum())/len(df),
    random_state=42, n_jobs=-1
)
iso_final.fit(X_scaled)

print("✓ Production modeller hazır!")

# ==================== TAHMİN FONKSİYONU ====================
print("\n" + "="*80)
print("PRODUCTION TAHMİN FONKSİYONU")
print("="*80)

print('''
def predict_fraud_advanced(new_data, return_details=False):
    """
    Gelişmiş fraud detection - Mahalle denetimi + Dinamik eşik
    
    Parameters:
    -----------
    new_data : DataFrame
        Tahmin yapılacak işlemler
    return_details : bool
        Detaylı analiz bilgisi
    
    Returns:
    --------
    predictions : array
        0 (Normal) veya 1 (Fraud)
    risk_scores : array
        Risk skorları (0-1)
    details : dict (opsiyonel)
        Detaylı bilgiler
    """
    # Özellik mühendisliği
    X_new = new_data.copy()
    X_new['Amount'] = scaler.transform(new_data[['Amount']])
    
    if 'Time' in X_new.columns:
        X_new['Time'] = scaler.transform(new_data[['Time']])
        X_new['Hour'] = (new_data['Time'] % (24*3600)) / 3600
        X_new['IsNight'] = ((X_new['Hour'] >= 22) | (X_new['Hour'] <= 6)).astype(int)
        X_new['DayOfWeek'] = ((new_data['Time'] / (24*3600)) % 7).astype(int)
        X_new['IsWeekend'] = (X_new['DayOfWeek'] >= 5).astype(int)
    
    # Feature interactions
    for i in range(len(important_v)):
        for j in range(i+1, min(i+3, len(important_v))):
            f1, f2 = important_v[i], important_v[j]
            X_new[f'{f1}_x_{f2}'] = X_new[f1] * X_new[f2]
    
    X_new['Amount_Log'] = np.log1p(new_data['Amount'])
    X_new['Amount_Sqrt'] = np.sqrt(new_data['Amount'])
    X_new['Is_High_Amount'] = (new_data['Amount'] > new_data['Amount'].quantile(0.95)).astype(int)
    X_new['Is_Low_Amount'] = (new_data['Amount'] < new_data['Amount'].quantile(0.05)).astype(int)
    
    # Model tahminleri
    xgb_pred = xgb_final.predict_proba(X_new)[:, 1]
    mlp_pred = mlp_final.predict_proba(X_new)[:, 1]
    lr_pred = lr_final.predict_proba(X_new)[:, 1]
    
    # Ağırlıklı skor
    weighted = xgb_pred * weights[0] + mlp_pred * weights[1] + lr_pred * weights[2]
    
    # Mahalle denetimi
    lof_score = lof_final.score_samples(X_new)
    lof_norm = (lof_score - lof_score.min()) / (lof_score.max() - lof_score.min() + 1e-10)
    
    # Global anomaly
    iso_score = iso_final.score_samples(X_new)
    iso_norm = (iso_score - iso_score.min()) / (iso_score.max() - iso_score.min() + 1e-10)
    
    # Koruma katmanları
    final_scores = weighted.copy()
    final_scores[lof_norm > 0.7] *= 0.6
    final_scores[iso_norm > 0.7] *= 0.7
    final_scores[new_data['Amount'] < new_data['Amount'].quantile(0.25)] *= 0.8
    
    # Dinamik eşik
    amount_norm = (new_data['Amount'] - new_data['Amount'].min()) / \
                  (new_data['Amount'].max() - new_data['Amount'].min() + 1e-10)
    dynamic_thresh = 0.50 + 0.20 * lof_norm + 0.15 * iso_norm - 0.15 * amount_norm
    dynamic_thresh = np.clip(dynamic_thresh, 0.30, 0.80)
    
    # Final predictions
    predictions = (final_scores >= dynamic_thresh).astype(int)
    
    if return_details:
        details = {
            'xgb_score': xgb_pred,
            'mlp_score': mlp_pred,
            'lr_score': lr_pred,
            'lof_score': lof_norm,
            'iso_score': iso_norm,
            'weighted_score': weighted,
            'final_score': final_scores,
            'dynamic_threshold': dynamic_thresh,
            'neighborhood_protected': lof_norm > 0.7,
            'global_protected': iso_norm > 0.7
        }
        return predictions, final_scores, details
    
    return predictions, final_scores

# Kullanım:
# predictions, risk_scores = predict_fraud_advanced(new_transactions)
# predictions, scores, details = predict_fraud_advanced(new_transactions, return_details=True)
''')

# ==================== MODEL KAYDETME ====================
print("\n" + "="*80)
print("MODEL KAYDETME")
print("="*80)
print('''
import joblib

# Sistemi kaydet
joblib.dump({
    'xgb_final': xgb_final,
    'mlp_final': mlp_final,
    'lr_final': lr_final,
    'lof_final': lof_final,
    'iso_final': iso_final,
    'scaler': scaler,
    'weights': weights,
    'important_v': important_v
}, 'fraud_detection_system.pkl')

# Yükleme
system = joblib.load('fraud_detection_system.pkl')
''')

# ==================== ÖZET ====================
print("\n" + "="*80)
print("✅ SİSTEM HAZIR")
print("="*80)

print(f'''
🎯 Sistem Özellikleri:
   ✓ 3 Kalibre Edilmiş Model (XGBoost, MLP, ElasticNet)
   ✓ PR-AUC Tabanlı Ağırlıklı Oylama
   ✓ Mahalle Denetimi (LOF) - Komşulara bakarak karar
   ✓ Global Anomali Tespiti (Isolation Forest)
   ✓ Dinamik Eşik Sistemi - Her işlem için özel baraj
   ✓ Çoklu Koruma Katmanları
   ✓ Feature Engineering (Temporal + Interaction + Amount)

📊 Final Performans:
   ROC-AUC: {roc_auc:.4f}
   PR-AUC:  {pr_auc_final:.4f}
   Fraud Recall: {fraud_recall:.2%}
   Fraud Precision: {fraud_precision:.2%}
   False Positive Rate: {fp_rate:.4%}
   F1-Score: {f1:.4f}

🛡️  Koruma:
   {(neighborhood_protected | global_protected | low_amount).sum():,} işlem korundu
   {cm_dynamic[0,1]:,} False Positive (Sabit eşiğe göre %{(cm_fixed[0,1]-cm_dynamic[0,1])/cm_fixed[0,1]*100:.1f} iyileşme)

💡 Veri Sızıntısı Koruması:
   ✓ StratifiedKFold ile OOF predictions
   ✓ Her model ayrı fold'larda eğitildi
   ✓ Kalibrasyon bile cross-validation içinde
''')