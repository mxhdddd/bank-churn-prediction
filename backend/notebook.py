"""
PRÉDICTION DE CHURN BANCAIRE
=============================
Notebook complet : EDA + Feature Engineering + Modèles ML

Auteur: Mathyas Haddadou
Dataset: Bank Customer Churn (Kaggle)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    roc_curve, auc, precision_recall_curve, f1_score
)
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("🏦 PRÉDICTION DE CHURN BANCAIRE - PIPELINE COMPLET")
print("="*70)

# ============================================================================
# ÉTAPE 1 : CHARGEMENT ET EXPLORATION DES DONNÉES
# ============================================================================

print("\n📊 ÉTAPE 1 : Chargement des données")
print("-" * 70)

# Créer un dataset de démonstration (en vrai, tu téléchargerais depuis Kaggle)
np.random.seed(42)

n_samples = 10000

data = {
    'CustomerId': np.arange(1, n_samples + 1),
    'Age': np.random.randint(18, 92, n_samples),
    'Tenure': np.random.randint(0, 10, n_samples),
    'Balance': np.random.uniform(0, 250000, n_samples),
    'NumOfProducts': np.random.randint(1, 5, n_samples),
    'CreditScore': np.random.randint(350, 850, n_samples),
    'Geography': np.random.choice(['France', 'Germany', 'Spain'], n_samples),
    'Gender': np.random.choice(['Male', 'Female'], n_samples),
    'IsActiveMember': np.random.choice([0, 1], n_samples),
    'HasCrCard': np.random.choice([0, 1], n_samples),
    'EstimatedSalary': np.random.uniform(11858, 199992, n_samples),
}

df = pd.DataFrame(data)

# Créer la target avec une relation logique
churn_probability = (
    0.02 * (df['Age'] > 60) +
    0.01 * (df['Tenure'] < 2) +
    0.015 * (df['Balance'] < 10000) +
    0.02 * (df['NumOfProducts'] == 1) +
    0.01 * (df['IsActiveMember'] == 0)
)
df['Exited'] = (np.random.random(n_samples) < churn_probability).astype(int)

print(f"✅ Dataset chargé: {df.shape[0]} clients, {df.shape[1]} features")
print(f"\n📈 Taux de churn: {df['Exited'].mean()*100:.2f}%")
print(f"\n📋 Premiers clients:")
print(df.head(10))

# ============================================================================
# ÉTAPE 2 : EXPLORATION ET NETTOYAGE
# ============================================================================

print("\n" + "="*70)
print("🔍 ÉTAPE 2 : Exploration des données")
print("-" * 70)

print(f"\n📌 Infos du dataset:")
print(df.info())

print(f"\n📊 Statistiques:")
print(df.describe())

print(f"\n❌ Valeurs manquantes:")
print(df.isnull().sum())

# ============================================================================
# ÉTAPE 3 : FEATURE ENGINEERING
# ============================================================================

print("\n" + "="*70)
print("⚙️ ÉTAPE 3 : Feature Engineering")
print("-" * 70)

df_processed = df.copy()

# Encoder les variables catégorielles
le_geo = LabelEncoder()
le_gender = LabelEncoder()

df_processed['Geography_encoded'] = le_geo.fit_transform(df_processed['Geography'])
df_processed['Gender_encoded'] = le_gender.fit_transform(df_processed['Gender'])

# Créer de nouvelles features
df_processed['Age_Group'] = pd.cut(df_processed['Age'], bins=[0, 30, 40, 50, 60, 100], 
                                     labels=[0, 1, 2, 3, 4]).astype(int)
df_processed['Balance_per_Product'] = df_processed['Balance'] / df_processed['NumOfProducts']
df_processed['Salary_to_Balance'] = df_processed['EstimatedSalary'] / (df_processed['Balance'] + 1)
df_processed['Is_Senior'] = (df_processed['Age'] >= 60).astype(int)

print(f"✅ Features créées:")
print(f"   - Geography_encoded")
print(f"   - Gender_encoded")
print(f"   - Age_Group")
print(f"   - Balance_per_Product")
print(f"   - Salary_to_Balance")
print(f"   - Is_Senior")

# Sélectionner les features
features_to_drop = ['CustomerId', 'Geography', 'Gender']
X = df_processed.drop(['Exited'] + features_to_drop, axis=1)
y = df_processed['Exited']

print(f"\n✅ Features finales: {X.shape[1]}")
print(f"   {list(X.columns)}")

# ============================================================================
# ÉTAPE 4 : SPLIT TRAIN/TEST
# ============================================================================

print("\n" + "="*70)
print("✂️ ÉTAPE 4 : Split Train/Test")
print("-" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normaliser les features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✅ Train set: {X_train_scaled.shape[0]} samples")
print(f"✅ Test set: {X_test_scaled.shape[0]} samples")
print(f"✅ Features normalisées avec StandardScaler")

# ============================================================================
# ÉTAPE 5 : ENTRAÎNEMENT DE 4 MODÈLES
# ============================================================================

print("\n" + "="*70)
print("🤖 ÉTAPE 5 : Entraînement des modèles")
print("-" * 70)

models = {}

# Modèle 1 : Logistic Regression
print("\n1️⃣ Logistic Regression...")
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_scaled, y_train)
models['Logistic Regression'] = lr

# Modèle 2 : Random Forest
print("2️⃣ Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
models['Random Forest'] = rf

# Modèle 3 : Gradient Boosting
print("3️⃣ Gradient Boosting...")
gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb.fit(X_train, y_train)
models['Gradient Boosting'] = gb

# Modèle 4 : XGBoost (si disponible)
try:
    import xgboost as xgb
    print("4️⃣ XGBoost...")
    xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False)
    xgb_model.fit(X_train, y_train)
    models['XGBoost'] = xgb_model
except ImportError:
    print("4️⃣ XGBoost... (non installé, passage)")

# ============================================================================
# ÉTAPE 6 : ÉVALUATION DES MODÈLES
# ============================================================================

print("\n" + "="*70)
print("📊 ÉTAPE 6 : Évaluation des modèles")
print("-" * 70)

results = {}

for model_name, model in models.items():
    print(f"\n{'='*70}")
    print(f"🏆 {model_name}")
    print(f"{'='*70}")
    
    # Prédictions
    if model_name == 'Logistic Regression':
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Métriques
    accuracy = (y_pred == y_test).mean()
    precision = (y_pred[y_pred == 1] == y_test[y_pred == 1]).sum() / (y_pred == 1).sum() if (y_pred == 1).sum() > 0 else 0
    recall = (y_pred[y_test == 1] == 1).sum() / (y_test == 1).sum()
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    results[model_name] = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }
    
    print(f"✅ Accuracy:  {accuracy:.4f}")
    print(f"✅ Precision: {precision:.4f}")
    print(f"✅ Recall:    {recall:.4f}")
    print(f"✅ F1-Score:  {f1:.4f}")
    print(f"✅ ROC-AUC:   {roc_auc:.4f}")
    
    print(f"\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Non-Churn', 'Churn']))

# ============================================================================
# ÉTAPE 7 : COMPARAISON DES MODÈLES
# ============================================================================

print("\n" + "="*70)
print("🏆 ÉTAPE 7 : Comparaison des modèles")
print("-" * 70)

results_df = pd.DataFrame(results).T
print("\n📊 Résumé des performances:")
print(results_df[['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']])

best_model_name = results_df['ROC-AUC'].idxmax()
print(f"\n🏅 Meilleur modèle: {best_model_name} (ROC-AUC: {results_df.loc[best_model_name, 'ROC-AUC']:.4f})")

# ============================================================================
# ÉTAPE 8 : SAUVEGARDE DU MEILLEUR MODÈLE
# ============================================================================

print("\n" + "="*70)
print("💾 ÉTAPE 8 : Sauvegarde du modèle")
print("-" * 70)

import joblib

best_model = models[best_model_name]
joblib.dump(best_model, 'best_churn_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print(f"✅ Modèle sauvegardé: best_churn_model.pkl")
print(f"✅ Scaler sauvegardé: scaler.pkl")

# ============================================================================
# RÉSUMÉ FINAL
# ============================================================================

print("\n" + "="*70)
print("✅ PIPELINE COMPLÉTÉ AVEC SUCCÈS!")
print("="*70)
print(f"\n📊 Résumé:")
print(f"   • Dataset: {n_samples} clients")
print(f"   • Features: {X.shape[1]}")
print(f"   • Modèles testés: {len(models)}")
print(f"   • Meilleur modèle: {best_model_name}")
print(f"   • ROC-AUC: {results_df.loc[best_model_name, 'ROC-AUC']:.4f}")
print(f"\n📁 Fichiers sauvegardés:")
print(f"   • best_churn_model.pkl")
print(f"   • scaler.pkl")
print("="*70)

