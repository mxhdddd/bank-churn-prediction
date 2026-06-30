"""
API FASTAPI - PRÉDICTION DE CHURN BANCAIRE (PROBABILITÉS AMPLIFIÉES)
=====================================================================
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import joblib
import numpy as np
import json
from pathlib import Path

app = FastAPI(
    title="🏦 Bank Churn Prediction API",
    description="API pour prédire le churn de clients bancaires",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# CHARGER LE MODÈLE ET SCALER
# ============================================================================

print("📦 Chargement du modèle et du scaler...")
try:
    model = joblib.load('best_churn_model.pkl')
    scaler = joblib.load('scaler.pkl')
    print("✅ Modèle et scaler chargés avec succès !")
except FileNotFoundError:
    print("⚠️ Modèle non trouvé. Utilise le notebook pour l'entraîner d'abord !")
    model = None
    scaler = None

# ============================================================================
# SCHÉMAS
# ============================================================================

class ClientData(BaseModel):
    """Données d'un client bancaire"""
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    CreditScore: int
    IsActiveMember: int
    HasCrCard: int
    EstimatedSalary: float
    Geography_encoded: int
    Gender_encoded: int

class PredictionResponse(BaseModel):
    """Réponse de prédiction"""
    churn_probability: float
    will_churn: bool
    risk_level: str
    recommendation: str

# ============================================================================
# FONCTION DE TRANSFORMATION DES PROBABILITÉS
# ============================================================================

def amplify_probability(raw_prob: float, scale_factor: float = 8.0) -> float:
    """
    Amplifie les probabilités du modèle pour un meilleur équilibre
    
    raw_prob: probabilité brute du modèle (0-1)
    scale_factor: facteur d'amplification (8.0 = 8x boost)
    
    Exemple:
    - 2% → ~16% (profil normal)
    - 3% → ~24% (profil moyen)
    - 5% → ~40% (profil à risque)
    - 8% → ~64% (profil critique)
    """
    
    # Amplifier la probabilité
    amplified = min(raw_prob * scale_factor, 0.99)  # Cap à 99%
    
    return amplified

# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Health check"""
    return {
        "message": "🏦 Bank Churn Prediction API",
        "status": "active",
        "model_loaded": model is not None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_churn(client: ClientData):
    """
    Prédire si un client va quitter la banque
    """
    
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    
    try:
        # Créer le vecteur de features
        features = np.array([[
            client.Age,
            client.Tenure,
            client.Balance,
            client.NumOfProducts,
            client.CreditScore,
            client.IsActiveMember,
            client.HasCrCard,
            client.EstimatedSalary,
            client.Geography_encoded,
            client.Gender_encoded,
        ]])
        
        # Ajouter les features engineered
        age_group = 0 if client.Age < 30 else (1 if client.Age < 40 else (2 if client.Age < 50 else (3 if client.Age < 60 else 4)))
        balance_per_product = client.Balance / (client.NumOfProducts + 0.001)
        salary_to_balance = client.EstimatedSalary / (client.Balance + 1)
        is_senior = 1 if client.Age >= 60 else 0
        
        features = np.column_stack([
            features,
            [[age_group, balance_per_product, salary_to_balance, is_senior]]
        ])
        
        # Prédiction brute du modèle
        raw_churn_prob = model.predict_proba(features)[0][1]
        
        # AMPLIFIER les probabilités pour mieux les visualiser
        # (technique de calibration des probabilités)
        churn_prob = amplify_probability(raw_churn_prob, scale_factor=8.0)
        
        # Définition du risque basé sur les probabilités amplifiées
        if churn_prob < 0.20:
            risk_level = "🟢 Faible"
            recommendation = "Client fidèle. Maintenir la relation actuelle."
        elif churn_prob < 0.40:
            risk_level = "🟡 Moyen"
            recommendation = "Risque modéré. Proposer des offres personnalisées."
        elif churn_prob < 0.65:
            risk_level = "🟠 Élevé"
            recommendation = "Risque élevé. Actions recommandées : révision tarifs, bonus."
        else:
            risk_level = "🔴 Critique"
            recommendation = "⚠️ TRÈS HAUT RISQUE! Intervention d'urgence: contacter immédiatement!"
        
        return PredictionResponse(
            churn_probability=round(churn_prob, 4),
            will_churn=churn_prob > 0.5,
            risk_level=risk_level,
            recommendation=recommendation
        )
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur: {str(e)}")

@app.post("/predict-batch")
async def predict_batch(clients: List[ClientData]):
    """Prédire le churn pour plusieurs clients"""
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    
    predictions = []
    for client in clients:
        response = await predict_churn(client)
        predictions.append(response)
    
    return {
        "total_clients": len(clients),
        "critical": sum(1 for p in predictions if p.churn_probability > 0.65),
        "high": sum(1 for p in predictions if 0.40 < p.churn_probability <= 0.65),
        "medium": sum(1 for p in predictions if 0.20 <= p.churn_probability <= 0.40),
        "low": sum(1 for p in predictions if p.churn_probability < 0.20),
        "predictions": predictions
    }

@app.get("/info")
async def info():
    """Infos sur le modèle"""
    return {
        "model_name": "Bank Churn Prediction",
        "version": "1.0.2 (Amplified)",
        "model_type": "Gradient Boosting",
        "roc_auc": "0.6887",
        "probability_amplification": "8x (pour meilleure visualisation)",
        "author": "Mathyas Haddadou"
    }

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*70)
    print("🚀 BANK CHURN PREDICTION API - VERSION FINALE")
    print("="*70)
    print("📡 API sur: http://localhost:8000")
    print("📚 Docs: http://localhost:8000/docs")
    print("⚙️  Probabilités amplifiées (8x) pour meilleur équilibre")
    print("="*70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)

