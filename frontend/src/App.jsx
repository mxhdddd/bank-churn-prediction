import React, { useState } from 'react';

export default function ChurnDashboard() {
  const [formData, setFormData] = useState({
    Age: 42,
    Tenure: 5,
    Balance: 50000,
    NumOfProducts: 2,
    CreditScore: 720,
    IsActiveMember: 1,
    HasCrCard: 1,
    EstimatedSalary: 80000,
    Geography_encoded: 0,
    Gender_encoded: 1,
  });

  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleChange = (e) => {
    const { name, value, type } = e.target;
    setFormData({
      ...formData,
      [name]: type === 'number' ? parseFloat(value) : parseInt(value),
    });
  };

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(formData),
      });

      if (!response.ok) throw new Error('Erreur API');
      const data = await response.json();
      setPrediction(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const getRiskColor = (riskLevel) => {
    if (riskLevel.includes('Faible')) return '#10b981';
    if (riskLevel.includes('Moyen')) return '#f59e0b';
    return '#ef4444';
  };

  const getChurnPercentage = (prob) => {
    return Math.round(prob * 100);
  };

  return (
    <div style={styles.container}>
      <style>{`
        * {
          margin: 0;
          padding: 0;
          box-sizing: border-box;
        }
        body {
          background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
          font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
      `}</style>

      {/* Header */}
      <div style={styles.header}>
        <h1 style={styles.title}>🏦 Bank Churn Prediction</h1>
        <p style={styles.subtitle}>Prédis si un client va quitter la banque</p>
      </div>

      <div style={styles.mainContent}>
        {/* Form */}
        <div style={styles.formCard}>
          <h2 style={styles.sectionTitle}>📋 Données du Client</h2>

          <div style={styles.gridForm}>
            {/* Âge */}
            <div style={styles.formGroup}>
              <label>Âge</label>
              <input
                type="number"
                name="Age"
                value={formData.Age}
                onChange={handleChange}
                min="18"
                max="100"
                style={styles.input}
              />
            </div>

            {/* Tenure */}
            <div style={styles.formGroup}>
              <label>Années de fidélité</label>
              <input
                type="number"
                name="Tenure"
                value={formData.Tenure}
                onChange={handleChange}
                min="0"
                max="10"
                style={styles.input}
              />
            </div>

            {/* Balance */}
            <div style={styles.formGroup}>
              <label>Solde du compte (€)</label>
              <input
                type="number"
                name="Balance"
                value={formData.Balance}
                onChange={handleChange}
                step="10000"
                style={styles.input}
              />
            </div>

            {/* Produits */}
            <div style={styles.formGroup}>
              <label>Nombre de produits</label>
              <select
                name="NumOfProducts"
                value={formData.NumOfProducts}
                onChange={handleChange}
                style={styles.input}
              >
                <option value={1}>1</option>
                <option value={2}>2</option>
                <option value={3}>3</option>
                <option value={4}>4</option>
              </select>
            </div>

            {/* Credit Score */}
            <div style={styles.formGroup}>
              <label>Score de crédit</label>
              <input
                type="number"
                name="CreditScore"
                value={formData.CreditScore}
                onChange={handleChange}
                min="300"
                max="900"
                style={styles.input}
              />
            </div>

            {/* Salaire estimé */}
            <div style={styles.formGroup}>
              <label>Salaire estimé (€)</label>
              <input
                type="number"
                name="EstimatedSalary"
                value={formData.EstimatedSalary}
                onChange={handleChange}
                step="10000"
                style={styles.input}
              />
            </div>

            {/* Active Member */}
            <div style={styles.formGroup}>
              <label>Membre actif</label>
              <select
                name="IsActiveMember"
                value={formData.IsActiveMember}
                onChange={handleChange}
                style={styles.input}
              >
                <option value={0}>Non</option>
                <option value={1}>Oui</option>
              </select>
            </div>

            {/* Carte crédit */}
            <div style={styles.formGroup}>
              <label>Possède une carte crédit</label>
              <select
                name="HasCrCard"
                value={formData.HasCrCard}
                onChange={handleChange}
                style={styles.input}
              >
                <option value={0}>Non</option>
                <option value={1}>Oui</option>
              </select>
            </div>

            {/* Géographie */}
            <div style={styles.formGroup}>
              <label>Pays</label>
              <select
                name="Geography_encoded"
                value={formData.Geography_encoded}
                onChange={handleChange}
                style={styles.input}
              >
                <option value={0}>🇫🇷 France</option>
                <option value={1}>🇩🇪 Germany</option>
                <option value={2}>🇪🇸 Spain</option>
              </select>
            </div>

            {/* Genre */}
            <div style={styles.formGroup}>
              <label>Genre</label>
              <select
                name="Gender_encoded"
                value={formData.Gender_encoded}
                onChange={handleChange}
                style={styles.input}
              >
                <option value={0}>Femme</option>
                <option value={1}>Homme</option>
              </select>
            </div>
          </div>

          <button
            onClick={handlePredict}
            disabled={loading}
            style={{
              ...styles.predictButton,
              opacity: loading ? 0.6 : 1,
              cursor: loading ? 'not-allowed' : 'pointer',
            }}
          >
            {loading ? '⏳ Prédiction en cours...' : '🔮 Prédire le Churn'}
          </button>

          {error && <div style={styles.error}>❌ Erreur: {error}</div>}
        </div>

        {/* Résultats */}
        {prediction && (
          <div style={styles.resultCard}>
            <h2 style={styles.sectionTitle}>📊 Résultats</h2>

            {/* Probabilité circulaire */}
            <div style={styles.resultContainer}>
              <div style={styles.circleContainer}>
                <svg style={styles.circle} viewBox="0 0 200 200">
                  <circle
                    cx="100"
                    cy="100"
                    r="90"
                    fill="none"
                    stroke="#e5e7eb"
                    strokeWidth="10"
                  />
                  <circle
                    cx="100"
                    cy="100"
                    r="90"
                    fill="none"
                    stroke={getRiskColor(prediction.risk_level)}
                    strokeWidth="10"
                    strokeDasharray={`${
                      (getChurnPercentage(prediction.churn_probability) / 100) *
                      565.48
                    } 565.48`}
                    strokeLinecap="round"
                  />
                  <text
                    x="100"
                    y="95"
                    textAnchor="middle"
                    fontSize="48"
                    fontWeight="bold"
                    fill={getRiskColor(prediction.risk_level)}
                  >
                    {getChurnPercentage(prediction.churn_probability)}%
                  </text>
                  <text
                    x="100"
                    y="125"
                    textAnchor="middle"
                    fontSize="16"
                    fill="#666"
                  >
                    Churn Risk
                  </text>
                </svg>
              </div>

              {/* Infos */}
              <div style={styles.infoBox}>
                <div style={styles.infoItem}>
                  <span style={styles.label}>Risque:</span>
                  <span style={{ color: getRiskColor(prediction.risk_level), fontWeight: 'bold', fontSize: '18px' }}>
                    {prediction.risk_level}
                  </span>
                </div>

                <div style={styles.infoItem}>
                  <span style={styles.label}>Verdict:</span>
                  <span style={{ fontSize: '18px', fontWeight: 'bold' }}>
                    {prediction.will_churn ? '⚠️ Risque de départ' : '✅ Fidèle'}
                  </span>
                </div>

                <div style={styles.infoItem}>
                  <span style={styles.label}>Recommandation:</span>
                  <span style={{ fontSize: '14px', marginTop: '8px' }}>
                    {prediction.recommendation}
                  </span>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

const styles = {
  container: {
    minHeight: '100vh',
    background: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
    padding: '40px 20px',
    fontFamily: 'Segoe UI, Tahoma, Geneva, Verdana, sans-serif',
  },
  header: {
    textAlign: 'center',
    marginBottom: '40px',
    color: 'white',
  },
  title: {
    fontSize: '48px',
    fontWeight: 'bold',
    marginBottom: '10px',
  },
  subtitle: {
    fontSize: '18px',
    opacity: 0.9,
  },
  mainContent: {
    maxWidth: '1200px',
    margin: '0 auto',
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: '30px',
  },
  formCard: {
    background: 'white',
    borderRadius: '12px',
    padding: '30px',
    boxShadow: '0 20px 60px rgba(0, 0, 0, 0.3)',
  },
  resultCard: {
    background: 'white',
    borderRadius: '12px',
    padding: '30px',
    boxShadow: '0 20px 60px rgba(0, 0, 0, 0.3)',
  },
  sectionTitle: {
    fontSize: '24px',
    fontWeight: 'bold',
    marginBottom: '20px',
    color: '#333',
  },
  gridForm: {
    display: 'grid',
    gridTemplateColumns: 'repeat(2, 1fr)',
    gap: '15px',
    marginBottom: '20px',
  },
  formGroup: {
    display: 'flex',
    flexDirection: 'column',
  },
  label: {
    fontSize: '14px',
    fontWeight: '600',
    marginBottom: '5px',
    color: '#555',
  },
  input: {
    padding: '10px',
    borderRadius: '6px',
    border: '2px solid #ddd',
    fontSize: '14px',
    fontFamily: 'inherit',
    transition: 'border-color 0.3s',
  },
  predictButton: {
    width: '100%',
    padding: '14px',
    fontSize: '16px',
    fontWeight: 'bold',
    color: 'white',
    background: 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
    border: 'none',
    borderRadius: '8px',
    cursor: 'pointer',
    transition: 'transform 0.2s',
  },
  error: {
    marginTop: '15px',
    padding: '12px',
    background: '#fee',
    color: '#c33',
    borderRadius: '6px',
    fontSize: '14px',
  },
  resultContainer: {
    display: 'flex',
    flexDirection: 'column',
    gap: '30px',
  },
  circleContainer: {
    display: 'flex',
    justifyContent: 'center',
  },
  circle: {
    width: '200px',
    height: '200px',
  },
  infoBox: {
    display: 'flex',
    flexDirection: 'column',
    gap: '20px',
  },
  infoItem: {
    display: 'flex',
    flexDirection: 'column',
    gap: '8px',
  },
};

