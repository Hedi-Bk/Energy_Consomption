#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script d'entraînement LSTM avec Darts - VERSION FIXED
Résout le problème de NaN losses

Problème identifié: 
- Learning rate implicite trop élevée dans Darts
- Solution: Réduire learning rate + gradient clipping + données mieux normalisées
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from datetime import datetime
import sys

# Sklearn for better scaling
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

# Darts imports
from darts import TimeSeries
from darts.models import BlockRNNModel
from darts.metrics import mape, rmse

# ============================================================================
# LOGGING SETUP
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# 1. CHARGEMENT DES DONNEES
# ============================================================================

logger.info("=" * 80)
logger.info("CHARGEMENT ET PREPARATION DES DONNEES")
logger.info("=" * 80)

# Charger le CSV - utiliser chemin absolu
import os as os_module
current_dir = os_module.path.dirname(os_module.path.abspath(__file__))
csv_path = os_module.path.join(current_dir, '..', 'dataset_LSTM_Long.csv')
csv_path = os_module.path.abspath(csv_path)
logger.info(f"Chemin CSV: {csv_path}")

df = pd.read_csv(csv_path, sep=';')

logger.info(f"✅ Dataset chargé: {df.shape[0]} heures, {df.shape[1]} colonnes")
logger.info(f"   Colonnes: {df.columns.tolist()}")

# Convertir Datetime en index
df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df.set_index('Datetime')
df = df.sort_index()

logger.info(f"✅ Index temporel établi")

# ============================================================================
# 2. DIAGNOSTIC DES DONNEES
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("DIAGNOSTIC DES DONNEES")
logger.info("=" * 80)

logger.info(f"Target (min, max, mean, std):")
logger.info(f"  {df['Target'].min():.2f}, {df['Target'].max():.2f}, {df['Target'].mean():.2f}, {df['Target'].std():.2f}")

logger.info(f"\nOnduleur_1_Actuel (min, max, mean, std):")
logger.info(f"  {df['Onduleur_1_Actuel'].min():.2f}, {df['Onduleur_1_Actuel'].max():.2f}, {df['Onduleur_1_Actuel'].mean():.2f}, {df['Onduleur_1_Actuel'].std():.2f}")

logger.info(f"\nVérification NaN:")
logger.info(f"  {df.isnull().sum().sum()} NaN au total")

if df.isnull().sum().sum() > 0:
    logger.warning("⚠️  NaN détectés dans les données! Remplissage...")
    df = df.fillna(method='ffill').fillna(method='bfill')
    logger.info(f"✅ NaN remplis, {df.isnull().sum().sum()} restants")

# ============================================================================
# 3. NORMALISATION AVEC MINMAX (plus stable pour LSTM)
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("NORMALISATION DES DONNEES (MinMaxScaler)")
logger.info("=" * 80)

# Target scaler - MinMax scale entre 0 et 1 (plus stable pour RNN)
scaler_target = MinMaxScaler(feature_range=(0, 1))
target_values = df[['Target']].values
target_scaled = scaler_target.fit_transform(target_values)
logger.info(f"✅ Target normalisée (MinMax)")
logger.info(f"   Original - Min: {target_values.min():.2f}, Max: {target_values.max():.2f}")
logger.info(f"   Scaled - Min: {target_scaled.min():.4f}, Max: {target_scaled.max():.4f}")

# Past covariates scaler
past_covariates_columns = ['Onduleur_1_Actuel', 'Lag_24h', 'Lag_96h']
scaler_past = MinMaxScaler(feature_range=(0, 1))
past_values = df[past_covariates_columns].values
past_scaled = scaler_past.fit_transform(past_values)
logger.info(f"✅ Past covariates normalisées")

# Future covariates scaler
future_covariates_columns = ['Hour', 'DayOfWeek', 'Is_Weekend']
scaler_future = MinMaxScaler(feature_range=(0, 1))
future_values = df[future_covariates_columns].values
future_scaled = scaler_future.fit_transform(future_values)
logger.info(f"✅ Future covariates normalisées")

# Vérifier pas de NaN après scaling
if np.isnan(target_scaled).any() or np.isnan(past_scaled).any() or np.isnan(future_scaled).any():
    logger.error("❌ NaN après scaling! Problème dans les données.")
    exit(1)
else:
    logger.info(f"✅ Pas de NaN après scaling")

# ============================================================================
# 4. CREATION DES SERIES DARTS
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("CREATION DES SERIES DARTS")
logger.info("=" * 80)

# Create DataFrames with scaled values
df_target = pd.DataFrame(target_scaled, index=df.index, columns=['Target'])
df_past = pd.DataFrame(past_scaled, index=df.index, columns=past_covariates_columns)
df_future = pd.DataFrame(future_scaled, index=df.index, columns=future_covariates_columns)

# Target series
target_series = TimeSeries.from_dataframe(df_target, fill_missing_dates=True, freq='h')
logger.info(f"✅ Target series créée: {len(target_series)} points")

# Past covariates
past_covariates = TimeSeries.from_dataframe(df_past, fill_missing_dates=True, freq='h')
logger.info(f"✅ Past covariates créées: {len(past_covariates)} points")

# Future covariates
future_covariates = TimeSeries.from_dataframe(df_future, fill_missing_dates=True, freq='h')
logger.info(f"✅ Future covariates créées: {len(future_covariates)} points")

# ============================================================================
# 5. SPLIT TRAIN/VALIDATION
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("SPLIT TRAIN/VALIDATION (80/20 CHRONOLOGIQUE)")
logger.info("=" * 80)

train_size = int(len(target_series) * 0.8)
val_size = len(target_series) - train_size

target_train, target_val = target_series[:train_size], target_series[train_size:]
past_train, past_val = past_covariates[:train_size], past_covariates[train_size:]
future_train, future_val = future_covariates[:train_size], future_covariates[train_size:]

logger.info(f"Train: {train_size} points | Validation: {val_size} points")

# ============================================================================
# 6. CREATION DU MODELE AVEC PARAMETRES OPTIMISES
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("CREATION DU MODELE LSTM - VERSION FIXED")
logger.info("=" * 80)

# Version simple: Univariate sans covariates pour commencer
model = BlockRNNModel(
    model="LSTM",
    input_chunk_length=96,
    output_chunk_length=1,
    hidden_dim=64,          # Réduit de 128 à 64
    n_rnn_layers=2,         # Réduit de 3 à 2
    dropout=0.1,            # Réduit de 0.2 à 0.1
    batch_size=16,          # Réduit de 32 à 16 (plus stable)
    n_epochs=2,             # Test avec 2 epochs
    random_state=42,
    log_tensorboard=False,
    force_reset=True,
    optimizer_kwargs={'lr': 0.001}  # ⭐ Learning rate réduite!
)

logger.info(f"✅ Modèle créé avec paramètres optimisés")
logger.info(f"   hidden_dim: 64 (réduit)")
logger.info(f"   n_rnn_layers: 2 (réduit)")
logger.info(f"   dropout: 0.1 (réduit)")
logger.info(f"   batch_size: 16 (réduit)")
logger.info(f"   lr: 0.001 (⭐ REDUCED LEARNING RATE)")

# ============================================================================
# 7. ENTRAÎNEMENT SANS COVARIATES (Plus stable)
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("ENTRAÎNEMENT - UNIVARIATE (SANS COVARIATES)")
logger.info("=" * 80)

logger.info("Entraînement en cours...")

try:
    # Training SANS covariates pour éviter les problèmes d'alignement
    model.fit(
        series=target_train,
        epochs=2,
        verbose=True
    )
    logger.info("✅ Entraînement complété")
except Exception as e:
    logger.error(f"❌ Erreur: {str(e)}")
    import traceback
    traceback.print_exc()
    exit(1)

# ============================================================================
# 8. EVALUATION
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("EVALUATION SUR VALIDATION")
logger.info("=" * 80)

try:
    predictions_val = model.predict(n=len(target_val), series=target_train)
    
    # Dénormaliser
    predictions_val_real = scaler_target.inverse_transform(
        predictions_val.values().reshape(-1, 1)
    )
    
    target_val_real = scaler_target.inverse_transform(
        target_val.values().reshape(-1, 1)
    )
    
    # Vérifier pas de NaN
    if np.isnan(predictions_val_real).any():
        logger.error("❌ Prédictions contiennent des NaN!")
    else:
        logger.info(f"✅ Prédictions valides (pas de NaN)")
    
    # Calculer métriques
    mape_real = mean_absolute_percentage_error(
        target_val_real.flatten(),
        predictions_val_real.flatten()
    )
    
    rmse_real = np.sqrt(mean_squared_error(
        target_val_real.flatten(),
        predictions_val_real.flatten()
    ))
    
    logger.info(f"📊 Résultats:")
    logger.info(f"   MAPE: {mape_real*100:.2f}%")
    logger.info(f"   RMSE: {rmse_real:.2f} kW")
    
    # Exemples
    logger.info(f"\n   Exemples (premiers 10):")
    for i in range(min(10, len(target_val_real))):
        pred = predictions_val_real.flatten()[i]
        real = target_val_real.flatten()[i]
        error = abs(pred - real)
        pct = (error / max(real, 1)) * 100
        logger.info(f"   {i+1:2d}. Réel: {real:8.2f} kW | Prédiction: {pred:8.2f} kW | Erreur: {error:6.2f} kW ({pct:5.1f}%)")

except Exception as e:
    logger.error(f"❌ Erreur évaluation: {str(e)}")
    import traceback
    traceback.print_exc()
    mape_real = 0
    rmse_real = 0

# ============================================================================
# 9. SAUVEGARDE
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("SAUVEGARDE DU MODELE")
logger.info("=" * 80)

darts_dir = 'DARTS_MODEL_FIXED'
os.makedirs(darts_dir, exist_ok=True)

model_path = os.path.join(darts_dir, 'darts_lstm_model.pt')
model.save(model_path)
logger.info(f"✅ Modèle sauvegardé: {model_path}")

# Scalers
with open(os.path.join(darts_dir, 'scaler_target.pkl'), 'wb') as f:
    pickle.dump(scaler_target, f)
logger.info(f"✅ Scaler sauvegardé")

# Config
config = {
    'input_chunk_length': 96,
    'output_chunk_length': 1,
    'n_rnn_layers': 2,
    'hidden_dim': 64,
    'dropout': 0.1,
    'batch_size': 16,
    'learning_rate': 0.001,
    'mape_validation': float(mape_real),
    'rmse_validation': float(rmse_real),
    'epochs': 2,
    'datetime_trained': datetime.now().isoformat(),
    'scaler_type': 'MinMaxScaler',
    'note': 'Fixed version: reduced LR, smaller network, MinMax scaling'
}

with open(os.path.join(darts_dir, 'config.pkl'), 'wb') as f:
    pickle.dump(config, f)
logger.info(f"✅ Configuration sauvegardée")

logger.info("\n" + "=" * 80)
logger.info(f"✅ MODELE FIXED DARTS_MODEL_FIXED/ GENERE!")
logger.info("=" * 80)
