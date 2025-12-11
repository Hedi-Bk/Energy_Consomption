#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script d'entraînement LSTM avec Darts - Version Optimisée
Utilise StandardScaler pour une meilleure normalisation
"""

import os
import pickle
import logging
import numpy as np
import pandas as pd
from datetime import datetime

# Sklearn for better scaling
from sklearn.preprocessing import StandardScaler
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

logger.info(f"Dataset chargé: {df.shape[0]} heures, {df.shape[1]} colonnes")
logger.info(f"Colonnes: {df.columns.tolist()}")
logger.info(f"Période: {df['Datetime'].iloc[0]} à {df['Datetime'].iloc[-1]}")

# Convertir Datetime en index
df['Datetime'] = pd.to_datetime(df['Datetime'])
df = df.set_index('Datetime')
df = df.sort_index()

logger.info(f"Index temporel établi")

# ============================================================================
# 2. NORMALISATION AVEC SKLEARN
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("NORMALISATION DES DONNEES (StandardScaler)")
logger.info("=" * 80)

# Target scaler
scaler_target = StandardScaler()
target_values = df[['Target']].values
target_scaled = scaler_target.fit_transform(target_values)
logger.info(f"✅ Target normalisée")
logger.info(f"   Original - Min: {target_values.min():.2f}, Max: {target_values.max():.2f}, Mean: {target_values.mean():.2f}")
logger.info(f"   Scaled - Min: {target_scaled.min():.4f}, Max: {target_scaled.max():.4f}, Mean: {target_scaled.mean():.4f}")

# Past covariates scaler
past_covariates_columns = ['Onduleur_1_Actuel', 'Lag_24h', 'Lag_96h']
scaler_past = StandardScaler()
past_values = df[past_covariates_columns].values
past_scaled = scaler_past.fit_transform(past_values)
logger.info(f"✅ Past covariates normalisées")

# Future covariates scaler
future_covariates_columns = ['Hour', 'DayOfWeek', 'Is_Weekend']
scaler_future = StandardScaler()
future_values = df[future_covariates_columns].values
future_scaled = scaler_future.fit_transform(future_values)
logger.info(f"✅ Future covariates normalisées")

# ============================================================================
# 3. CREATION DES SERIES DARTS
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("CREATION DES SERIES DARTS")
logger.info("=" * 80)

# Create DataFrames with scaled values
df_target = pd.DataFrame(target_scaled, index=df.index, columns=['Target'])
df_past = pd.DataFrame(past_scaled, index=df.index, columns=past_covariates_columns)
df_future = pd.DataFrame(future_scaled, index=df.index, columns=future_covariates_columns)

# Target series
target_series = TimeSeries.from_dataframe(df_target, freq='h')
logger.info(f"✅ Target series créée: {len(target_series)} points")

# Past Covariates
past_covariates = TimeSeries.from_dataframe(df_past, freq='h')
logger.info(f"✅ Past covariates créées: {len(past_covariates)} points ({len(past_covariates_columns)} variables)")

# Future Covariates
future_covariates = TimeSeries.from_dataframe(df_future, freq='h')
logger.info(f"✅ Future covariates créées: {len(future_covariates)} points ({len(future_covariates_columns)} variables)")

# ============================================================================
# 4. SPLIT TRAIN/VALIDATION (CHRONOLOGIQUE)
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("SPLIT TRAIN/VALIDATION (80/20 CHRONOLOGIQUE)")
logger.info("=" * 80)

train_size = int(len(target_series) * 0.8)
val_size = len(target_series) - train_size

logger.info(f"Train size: {train_size} points ({train_size/len(target_series)*100:.1f}%)")
logger.info(f"Validation size: {val_size} points ({val_size/len(target_series)*100:.1f}%)")

# Split des séries
target_train = target_series[:train_size]
target_val = target_series[train_size:]

past_train = past_covariates[:train_size]
past_val = past_covariates[train_size:]

future_train = future_covariates[:train_size]
future_val = future_covariates[train_size:]

logger.info(f"✅ Données splitées (train: {len(target_train)}, val: {len(target_val)})")

# ============================================================================
# 5. CREATION ET CONFIGURATION DU MODELE LSTM
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("CREATION DU MODELE LSTM (DARTS)")
logger.info("=" * 80)

model = BlockRNNModel(
    model="LSTM",
    input_chunk_length=96,      # Fenêtre d'observation: 4 jours (96 heures)
    output_chunk_length=1,       # Prédiction: 1 heure à l'avance
    hidden_dim=128,             # 128 unités cachées
    n_rnn_layers=3,             # 3 couches LSTM
    dropout=0.2,                # Dropout: 20%
    batch_size=32,              # Batch size
    n_epochs=4,                 # Nombre d'epochs - AUGMENTE POUR PLUS D'ACCURACY
    random_state=42,
    log_tensorboard=False,
    force_reset=True
)

logger.info(f"✅ Modèle BlockRNNModel créé")
logger.info(f"   input_chunk_length: 96")
logger.info(f"   output_chunk_length: 1")
logger.info(f"   n_rnn_layers: 3")
logger.info(f"   hidden_dim: 128")
logger.info(f"   dropout: 0.2")
logger.info(f"   n_epochs: 4 (AUGMENTE POUR MEILLEURE ACCURACY)")

# ============================================================================
# 6. ENTRAÎNEMENT DU MODELE
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("ENTRAÎNEMENT DU MODELE")
logger.info("=" * 80)

logger.info("Démarrage de l'entraînement...")
logger.info("Note: Cela peut prendre plusieurs minutes...")

try:
    model.fit(
        series=target_train,
        future_covariates=future_train,
        val_series=target_val,
        val_future_covariates=future_val,
        epochs=4
    )
    logger.info("✅ Entraînement complété avec succès")
except Exception as e:
    logger.error(f"❌ Erreur pendant l'entraînement: {str(e)}")
    exit(1)

# ============================================================================
# 7. EVALUATION SUR LA VALIDATION
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("EVALUATION SUR LE JEU DE VALIDATION")
logger.info("=" * 80)

# Initialiser les variables de métriques
mape_real = 0.0
rmse_real = 0.0

try:
    # Prédictions sur la validation
    predictions_val = model.predict(
        n=len(target_val),
        series=target_train,
        future_covariates=future_val
    )
    
    # Inverse transform pour obtenir les vraies valeurs
    predictions_val_array = predictions_val.values()
    target_val_array = target_val.values()
    
    # Inverse transform
    predictions_val_real = scaler_target.inverse_transform(predictions_val_array)
    target_val_real = scaler_target.inverse_transform(target_val_array)
    
    # Métriques
    mape_score = mape(target_val, predictions_val)
    rmse_score = rmse(target_val, predictions_val)
    
    # En vraies valeurs
    mape_real = mean_absolute_percentage_error(
        target_val_real.flatten(),
        predictions_val_real.flatten()
    )
    rmse_real = np.sqrt(mean_squared_error(
        target_val_real.flatten(),
        predictions_val_real.flatten()
    ))
    
    logger.info(f"✅ Métriques de validation:")
    logger.info(f"   MAPE (normalisé): {mape_score:.4f}")
    logger.info(f"   RMSE (normalisé): {rmse_score:.4f}")
    logger.info(f"   MAPE (réel): {mape_real*100:.2f}%")
    logger.info(f"   RMSE (réel): {rmse_real:.2f} kW")
    
    # Afficher quelques prédictions vs réalité
    logger.info(f"\n   Exemples de prédictions vs réalité:")
    for i in range(min(5, len(target_val_real))):
        pred = predictions_val_real.flatten()[i]
        real = target_val_real.flatten()[i]
        error = abs(pred - real)
        logger.info(f"   {i+1}. Réel: {real:.2f} kW | Prédiction: {pred:.2f} kW | Erreur: {error:.2f} kW")

except Exception as e:
    logger.error(f"❌ Erreur pendant l'évaluation: {str(e)}")
    import traceback
    traceback.print_exc()

# ============================================================================
# 8. SAUVEGARDE DU MODELE ET DES SCALERS
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("SAUVEGARDE DU MODELE ET DES SCALERS")
logger.info("=" * 80)

# Créer le dossier DARTS_MODEL2 s'il n'existe pas (VERSION AMELIOREE)
darts_dir = 'DARTS_MODEL2'
os.makedirs(darts_dir, exist_ok=True)

# Sauvegarder le modèle
model_path = os.path.join(darts_dir, 'darts_lstm_model.pt')
model.save(model_path)
logger.info(f"✅ Modèle sauvegardé: {model_path}")

# Sauvegarder les scalers
scaler_target_path = os.path.join(darts_dir, 'scaler_target.pkl')
with open(scaler_target_path, 'wb') as f:
    pickle.dump(scaler_target, f)
logger.info(f"✅ Scaler Target sauvegardé: {scaler_target_path}")

scaler_past_path = os.path.join(darts_dir, 'scaler_past_covariates.pkl')
with open(scaler_past_path, 'wb') as f:
    pickle.dump(scaler_past, f)
logger.info(f"✅ Scaler Past Covariates sauvegardé: {scaler_past_path}")

scaler_future_path = os.path.join(darts_dir, 'scaler_future_covariates.pkl')
with open(scaler_future_path, 'wb') as f:
    pickle.dump(scaler_future, f)
logger.info(f"✅ Scaler Future Covariates sauvegardé: {scaler_future_path}")

# Sauvegarder la configuration
config = {
    'input_chunk_length': 96,
    'output_chunk_length': 1,
    'n_rnn_layers': 3,
    'hidden_dim': 128,
    'dropout': 0.2,
    'past_covariates': past_covariates_columns,
    'future_covariates': future_covariates_columns,
    'train_size': train_size,
    'val_size': val_size,
    'mape_validation': float(mape_real),
    'rmse_validation': float(rmse_real),
    'datetime_trained': datetime.now().isoformat(),
    'scaler_type': 'StandardScaler'
}

config_path = os.path.join(darts_dir, 'config.pkl')
with open(config_path, 'wb') as f:
    pickle.dump(config, f)
logger.info(f"✅ Configuration sauvegardée: {config_path}")

# ============================================================================
# 9. RESUME FINAL
# ============================================================================

logger.info("\n" + "=" * 80)
logger.info("RESUME DE L'ENTRAÎNEMENT")
logger.info("=" * 80)
logger.info(f"\n📊 Fichier d'entrée: {csv_path}")
logger.info(f"📦 Données: {df.shape[0]} heures ({df.shape[0]/24:.1f} jours)")
logger.info(f"\n🎯 Target: Consommation électrique (kW)")
logger.info(f"📈 Past Covariates: {len(past_covariates_columns)} ({', '.join(past_covariates_columns)})")
logger.info(f"🔮 Future Covariates: {len(future_covariates_columns)} ({', '.join(future_covariates_columns)})")
logger.info(f"\n🧠 Modèle LSTM Darts:")
logger.info(f"   Architecture: BlockRNNModel (LSTM)")
logger.info(f"   Observation window: 96 heures (4 jours)")
logger.info(f"   Couches LSTM: 3")
logger.info(f"   Dimension cachée: 128")
logger.info(f"   Dropout: 20%")
logger.info(f"   Normalisation: StandardScaler")
logger.info(f"\n📉 Performance (Validation):")
logger.info(f"   MAPE: {mape_real*100:.2f}%")
logger.info(f"   RMSE: {rmse_real:.2f} kW")
logger.info(f"\n💾 Fichiers sauvegardés dans le dossier 'DARTS_MODEL2/' (VERSION AMELIOREE):")
logger.info(f"   - darts_lstm_model.pt (modèle entraîné avec 4 epochs)")
logger.info(f"   - scaler_target.pkl (normalisation Target)")
logger.info(f"   - scaler_past_covariates.pkl (normalisation Past Covariates)")
logger.info(f"   - scaler_future_covariates.pkl (normalisation Future Covariates)")
logger.info(f"   - config.pkl (configuration et métriques)")
logger.info(f"\n✅ ENTRAÎNEMENT TERMINE AVEC SUCCES!")
logger.info(f"✅ MODELE AMELIORE DISPONIBLE DANS: DARTS_MODEL2/")
logger.info("=" * 80)
