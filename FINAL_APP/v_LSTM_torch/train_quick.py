#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ENTRAÎNEMENT ULTRA-RAPIDE - 3 EPOCHS avec séquences courtes
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import pickle
import logging

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# MODÈLE SIMPLIFIÉ
# ============================================================================

class SimpleLSTM(nn.Module):
    def __init__(self, n_features=7, seq_length=72, hidden_size=64, num_layers=1):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
        return out

# ============================================================================
# DATASET COURT
# ============================================================================

class ShortDataset(Dataset):
    def __init__(self, data, seq_length=72):
        self.X = []
        self.y = []
        for i in range(0, len(data) - seq_length, 36):  # stride = seq/2
            self.X.append(data[i:i+seq_length, :])  # Toutes les features
            self.y.append(data[i+seq_length, -1])  # Target (dernière colonne)
        self.X = np.array(self.X)
        self.y = np.array(self.y)
        logger.info(f"✅ Dataset: {len(self.X)} samples, X shape: {self.X.shape}")
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.X[idx]), torch.FloatTensor([self.y[idx]])

# ============================================================================
# MAIN
# ============================================================================

def main():
    logger.info("\n" + "="*70)
    logger.info("ENTRAÎNEMENT ULTRA-RAPIDE - 3 EPOCHS")
    logger.info("="*70 + "\n")
    
    os.makedirs('models', exist_ok=True)
    
    # Charger données
    logger.info("1️⃣  Chargement des données...")
    df = pd.read_csv('../dataset_LSTM_Long.csv', sep=';')
    
    feature_cols = ['Onduleur_1_Actuel', 'Hour', 'DayOfWeek', 'Is_Weekend', 'Lag_24h', 'Lag_96h', 'Target']
    X = df[feature_cols].values.astype(np.float32)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info(f"✅ Données: {X_scaled.shape}")
    
    # Dataset
    logger.info("\n2️⃣  Création du dataset...")
    dataset = ShortDataset(X_scaled, seq_length=72)
    
    train_size = int(0.8 * len(dataset))
    train_data, val_data = torch.utils.data.random_split(
        dataset, [train_size, len(dataset) - train_size]
    )
    
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32)
    
    logger.info(f"✅ Train: {len(train_data)}, Val: {len(val_data)}")
    
    # Modèle
    logger.info("\n3️⃣  Création du modèle...")
    model = SimpleLSTM(n_features=7, seq_length=72, hidden_size=64, num_layers=1)
    logger.info(f"✅ Modèle créé")
    
    # Entraîner
    logger.info("\n4️⃣  ENTRAÎNEMENT - 3 EPOCHS")
    logger.info("-"*70)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(3):
        # Train
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Val
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                y_pred = model(X_batch)
                loss = criterion(y_pred, y_batch)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        logger.info(f"Epoch {epoch+1}/3 - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}")
    
    # Sauvegarder
    logger.info("\n5️⃣  Sauvegarde...")
    torch.save(model.state_dict(), 'models/lstm_consumption_model.pt')
    
    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    config = {
        'n_features': 7,
        'seq_length': 72,
        'hidden_size': 64,
        'num_layers': 1,
        'feature_cols': feature_cols
    }
    
    with open('models/config.pkl', 'wb') as f:
        pickle.dump(config, f)
    
    logger.info("✅ Modèle, scaler et config sauvegardés dans models/")
    logger.info("\n" + "="*70)
    logger.info("✅ ENTRAÎNEMENT TERMINÉ!")
    logger.info("="*70)

if __name__ == '__main__':
    main()
