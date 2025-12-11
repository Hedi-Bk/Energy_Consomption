#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ARCHITECTURE LSTM PYTORCH - Modèle complet
Prédiction de consommation électrique pour le mois suivant

ARCHITECTURE:
- Input: 8 features (Target, Onduleur, Hour, DayOfWeek, IsWeekend, Lag_24h, Lag_96h)
- Seq Length: 730 heures (30 jours d'historique)
- LSTM Layers: 2 couches LSTM avec dropout
- Hidden Size: 128 unités cachées
- Output: Prédiction pour le mois suivant (730 valeurs)

DONNÉES:
- Dataset: 11,583 heures = 482 jours = 16 mois
- Target: Consommation kW (29k - 74k)
- Features: 7 features + Target
- Train/Val: 80/20 split
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# MODÈLE LSTM PYTORCH
# ============================================================================

class LSTMConsumptionPredictor(nn.Module):
    """
    Architecture LSTM pour prédiction de consommation électrique
    
    INPUT:
    - Sequence de 730 heures (30 jours) avec 8 features
    - Shape: [batch_size, seq_length=730, n_features=8]
    
    OUTPUT:
    - Prédiction pour les 730 heures suivantes (1 mois)
    - Shape: [batch_size, 730, 1]
    """
    
    def __init__(self, n_features=7, seq_length=730, hidden_size=128, num_layers=2, dropout=0.2):
        """
        Args:
            n_features (int): Nombre de features d'entrée (7)
            seq_length (int): Longueur de la séquence d'entrée (730 heures = 30 jours)
            hidden_size (int): Nombre d'unités cachées LSTM (128)
            num_layers (int): Nombre de couches LSTM (2)
            dropout (float): Dropout rate (0.2)
        """
        super(LSTMConsumptionPredictor, self).__init__()
        
        self.n_features = n_features
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Couche de normalisation d'entrée
        self.input_norm = nn.LayerNorm(n_features)
        
        # Couches LSTM
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=False
        )
        
        # Couches denses pour décodeur
        self.decoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)  # Sortie: 1 valeur (Target)
        )
        
    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input de shape [batch_size, seq_length, n_features]
        
        Returns:
            torch.Tensor: Output de shape [batch_size, seq_length, 1]
        """
        batch_size = x.size(0)
        
        # Normalisation d'entrée
        x = self.input_norm(x)
        
        # LSTM
        lstm_out, (h_n, c_n) = self.lstm(x)  # [batch, seq_len, hidden_size]
        
        # Appliquer le décodeur à chaque timestep
        output = self.decoder(lstm_out)  # [batch, seq_len, 1]
        
        return output


# ============================================================================
# CONFIGURATION MODÈLE
# ============================================================================

class ModelConfig:
    """Configuration du modèle LSTM"""
    
    # Architecture
    n_features = 7  # Nombre de features: Onduleur, Hour, DayOfWeek, IsWeekend, Lag_24h, Lag_96h, Target
    seq_length = 730  # 30 jours = 730 heures
    hidden_size = 128  # Unités cachées LSTM
    num_layers = 2  # 2 couches LSTM
    dropout = 0.2  # Dropout rate
    
    # Entraînement
    epochs = 3  # 3 epochs seulement pour test rapide
    batch_size = 32  # Batch size
    learning_rate = 0.001  # Adam learning rate
    weight_decay = 1e-5  # L2 regularization
    
    # Loss
    loss_fn = nn.MSELoss()  # Mean Squared Error Loss
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    @classmethod
    def summary(cls):
        """Afficher la configuration"""
        print("=" * 70)
        print("CONFIGURATION MODÈLE LSTM")
        print("=" * 70)
        print(f"\n🏗️  ARCHITECTURE:")
        print(f"   Input features: {cls.n_features}")
        print(f"   Sequence length: {cls.seq_length} heures (30 jours)")
        print(f"   Hidden size: {cls.hidden_size}")
        print(f"   LSTM layers: {cls.num_layers}")
        print(f"   Dropout: {cls.dropout}")
        print(f"\n🎯 ENTRAÎNEMENT:")
        print(f"   Epochs: {cls.epochs}")
        print(f"   Batch size: {cls.batch_size}")
        print(f"   Learning rate: {cls.learning_rate}")
        print(f"   Loss: MSELoss")
        print(f"\n🔧 DEVICE:")
        print(f"   {cls.device.upper()}")
        print("=" * 70)


# ============================================================================
# UTILITAIRES
# ============================================================================

def count_parameters(model):
    """Compter le nombre de paramètres"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_info(model):
    """Obtenir les infos du modèle"""
    return {
        'total_params': count_parameters(model),
        'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'model_size_mb': sum(p.numel() * 4 / 1024 / 1024 for p in model.parameters())  # en MB (float32)
    }


if __name__ == "__main__":
    # Afficher la configuration
    ModelConfig.summary()
    
    # Créer le modèle
    model = LSTMConsumptionPredictor(
        n_features=ModelConfig.n_features,
        seq_length=ModelConfig.seq_length,
        hidden_size=ModelConfig.hidden_size,
        num_layers=ModelConfig.num_layers,
        dropout=ModelConfig.dropout
    )
    
    # Infos du modèle
    info = get_model_info(model)
    print(f"\n📊 MODÈLE INFO:")
    print(f"   Total parameters: {info['total_params']:,}")
    print(f"   Trainable parameters: {info['trainable_params']:,}")
    print(f"   Model size: {info['model_size_mb']:.2f} MB")
    
    # Test forward pass
    print(f"\n✅ TEST FORWARD PASS:")
    batch_size = 16
    x = torch.randn(batch_size, ModelConfig.seq_length, ModelConfig.n_features)
    y = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {y.shape}")
    print(f"   Expected output shape: ({batch_size}, {ModelConfig.seq_length}, 1)")
    
    if y.shape == (batch_size, ModelConfig.seq_length, 1):
        print(f"   ✅ Shape correct!")
    else:
        print(f"   ❌ Shape mismatch!")
