#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
APPLICATION STREAMLIT - Prédiction Consommation Électrique
Interface améliorée avec calcul du coût en DT (0.291 DT/kWh)
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import pickle
import os
from datetime import datetime, timedelta
import plotly.graph_objects as go
from pathlib import Path

# ============================================================================
# CONFIG STREAMLIT & CONSTANTS
# ============================================================================

st.set_page_config(
    page_title="Prédiction Consommation",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Prix du kWh en DT
PRIX_KWH = 0.291  # DT/kWh

# Répertoire du script
SCRIPT_DIR = Path(__file__).parent
MODEL_DIR = SCRIPT_DIR / "models"

# CSS personnalisé pour meilleur UI
st.markdown("""
<style>
    .metric-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin: 10px 0;
    }
    .metric-title {
        font-size: 14px;
        opacity: 0.9;
        margin-bottom: 5px;
    }
    .metric-value {
        font-size: 28px;
        font-weight: bold;
    }
    .prediction-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .historical-box {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CHARGEMENT MODÈLE
# ============================================================================

@st.cache_resource
def load_model_and_config():
    """Charger le modèle entraîné"""
    try:
        # Modèle simple LSTM
        class SimpleLSTM(torch.nn.Module):
            def __init__(self, n_features=7, hidden_size=64, num_layers=1):
                super(SimpleLSTM, self).__init__()
                self.lstm = torch.nn.LSTM(n_features, hidden_size, num_layers, batch_first=True)
                self.fc = torch.nn.Linear(hidden_size, 1)
            
            def forward(self, x):
                lstm_out, _ = self.lstm(x)
                out = self.fc(lstm_out[:, -1, :])
                return out
        
        # Charger modèle
        model = SimpleLSTM(n_features=7, hidden_size=64, num_layers=1)
        model_path = MODEL_DIR / "lstm_consumption_model.pt"
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model.eval()
        
        # Charger config
        config_path = MODEL_DIR / "config.pkl"
        with open(config_path, 'rb') as f:
            config = pickle.load(f)
        
        # Charger scaler
        scaler_path = MODEL_DIR / "scaler.pkl"
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        return model, config, scaler, True
    except Exception as e:
        return None, None, None, False


# ============================================================================
# CHARGEMENT RESSOURCES
# ============================================================================

model, config, scaler, model_loaded = load_model_and_config()

if not model_loaded:
    st.error("❌ Erreur: Modèle non trouvé!")
    st.error(f"📁 Vérifiez: {MODEL_DIR}")
    st.stop()

# ============================================================================
# HEADER
# ============================================================================

st.markdown("# ⚡ Prédiction Consommation Électrique")
st.markdown("""
---
**Système de prédiction LSTM pour la consommation électrique horaire**  
Modèle entraîné sur 11,583 heures de données réelles
""")

# ============================================================================
# SIDEBAR - UPLOAD
# ============================================================================

with st.sidebar:
    st.markdown("## 📤 Données d'Entrée")
    st.markdown("---")
    
    uploaded_file = st.file_uploader(
        "Uploader un fichier CSV (72 heures)",
        type=['csv'],
        help="Format: Onduleur_1_Actuel;Hour;DayOfWeek;Is_Weekend;Lag_24h;Lag_96h;Target"
    )
    
    if uploaded_file is not None:
        try:
            df_input = pd.read_csv(uploaded_file, sep=';')
            
            st.success(f"✅ Fichier chargé: **{len(df_input)} lignes**")
            
            # Vérifier colonnes
            required_cols = config['feature_cols']
            missing = [c for c in required_cols if c not in df_input.columns]
            
            if missing:
                st.error(f"❌ Colonnes manquantes: {missing}")
                st.stop()
            
            # Adapter taille
            if len(df_input) > 72:
                df_input = df_input.tail(72)
            elif len(df_input) < 72:
                st.warning(f"⚠️ Seulement {len(df_input)}/72 heures")
            
            st.info(f"✅ Données valides: **{len(df_input)} heures**")
            
        except Exception as e:
            st.error(f"❌ Erreur: {e}")
            st.stop()
    else:
        st.warning("📤 Veuillez uploader un fichier CSV")
        st.stop()


# ============================================================================
# PRÉDICTIONS
# ============================================================================

# Préparer données
X_input = df_input[config['feature_cols']].values.astype(np.float32)

# Normaliser
X_scaled = scaler.transform(X_input)

# Prédire
with torch.no_grad():
    X_tensor = torch.FloatTensor(X_scaled).unsqueeze(0)
    y_pred = model(X_tensor)
    y_pred_value = y_pred.item()

# Dénormaliser
y_pred_full = np.zeros((1, len(config['feature_cols'])))
y_pred_full[0, -1] = y_pred_value
y_pred_full[0, :-1] = X_scaled[-1, :-1]
y_pred_denorm = scaler.inverse_transform(y_pred_full)[0, -1]

# Valeurs
current_consumption = df_input['Target'].iloc[-1]
variation_kw = y_pred_denorm - current_consumption
variation_pct = (variation_kw / current_consumption * 100) if current_consumption > 0 else 0

# Calculs prix
current_price = current_consumption * PRIX_KWH
predicted_price = y_pred_denorm * PRIX_KWH
price_diff = predicted_price - current_price

# ============================================================================
# SECTION RÉSULTATS - 4 COLONNES
# ============================================================================

st.markdown("## 📊 Résultats de Prédiction")
st.markdown("---")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="historical-box">
        <div class="metric-title">Consommation Actuelle</div>
        <div class="metric-value">{current_consumption:.0f}</div>
        <div class="metric-title">kW</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="prediction-box">
        <div class="metric-title">Prédiction Suivante</div>
        <div class="metric-value">{y_pred_denorm:.0f}</div>
        <div class="metric-title">kW</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    color = "green" if variation_pct < 0 else "red"
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); padding: 20px; border-radius: 10px; color: white; text-align: center;">
        <div class="metric-title">Variation</div>
        <div class="metric-value">{variation_pct:+.1f}%</div>
        <div class="metric-title">{variation_kw:+.0f} kW</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); padding: 20px; border-radius: 10px; color: white; text-align: center;">
        <div class="metric-title">Différence Prix</div>
        <div class="metric-value">{price_diff:+.3f}</div>
        <div class="metric-title">DT</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# SECTION COÛTS ÉNERGÉTIQUES
# ============================================================================

st.markdown("## 💰 Coûts Énergétiques (à 0.291 DT/kWh)")
st.markdown("---")

col_cost1, col_cost2, col_cost3 = st.columns(3)

with col_cost1:
    st.metric(
        "💵 Coût Actuel",
        f"{current_price:.3f} DT",
        f"{current_consumption:.0f} kWh"
    )

with col_cost2:
    st.metric(
        "🔮 Coût Prédit",
        f"{predicted_price:.3f} DT",
        f"{y_pred_denorm:.0f} kWh"
    )

with col_cost3:
    st.metric(
        "📈 Économie/Surplus",
        f"{-price_diff:.3f} DT" if price_diff < 0 else f"+{price_diff:.3f} DT",
        delta=f"{price_diff:+.3f} DT"
    )

# ============================================================================
# GRAPHIQUE AMÉLIORÉ
# ============================================================================

st.markdown("## 📈 Comparaison Historique vs Prédiction")
st.markdown("---")

fig = go.Figure()

# Historique (ligne)
fig.add_trace(go.Scatter(
    x=list(range(len(df_input))),
    y=df_input['Target'].values,
    mode='lines',
    name='Consommation Historique',
    line=dict(color='#1f77b4', width=3),
    hovertemplate='<b>Heure %{x}</b><br>Consommation: %{y:.0f} kW<extra></extra>'
))

# Point courant (dernier point)
fig.add_trace(go.Scatter(
    x=[len(df_input) - 1],
    y=[current_consumption],
    mode='markers',
    name='Dernier Point',
    marker=dict(size=12, color='#1f77b4', symbol='circle'),
    hovertemplate='<b>Heure %{x}</b><br>Consommation: %{y:.0f} kW<extra></extra>'
))

# Prédiction (point rouge)
fig.add_trace(go.Scatter(
    x=[len(df_input)],
    y=[y_pred_denorm],
    mode='markers+text',
    name='Prédiction (Heure +1)',
    marker=dict(size=15, color='red', symbol='star'),
    text=['⭐ PRÉDICTION'],
    textposition='top center',
    textfont=dict(size=12, color='red', family='Arial Black'),
    hovertemplate='<b>Heure Suivante</b><br>Consommation Prédite: %{y:.0f} kW<extra></extra>'
))

# Ligne de trend optionnelle
fig.add_hline(y=current_consumption, line_dash="dash", line_color="gray", 
              annotation_text="Moyenne actuelle", annotation_position="right")

fig.update_layout(
    title=dict(
        text='<b>Consommation Électrique: Historique 72h vs Prédiction Heure Suivante</b>',
        font=dict(size=18)
    ),
    xaxis_title='<b>Heures (historique) et Prédiction</b>',
    yaxis_title='<b>Consommation (kW)</b>',
    hovermode='x unified',
    height=450,
    template='plotly_white',
    font=dict(size=12),
    plot_bgcolor='rgba(240,240,240,0.5)',
    xaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray'),
    yaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray'),
)

st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# STATISTIQUES DÉTAILLÉES
# ============================================================================

st.markdown("## 📊 Statistiques Détaillées")
st.markdown("---")

col_stat1, col_stat2, col_stat3 = st.columns(3)

with col_stat1:
    st.markdown("### 📈 Consommation Historique (72h)")
    stats_hist = pd.DataFrame({
        'Métrique': ['Min', 'Max', 'Moyenne', 'Écart-type', 'Médiane'],
        'Valeur (kW)': [
            f"{df_input['Target'].min():.0f}",
            f"{df_input['Target'].max():.0f}",
            f"{df_input['Target'].mean():.0f}",
            f"{df_input['Target'].std():.0f}",
            f"{df_input['Target'].median():.0f}"
        ]
    })
    st.dataframe(stats_hist, use_container_width=True, hide_index=True)

with col_stat2:
    st.markdown("### 🔮 Prédiction")
    st.metric("Valeur Prédite", f"{y_pred_denorm:.0f} kW")
    st.metric("Coût Prédit", f"{predicted_price:.3f} DT")
    
    # Vérifier si dans la plage
    if df_input['Target'].min() <= y_pred_denorm <= df_input['Target'].max():
        st.success(f"✅ Prédiction dans la plage historique")
    else:
        st.warning(f"⚠️ Prédiction en dehors de la plage")

with col_stat3:
    st.markdown("### 🔄 Variations")
    st.metric("Variation kW", f"{variation_kw:+.0f}")
    st.metric("Variation %", f"{variation_pct:+.1f}%")
    st.metric("Variation Prix", f"{price_diff:+.3f} DT")

# ============================================================================
# TABLEAU DE DONNÉES
# ============================================================================

st.markdown("## 📋 Données Importées")
st.markdown("---")

with st.expander("👀 Voir les 72 heures de données"):
    display_df = df_input.copy()
    display_df['Index'] = range(1, len(display_df) + 1)
    display_df = display_df[['Index'] + [col for col in display_df.columns if col != 'Index']]
    st.dataframe(display_df, use_container_width=True, height=400)

# ============================================================================
# INFO MODÈLE
# ============================================================================

st.markdown("---")
with st.expander("ℹ️ Information Modèle & Configuration"):
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.markdown("### 🏗️ Architecture du Modèle")
        st.markdown(f"""
        - **Type**: LSTM PyTorch
        - **Entrée**: 72 heures × 7 features
        - **Hidden Size**: 64 unités
        - **Couches**: 1 LSTM
        - **Activation**: Tanh
        """)
    
    with col_info2:
        st.markdown("### 📊 Entraînement")
        st.markdown(f"""
        - **Epochs**: 3
        - **Batch Size**: 32
        - **Loss**: MSELoss
        - **Optimizer**: Adam (lr=0.001)
        - **Séquence d'entrée**: 72 heures
        """)
    
    st.markdown("### 🔧 Features Utilisées")
    st.markdown(f"""
    1. **Onduleur_1_Actuel**: Courant électrique de l'onduleur
    2. **Hour**: Heure du jour (0-23)
    3. **DayOfWeek**: Jour de la semaine
    4. **Is_Weekend**: Indicateur week-end
    5. **Lag_24h**: Consommation il y a 24 heures
    6. **Lag_96h**: Consommation il y a 96 heures
    7. **Target**: Consommation kW (à prédire)
    """)

st.markdown("---")
st.markdown("**⚡ Application développée pour la prédiction intelligente de consommation électrique**")
