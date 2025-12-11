#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
APPLICATION STREAMLIT - Prédiction Consommation 30 Jours
Prédiction du mois suivant basée sur 30 jours (730 heures) d'historique
Modèle LSTM entraîné sur GPU avec 730h contexte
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
    page_title="Prédiction Consommation 30J",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Prix du kWh en DT
PRIX_KWH = 0.291  # DT/kWh

# Répertoire du script
SCRIPT_DIR = Path(__file__).parent
MODEL_DIR = SCRIPT_DIR / "model_long"  # Utiliser model_long qui contient lstm_30j_model.pt

# CSS personnalisé
st.markdown("""
<style>
    .big-metric {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 25px;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin: 10px 0;
    }
    .metric-title {
        font-size: 14px;
        opacity: 0.9;
        margin-bottom: 5px;
        font-weight: 500;
    }
    .metric-value {
        font-size: 32px;
        font-weight: bold;
        margin: 10px 0;
    }
    .metric-unit {
        font-size: 12px;
        opacity: 0.8;
    }
    .prediction-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 25px;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .historical-box {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        padding: 25px;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .cost-box {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        padding: 25px;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .variation-box {
        background: linear-gradient(135deg, #30cfd0 0%, #330867 100%);
        padding: 25px;
        border-radius: 12px;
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
    """Charger le modèle entraîné sur GPU"""
    try:
        print(f"[DEBUG] Script dir: {SCRIPT_DIR}")
        print(f"[DEBUG] Model dir: {MODEL_DIR}")
        print(f"[DEBUG] Model dir exists: {MODEL_DIR.exists()}")
        print(f"[DEBUG] Files in model dir: {list(MODEL_DIR.glob('*'))}")
        
        # Modèle LSTM complet (730h contexte)
        class LSTMConsumptionPredictor(torch.nn.Module):
            def __init__(self, n_features=7, seq_length=730, hidden_size=128, num_layers=2, dropout=0.2):
                super(LSTMConsumptionPredictor, self).__init__()
                self.n_features = n_features
                self.seq_length = seq_length
                self.input_norm = torch.nn.LayerNorm(n_features)
                self.lstm = torch.nn.LSTM(
                    input_size=n_features,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout if num_layers > 1 else 0,
                    batch_first=True,
                    bidirectional=False
                )
                self.dropout = torch.nn.Dropout(dropout)
                self.decoder = torch.nn.Sequential(
                    torch.nn.Linear(hidden_size, hidden_size),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(dropout),
                    torch.nn.Linear(hidden_size, hidden_size // 2),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(dropout),
                    torch.nn.Linear(hidden_size // 2, 1)
                )
            
            def forward(self, x):
                x = self.input_norm(x)
                lstm_out, (h_n, c_n) = self.lstm(x)
                output = self.decoder(lstm_out)
                return output
        
        # Charger modèle
        print("[DEBUG] Initializing model...")
        model = LSTMConsumptionPredictor(
            n_features=7,
            seq_length=730,
            hidden_size=128,
            num_layers=2,
            dropout=0.2
        )
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[DEBUG] Device: {device}")
        
        model_path = MODEL_DIR / "lstm_30j_model.pt"
        print(f"[DEBUG] Model path: {model_path}")
        print(f"[DEBUG] Model path exists: {model_path.exists()}")
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at: {model_path}")
        
        print("[DEBUG] Loading model state...")
        model.load_state_dict(torch.load(model_path, weights_only=True, map_location=device))
        model = model.to(device)
        model.eval()
        print("[DEBUG] Model loaded successfully")
        
        # Charger config
        print("[DEBUG] Loading config...")
        config_path = MODEL_DIR / "config.pkl"
        print(f"[DEBUG] Config path: {config_path}, exists: {config_path.exists()}")
        with open(config_path, 'rb') as f:
            config = pickle.load(f)
        print("[DEBUG] Config loaded successfully")
        
        # Charger scaler
        print("[DEBUG] Loading scaler...")
        scaler_path = MODEL_DIR / "scaler.pkl"
        print(f"[DEBUG] Scaler path: {scaler_path}, exists: {scaler_path.exists()}")
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        print("[DEBUG] Scaler loaded successfully")
        
        return model, config, scaler, device, True
    except Exception as e:
        print(f"[ERROR] Exception in load_model_and_config: {type(e).__name__}: {e}")
        import traceback
        print(traceback.format_exc())
        return None, None, None, None, False


# ============================================================================
# CHARGEMENT RESSOURCES
# ============================================================================

print("[INIT] Starting Streamlit app...")
print(f"[INIT] Script dir: {SCRIPT_DIR}")
print(f"[INIT] Model dir: {MODEL_DIR}")

model, config, scaler, device, model_loaded = load_model_and_config()

print(f"[INIT] Model loaded: {model_loaded}")

if not model_loaded:
    st.error("❌ ERREUR: Modèle non trouvé!")
    st.error(f"📁 Répertoire du script: {SCRIPT_DIR}")
    st.error(f"📁 Répertoire du modèle: {MODEL_DIR}")
    
    try:
        files = list(MODEL_DIR.glob('*'))
        st.error(f"📄 Fichiers trouvés: {files}")
    except Exception as e:
        st.error(f"❌ Erreur lors de la lecture du dossier: {e}")
    
    st.stop()

# ============================================================================
# HEADER
# ============================================================================

st.markdown("""
# ⚡ Prédiction Consommation Électrique - 30 Jours

**Système intelligent de prédiction LSTM pour le mois suivant**

Basé sur 30 jours (730 heures) de données historiques
""")

st.markdown("---")

# ============================================================================
# SIDEBAR - UPLOAD
# ============================================================================

with st.sidebar:
    st.markdown("## 📤 Données d'Entrée")
    st.markdown("---")
    
    uploaded_file = st.file_uploader(
        "📁 Uploader un fichier CSV (730 heures / 30 jours)",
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
            
            # Adapter taille (730 heures)
            if len(df_input) > 730:
                df_input = df_input.tail(730)
                st.info(f"📍 Pris les 730 dernières lignes")
            elif len(df_input) < 730:
                st.error(f"❌ Données insuffisantes: {len(df_input)}/730 heures")
                st.stop()
            
            st.success(f"✅ Données valides: **730 heures (30 jours)**")
            
        except Exception as e:
            st.error(f"❌ Erreur: {e}")
            st.stop()
    else:
        st.warning("📤 Veuillez uploader un fichier CSV avec 730 heures")
        st.stop()


# ============================================================================
# PRÉDICTIONS
# ============================================================================

try:
    print("[PRED] Starting prediction pipeline...")
    
    # Préparer données
    print(f"[PRED] df_input shape: {df_input.shape}")
    print(f"[PRED] feature_cols: {config['feature_cols']}")
    
    X_input = df_input[config['feature_cols']].values.astype(np.float32)
    print(f"[PRED] X_input shape: {X_input.shape}")
    
    # Normaliser
    print("[PRED] Normalizing data...")
    X_scaled = scaler.transform(X_input)
    print(f"[PRED] X_scaled shape: {X_scaled.shape}")
    
    # Prédire
    print("[PRED] Running model inference...")
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_scaled).unsqueeze(0)
        print(f"[PRED] X_tensor shape: {X_tensor.shape}")
        
        if device.type == 'cuda':
            X_tensor = X_tensor.to(device)
            print("[PRED] Moved tensor to CUDA")
        
        # Le modèle retourne toutes les prédictions (730, 1)
        y_pred_all = model(X_tensor)  # [1, 730, 1]
        print(f"[PRED] y_pred_all shape: {y_pred_all.shape}")
        
        y_pred_all = y_pred_all.cpu().numpy().squeeze()  # [730]
        print(f"[PRED] y_pred_all after squeeze: {y_pred_all.shape}")
    
    # Dénormaliser les prédictions
    print("[PRED] Denormalizing predictions...")
    y_pred_full = np.zeros((len(y_pred_all), len(config['feature_cols'])))
    y_pred_full[:, -1] = y_pred_all
    y_pred_full[:, :-1] = X_scaled[:, :-1]
    y_pred_denorm = scaler.inverse_transform(y_pred_full)[:, -1]
    print(f"[PRED] y_pred_denorm shape: {y_pred_denorm.shape}")
    print("[PRED] Prediction pipeline completed successfully!")

except Exception as e:
    print(f"[ERROR] Exception in prediction pipeline: {type(e).__name__}: {e}")
    import traceback
    print(traceback.format_exc())
    st.error(f"❌ Erreur lors de la prédiction: {e}")
    st.error(traceback.format_exc())
    st.stop()

# Valeurs principales
current_consumption = df_input['Target'].iloc[-1]
next_month_predictions = y_pred_denorm
next_month_avg = next_month_predictions.mean()
next_month_min = next_month_predictions.min()
next_month_max = next_month_predictions.max()

# Calculs variations
variation_avg_kw = next_month_avg - current_consumption
variation_avg_pct = (variation_avg_kw / current_consumption * 100) if current_consumption > 0 else 0

# Calculs prix
current_price = current_consumption * PRIX_KWH
predicted_price_monthly = next_month_avg * PRIX_KWH
historical_monthly = df_input['Target'].sum() * PRIX_KWH
predicted_monthly_total = next_month_predictions.sum() * PRIX_KWH

# ============================================================================
# SECTION 1: RÉSULTATS PRINCIPAUX
# ============================================================================

st.markdown("## 📊 Résultats de Prédiction")
st.markdown("---")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="historical-box">
        <div class="metric-title">Consommation Actuelle</div>
        <div class="metric-value">{current_consumption:.0f}</div>
        <div class="metric-unit">kW (dernière heure)</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="prediction-box">
        <div class="metric-title">Prédiction Moyenne (30j)</div>
        <div class="metric-value">{next_month_avg:.0f}</div>
        <div class="metric-unit">kW/heure</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="variation-box">
        <div class="metric-title">Min - Max Prédite</div>
        <div class="metric-value">{next_month_min:.0f} → {next_month_max:.0f}</div>
        <div class="metric-unit">kW</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="cost-box">
        <div class="metric-title">Variation Moyenne</div>
        <div class="metric-value">{variation_avg_pct:+.1f}%</div>
        <div class="metric-unit">{variation_avg_kw:+.0f} kW</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# SECTION 2: COÛTS ÉNERGÉTIQUES
# ============================================================================

st.markdown("## 💰 Coûts Énergétiques Estimés (0.291 DT/kWh)")
st.markdown("---")

col_cost1, col_cost2, col_cost3 = st.columns(3)

with col_cost1:
    st.metric(
        "💵 Coût Actuel (1h)",
        f"{current_price:.3f} DT",
        f"{current_consumption:.0f} kWh"
    )

with col_cost2:
    st.metric(
        "🔮 Coût Mois Suivant (Estimé)",
        f"{predicted_monthly_total:.2f} DT",
        f"{next_month_predictions.sum():.0f} kWh"
    )

with col_cost3:
    cost_diff = predicted_monthly_total - historical_monthly
    st.metric(
        "📊 Comparaison vs Mois Actuel",
        f"{cost_diff:+.2f} DT",
        f"{(cost_diff/historical_monthly*100):+.1f}%" if historical_monthly > 0 else "N/A"
    )

# ============================================================================
# SECTION 3: GRAPHIQUE PRÉDICTIONS
# ============================================================================

st.markdown("## 📈 Historique 30j + Prédiction Mois Suivant (60 jours)")
st.markdown("---")

fig = go.Figure()

# Historique (heures 0-730, mois actuel)
fig.add_trace(go.Scatter(
    x=list(range(0, 730)),
    y=df_input['Target'].values,
    mode='lines',
    name='Historique Mois Actuel',
    line=dict(color='#1f77b4', width=2.5),
    fill='tozeroy',
    fillcolor='rgba(31, 119, 180, 0.1)',
    hovertemplate='<b>Jour %{customdata[0]} - Heure %{customdata[1]}</b><br>Consommation: %{y:.0f} kW<extra></extra>',
    customdata=[[i//24 + 1, i%24] for i in range(730)]
))

# Prédictions (heures 730-1460, mois suivant)
fig.add_trace(go.Scatter(
    x=list(range(730, 1460)),
    y=next_month_predictions,
    mode='lines',
    name='Prédiction Mois Suivant',
    line=dict(color='#ff7f0e', width=2.5),
    fill='tozeroy',
    fillcolor='rgba(255, 127, 14, 0.1)',
    hovertemplate='<b>Jour %{customdata[0]} - Heure %{customdata[1]}</b><br>Prédiction: %{y:.0f} kW<extra></extra>',
    customdata=[[i//24 + 1, i%24] for i in range(730)]
))

# Ligne de séparation (frontière mois)
fig.add_vline(
    x=730,
    line_dash="dash",
    line_color="red",
    line_width=3,
    annotation_text="  FIN MOIS ACTUEL / DÉBUT PRÉDICTION  ",
    annotation_position="top",
    annotation_font_size=11,
    annotation_font_color="red"
)

# Ligne moyenne prédictions
fig.add_hline(
    y=next_month_avg,
    line_dash="dot",
    line_color="orange",
    line_width=2,
    annotation_text=f"Moyenne prédite: {next_month_avg:.0f} kW",
    annotation_position="right",
    annotation_font_color="orange"
)

# Ligne moyenne historique
fig.add_hline(
    y=df_input['Target'].mean(),
    line_dash="dot",
    line_color="blue",
    line_width=2,
    annotation_text=f"Moyenne historique: {df_input['Target'].mean():.0f} kW",
    annotation_position="right",
    annotation_font_color="blue"
)

fig.update_layout(
    title='<b>📊 Timeline Complète: 60 Jours (Historique 30j + Prédiction 30j)</b>',
    xaxis_title='<b>Heures Cumulées (0-1460)</b>',
    yaxis_title='<b>Consommation (kW)</b>',
    hovermode='x unified',
    height=600,
    template='plotly_white',
    plot_bgcolor='rgba(240,240,240,0.3)',
    xaxis=dict(
        showgrid=True,
        gridwidth=1,
        gridcolor='lightgray',
        zeroline=False,
        dtick=120  # Une marque tous les 5 jours (120 heures)
    ),
    yaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray'),
    legend=dict(
        x=0.5,
        y=1.08,
        orientation="h",
        xanchor="center",
        yanchor="top",
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor="gray",
        borderwidth=1
    )
)

st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# SECTION 4: STATISTIQUES DÉTAILLÉES
# ============================================================================

st.markdown("## 📊 Statistiques Détaillées")
st.markdown("---")

col_stat1, col_stat2, col_stat3 = st.columns(3)

with col_stat1:
    st.markdown("### 📈 Historique (30 jours)")
    stats_hist = pd.DataFrame({
        'Métrique': ['Min', 'Max', 'Moyenne', 'Écart-type', 'Total'],
        'Valeur': [
            f"{df_input['Target'].min():.0f} kW",
            f"{df_input['Target'].max():.0f} kW",
            f"{df_input['Target'].mean():.0f} kW",
            f"{df_input['Target'].std():.0f} kW",
            f"{df_input['Target'].sum():.0f} kWh"
        ]
    })
    st.dataframe(stats_hist, use_container_width=True, hide_index=True)

with col_stat2:
    st.markdown("### 🔮 Prédiction Mois Suivant")
    stats_pred = pd.DataFrame({
        'Métrique': ['Min', 'Max', 'Moyenne', 'Écart-type', 'Total'],
        'Valeur': [
            f"{next_month_min:.0f} kW",
            f"{next_month_max:.0f} kW",
            f"{next_month_avg:.0f} kW",
            f"{next_month_predictions.std():.0f} kW",
            f"{next_month_predictions.sum():.0f} kWh"
        ]
    })
    st.dataframe(stats_pred, use_container_width=True, hide_index=True)

with col_stat3:
    st.markdown("### 💰 Coûts (DT)")
    stats_cost = pd.DataFrame({
        'Période': ['Mois Actuel', 'Mois Suivant', 'Différence'],
        'Coût Total': [
            f"{historical_monthly:.2f} DT",
            f"{predicted_monthly_total:.2f} DT",
            f"{cost_diff:+.2f} DT"
        ],
        'Coût Moyen/h': [
            f"{historical_monthly/730:.3f} DT",
            f"{predicted_price_monthly:.3f} DT",
            f"{(predicted_price_monthly - historical_monthly/730):+.3f} DT"
        ]
    })
    st.dataframe(stats_cost, use_container_width=True, hide_index=True)

# ============================================================================
# SECTION 5: DONNÉES DÉTAILLÉES
# ============================================================================

st.markdown("## 📋 Données Détaillées")
st.markdown("---")

with st.expander("👀 Voir l'historique 30 jours"):
    display_df = df_input.copy()
    display_df['Heure'] = range(1, len(display_df) + 1)
    display_df = display_df[['Heure'] + [col for col in display_df.columns if col != 'Heure']]
    st.dataframe(display_df, use_container_width=True, height=400)

with st.expander("🔮 Voir les prédictions 730 heures"):
    pred_df = pd.DataFrame({
        'Heure': range(1, 731),
        'Prédiction (kW)': next_month_predictions,
        'Coût (DT)': next_month_predictions * PRIX_KWH
    })
    st.dataframe(pred_df, use_container_width=True, height=400)

# ============================================================================
# SECTION 6: INFO MODÈLE
# ============================================================================

st.markdown("---")
with st.expander("ℹ️ Information Modèle & Configuration"):
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.markdown("### 🏗️ Architecture du Modèle")
        st.markdown(f"""
        - **Type**: LSTM PyTorch (GPU Optimisé)
        - **Contexte d'entrée**: 730 heures (30 jours)
        - **Prédiction**: 730 heures (30 jours)
        - **Hidden Size**: 128 unités
        - **Couches LSTM**: 2 couches
        - **Dropout**: 0.2
        - **Normalization**: LayerNorm + StandardScaler
        """)
    
    with col_info2:
        st.markdown("### 📊 Entraînement")
        device_info = "CUDA (GPU)" if torch.cuda.is_available() else "CPU"
        st.markdown(f"""
        - **Epochs**: 10 (entraînement complet)
        - **Batch Size**: 32
        - **Loss**: MSELoss
        - **Optimizer**: Adam (lr=0.001)
        - **Device**: {device_info}
        - **Dataset**: 11,583 heures historiques
        """)
    
    st.markdown("### 🔧 Features Utilisées (7)")
    st.markdown(f"""
    1. **Onduleur_1_Actuel** - Courant électrique de l'onduleur
    2. **Hour** - Heure du jour (0-23)
    3. **DayOfWeek** - Jour de la semaine
    4. **Is_Weekend** - Indicateur week-end
    5. **Lag_24h** - Consommation il y a 24 heures
    6. **Lag_96h** - Consommation il y a 96 heures
    7. **Target** - Consommation kW (à prédire)
    """)

st.markdown("---")
st.markdown("**⚡ Application de Prédiction Intelligente Mois Suivant | Entraîné sur GPU**")
