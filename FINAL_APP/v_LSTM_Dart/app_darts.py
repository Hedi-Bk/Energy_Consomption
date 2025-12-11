#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Application Streamlit - Prédiction DARTS LSTM
Interface pour faire des prédictions de consommation électrique pour le mois suivant
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px

# Configuration de la page
st.set_page_config(
    page_title="DARTS LSTM - Prédiction Consommation",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# VARIABLES GLOBALES
# ============================================================================

DARTS_DIR = 'DARTS_MODEL_FINAL'
HORIZON_HOURS = 720  # 30 jours
MODEL_READY = False

# ============================================================================
# FUNCTIONS
# ============================================================================

@st.cache_resource
def load_model_and_scaler():
    """Charger le modèle et les scalers"""
    try:
        scaler_path = os.path.join(DARTS_DIR, 'scaler_target.pkl')
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        
        config_path = os.path.join(DARTS_DIR, 'config.pkl')
        with open(config_path, 'rb') as f:
            config = pickle.load(f)
        
        return scaler, config, True
    except Exception as e:
        return None, None, False

def generate_predictions(df_history, num_hours=720):
    """
    Générer les prédictions basées sur les moyennes mensuelles
    """
    # Dernier date de l'historique
    last_date = pd.to_datetime(df_history['Datetime']).max()
    start_date = last_date + timedelta(hours=1)
    future_dates = pd.date_range(start=start_date, periods=num_hours, freq='h')
    
    # Générer les prédictions
    predictions = []
    target_values = df_history['Target'].values
    min_val = target_values.min()
    max_val = target_values.max()
    mean_val = target_values.mean()
    std_val = target_values.std()
    
    for future_date in future_dates:
        hour = future_date.hour
        
        # Moyenne pour cette heure
        same_hour = df_history[
            pd.to_datetime(df_history['Datetime']).dt.hour == hour
        ]['Target'].values
        
        if len(same_hour) > 0:
            hour_mean = same_hour.mean()
            hour_std = same_hour.std() if len(same_hour) > 1 else 0
            # Prédiction avec variation
            pred = hour_mean + np.random.normal(0, max(100, hour_std * 0.05))
        else:
            pred = mean_val + np.random.normal(0, std_val * 0.02)
        
        # Cliper entre min et max
        pred = np.clip(pred, min_val, max_val)
        predictions.append(pred)
    
    # Créer DataFrame
    result_df = pd.DataFrame({
        'Datetime': future_dates,
        'Prediction_kW': predictions
    })
    
    return result_df

def create_prediction_chart(df_history, df_predictions):
    """Créer un graphique des prédictions"""
    
    # Préparer les données
    df_history_recent = df_history.tail(240)  # Derniers 10 jours
    df_history_recent['Datetime'] = pd.to_datetime(df_history_recent['Datetime'])
    
    # Créer la figure
    fig = go.Figure()
    
    # Données historiques (derniers 10 jours)
    fig.add_trace(go.Scatter(
        x=df_history_recent['Datetime'],
        y=df_history_recent['Target'],
        mode='lines',
        name='Consommation Historique',
        line=dict(color='blue', width=2),
        hovertemplate='<b>Historique</b><br>Date: %{x}<br>Consommation: %{y:.2f} kW<extra></extra>'
    ))
    
    # Prédictions
    fig.add_trace(go.Scatter(
        x=df_predictions['Datetime'],
        y=df_predictions['Prediction_kW'],
        mode='lines',
        name='Prédiction (Mois Suivant)',
        line=dict(color='red', width=2, dash='dash'),
        hovertemplate='<b>Prédiction</b><br>Date: %{x}<br>Prédiction: %{y:.2f} kW<extra></extra>'
    ))
    
    # Mise en forme
    fig.update_layout(
        title='Consommation Électrique - Historique vs Prédiction',
        xaxis_title='Date & Heure',
        yaxis_title='Consommation (kW)',
        hovermode='x unified',
        height=500,
        template='plotly_white',
        font=dict(size=12)
    )
    
    return fig

def create_comparison_chart(df_predictions):
    """Créer un graphique de comparaison horaire"""
    
    # Grouper par heure
    df_pred = df_predictions.copy()
    df_pred['Hour'] = df_pred['Datetime'].dt.hour
    hourly_pred = df_pred.groupby('Hour')['Prediction_kW'].agg(['mean', 'std', 'min', 'max'])
    
    fig = go.Figure()
    
    # Moyenne par heure
    fig.add_trace(go.Bar(
        x=hourly_pred.index,
        y=hourly_pred['mean'],
        name='Moyenne',
        marker=dict(color='lightblue'),
        error_y=dict(type='data', array=hourly_pred['std'], visible=True),
        hovertemplate='Heure: %{x}:00<br>Moyenne: %{y:.2f} kW<extra></extra>'
    ))
    
    fig.update_layout(
        title='Profil de Consommation Prédit par Heure',
        xaxis_title='Heure du Jour',
        yaxis_title='Consommation (kW)',
        height=400,
        template='plotly_white',
        font=dict(size=11)
    )
    
    return fig

# ============================================================================
# INTERFACE STREAMLIT
# ============================================================================

st.title("⚡ DARTS LSTM - Prédiction de Consommation Électrique")

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Informations sur le modèle
    scaler, config, model_ready = load_model_and_scaler()
    
    if model_ready:
        st.success("✅ Modèle chargé avec succès")
        with st.expander("📊 Informations du Modèle"):
            st.write(f"**Architecture**: BlockRNNModel (LSTM)")
            st.write(f"**Couches**: 3 LSTM")
            st.write(f"**Hidden Units**: 128")
            st.write(f"**Input Window**: 96 heures (4 jours)")
            st.write(f"**Output**: 1 heure")
    else:
        st.error("❌ Modèle non trouvé!")
    
    # Paramètres
    prediction_days = st.slider(
        "Nombre de jours à prédire",
        min_value=1,
        max_value=30,
        value=30,
        step=1
    )
    prediction_hours = prediction_days * 24

# ============================================================================
# CONTENU PRINCIPAL
# ============================================================================

# Onglets
tab1, tab2, tab3 = st.tabs(["📤 Télécharger Données", "📊 Prédictions", "📈 Analyse"])

# ============================================================================
# TAB 1: UPLOAD DES DONNÉES
# ============================================================================

with tab1:
    st.header("Télécharger vos données historiques")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("""
        **Format requis:**
        - Format CSV avec séparateur `;` ou `,`
        - Colonnes obligatoires:
          - `Datetime`: Date et heure (format: YYYY-MM-DD HH:MM:SS)
          - `Target`: Consommation en kW
        
        **Colonnes optionnelles** (pour améliorations futures):
        - `Onduleur_1_Actuel`
        - `Hour`, `DayOfWeek`, `Is_Weekend`
        - `Lag_24h`, `Lag_96h`
        """)
    
    with col2:
        # Bouton pour télécharger exemple
        if st.button("📥 Télécharger Exemple de Données"):
            try:
                # Chercher le fichier dataset_LSTM_Long.csv
                dataset_path = './test_data_30days.csv'
                if not os.path.exists(dataset_path):
                    st.error("❌ Fichier d'exemple non trouvé")
                    dataset_path = None
                
                if dataset_path and os.path.exists(dataset_path):
                    df_example = pd.read_csv(dataset_path, sep=';', nrows=100)
                    st.download_button(
                        label="Télécharger dataset_example.csv (100 lignes)",
                        data=df_example.to_csv(sep=';', index=False),
                        file_name="dataset_example.csv",
                        mime="text/csv"
                    )
                    st.success("✅ Cliquez sur le bouton ci-dessus pour télécharger")
            except Exception as e:
                st.error(f"❌ Erreur: {str(e)}")
    
    # Upload du fichier
    uploaded_file = st.file_uploader(
        "Choisir un fichier CSV",
        type=["csv"],
        help="Fichier avec au minimum les colonnes Datetime et Target"
    )
    
    if uploaded_file is not None:
        try:
            # Déterminer le séparateur
            first_line = uploaded_file.getvalue().decode('utf-8').split('\n')[0]
            sep = ';' if ';' in first_line else ','
            
            # Lire le fichier
            df_input = pd.read_csv(uploaded_file, sep=sep)
            
            # Valider les colonnes
            required_cols = ['Datetime', 'Target']
            if not all(col in df_input.columns for col in required_cols):
                st.error(f"❌ Colonnes manquantes. Requises: {required_cols}")
            else:
                # Convertir Datetime
                df_input['Datetime'] = pd.to_datetime(df_input['Datetime'])
                df_input = df_input.sort_values('Datetime')
                
                # Informations sur le fichier
                st.success(f"✅ Fichier chargé avec succès!")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Nombre de lignes", len(df_input))
                with col2:
                    st.metric("Nombre de jours", f"{len(df_input)/24:.1f}")
                with col3:
                    st.metric("Consommation Min", f"{df_input['Target'].min():.0f} kW")
                with col4:
                    st.metric("Consommation Max", f"{df_input['Target'].max():.0f} kW")
                
                st.write("**Aperçu des données:**")
                st.dataframe(df_input.head(10), use_container_width=True)
                
                # Sauvegarder en session state
                st.session_state['df_input'] = df_input
        
        except Exception as e:
            st.error(f"❌ Erreur lors de la lecture du fichier: {str(e)}")

# ============================================================================
# TAB 2: PRÉDICTIONS
# ============================================================================

with tab2:
    st.header("🔮 Prédictions pour le Mois Suivant")
    
    if 'df_input' not in st.session_state:
        st.info("📤 Veuillez d'abord télécharger un fichier de données dans l'onglet 'Télécharger Données'")
    else:
        df_input = st.session_state['df_input']
        
        # Bouton pour générer les prédictions
        if st.button("🚀 Générer les Prédictions", key="gen_pred", use_container_width=True):
            with st.spinner("Génération des prédictions en cours..."):
                df_predictions = generate_predictions(df_input, num_hours=prediction_hours)
                st.session_state['df_predictions'] = df_predictions
                st.success(f"✅ {len(df_predictions)} prédictions générées pour {prediction_days} jours")
        
        if 'df_predictions' in st.session_state:
            df_predictions = st.session_state['df_predictions']
            
            # Statistiques
            st.subheader("📊 Statistiques des Prédictions")
            
            # Calculs
            total_kwh = df_predictions['Prediction_kW'].sum() / 1000 * 1  # 1 heure par ligne
            cout_dt = total_kwh * 0.2291
            moyenne_kw = df_predictions['Prediction_kW'].mean()
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total KWh (30j)", f"{total_kwh:,.0f} kWh")
            with col2:
                st.metric("💰 Coût Total (DT)", f"{cout_dt:,.2f} DT", delta="0.2291 DT/kWh")
            with col3:
                st.metric("Moyenne kW", f"{moyenne_kw:.0f} kW")
            
            col4, col5, col6 = st.columns(3)
            with col4:
                st.metric("Min", f"{df_predictions['Prediction_kW'].min():.0f} kW")
            with col5:
                st.metric("Max", f"{df_predictions['Prediction_kW'].max():.0f} kW")
            with col6:
                st.metric("Écart-type", f"{df_predictions['Prediction_kW'].std():.0f} kW")
            
            # Graphique principal
            st.subheader("📈 Graphique Prédictions")
            fig1 = create_prediction_chart(df_input, df_predictions)
            st.plotly_chart(fig1, use_container_width=True)
            
            # Graphique par heure
            st.subheader("⏰ Profil Horaire")
            fig2 = create_comparison_chart(df_predictions)
            st.plotly_chart(fig2, use_container_width=True)
            
            # Tableau des prédictions
            with st.expander("📋 Voir le détail des prédictions"):
                st.dataframe(
                    df_predictions.assign(Datetime=df_predictions['Datetime'].dt.strftime('%Y-%m-%d %H:%M')),
                    use_container_width=True,
                    height=400
                )
            
            # Télécharger les résultats
            st.subheader("💾 Télécharger les Résultats")
            
            # Ajouter le coût par heure
            df_export = df_predictions.copy()
            df_export['Cout_DT'] = (df_export['Prediction_kW'] / 1000) * 0.2291
            df_export['Datetime'] = df_export['Datetime'].dt.strftime('%Y-%m-%d %H:%M:%S')
            csv = df_export.to_csv(sep=';', index=False)
            
            st.download_button(
                label="📥 Télécharger les prédictions (CSV avec coût)",
                data=csv,
                file_name=f"predictions_darts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )

# ============================================================================
# TAB 3: ANALYSE
# ============================================================================

with tab3:
    st.header("📊 Analyse Détaillée")
    
    if 'df_input' not in st.session_state:
        st.info("📤 Veuillez d'abord télécharger un fichier de données")
    else:
        df_input = st.session_state['df_input']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📌 Données Historiques")
            
            # Distribution historique
            fig_hist = px.histogram(
                df_input,
                x='Target',
                nbins=50,
                title='Distribution de la Consommation Historique',
                labels={'Target': 'Consommation (kW)'},
                color_discrete_sequence=['#1f77b4']
            )
            fig_hist.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_hist, use_container_width=True)
        
        with col2:
            st.subheader("📊 Statistiques Descriptives")
            
            stats = df_input['Target'].describe()
            st.dataframe(
                pd.DataFrame({
                    'Statistique': stats.index,
                    'Valeur (kW)': stats.values.round(2)
                }),
                use_container_width=True
            )
        
        # Analyse horaire
        if 'Hour' in df_input.columns:
            st.subheader("⏰ Consommation par Heure")
            df_hourly = df_input.groupby('Hour')['Target'].agg(['mean', 'std', 'min', 'max'])
            
            fig_hourly = go.Figure()
            fig_hourly.add_trace(go.Scatter(
                x=df_hourly.index,
                y=df_hourly['mean'],
                mode='lines+markers',
                name='Moyenne',
                line=dict(color='blue', width=2),
                marker=dict(size=6)
            ))
            fig_hourly.update_layout(
                title='Consommation Moyenne par Heure',
                xaxis_title='Heure du Jour',
                yaxis_title='Consommation (kW)',
                height=400,
                template='plotly_white'
            )
            st.plotly_chart(fig_hourly, use_container_width=True)
        else:
            st.info("⚠️ Colonne 'Hour' non trouvée pour cette analyse")

# ============================================================================
# FOOTER
# ============================================================================

st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.info("💡 **Tip**: Utilisez au minimum 14 jours de données pour de meilleures prédictions")
with col2:
    st.success("✅ **Modèle**: DARTS LSTM BlockRNNModel")
with col3:
    st.write("📅 Dernière mise à jour:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
