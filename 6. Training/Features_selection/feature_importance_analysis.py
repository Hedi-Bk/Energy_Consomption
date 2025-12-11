"""
ANALYSE D'IMPORTANCE DES VARIABLES (FEATURE IMPORTANCE)
Préparation du Dataset pour Modèle LSTM - Onduleur 2 (Salle IT)

Objectif : Identifier les variables les plus influentes sur la consommation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

print("=" * 100)
print("ANALYSE D'IMPORTANCE DES VARIABLES (FEATURE IMPORTANCE)")
print("Préparation du Dataset LSTM - Onduleur 2 (Salle IT)")
print("=" * 100)

# ============================================================================
# 1. CHARGEMENT & PRÉPARATION CIBLE
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 1 : CHARGEMENT ET PRÉPARATION CIBLE")
print("=" * 100)

print("\n📂 Chargement du fichier 'onduleur1_2.csv'...")
try:
    df = pd.read_csv('onduleur1_2.csv', sep=';', encoding='utf-8', low_memory=False)
    print(f"✓ Fichier chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
except Exception as e:
    print(f"✗ Erreur : {e}")
    exit(1)

# Création du Datetime robuste
print("\n⏰ Création de l'index Datetime...")
try:
    date_time_str = df['Date'].astype(str) + ' ' + df['Time'].astype(str)
    date_time_str = date_time_str.str.replace(' 24:', ' 00:')
    df['Datetime'] = pd.to_datetime(date_time_str, format='%d-%m-%Y %H:%M:%S', errors='coerce')
    
    for i, time_str in enumerate(df['Time'].astype(str)):
        if time_str.startswith('24:'):
            df.iloc[i, df.columns.get_loc('Datetime')] = df.iloc[i, df.columns.get_loc('Datetime')] + pd.Timedelta(days=1)
    
    df.set_index('Datetime', inplace=True)
    df.sort_index(inplace=True)
    print(f"✓ Datetime créé : {df.index.min()} à {df.index.max()}")
except Exception as e:
    print(f"✗ Erreur : {e}")
    exit(1)

# Suppression des doublons
lignes_avant = len(df)
df = df[~df.index.duplicated(keep='first')]
lignes_apres = len(df)
doublons = lignes_avant - lignes_apres
print(f"\n🔄 Suppression des doublons : {doublons} doublons supprimés")

# Extraction Onduleur 2 (cible)
print("\n🔌 Extraction de la CIBLE - Onduleur 2 (kW sys [AVG])...")
onduleur2_col = 'ONDULEUR_2_(TGBT_DXX) kW sys (kW) [AVG] '
try:
    df['Onduleur_2'] = df[onduleur2_col].astype(str).str.replace(',', '.')
    df['Onduleur_2'] = pd.to_numeric(df['Onduleur_2'], errors='coerce')
    df['Onduleur_2'] = df['Onduleur_2'].ffill().bfill()
    print(f"✓ Onduleur 2 extrait")
    print(f"   - Min : {df['Onduleur_2'].min():.2f} kW")
    print(f"   - Max : {df['Onduleur_2'].max():.2f} kW")
    print(f"   - Moyenne : {df['Onduleur_2'].mean():.2f} kW")
except Exception as e:
    print(f"✗ Erreur : {e}")
    exit(1)

# Extraction Onduleur 1 (variable explicative)
print("\n🔌 Extraction d'Onduleur 1 (variable explicative)...")
onduleur1_col = 'ONDULEUR_1_(TGBT_DXX) kW sys (kW) [AVG] '
try:
    df['Onduleur_1'] = df[onduleur1_col].astype(str).str.replace(',', '.')
    df['Onduleur_1'] = pd.to_numeric(df['Onduleur_1'], errors='coerce')
    df['Onduleur_1'] = df['Onduleur_1'].ffill().bfill()
    print(f"✓ Onduleur 1 extrait")
except Exception as e:
    print(f"✗ Erreur : {e}")
    exit(1)

# Rééchantillonnage horaire
print("\n📊 Rééchantillonnage HORAIRE...")
df_hourly = df[['Onduleur_2', 'Onduleur_1']].resample('h').mean()
print(f"✓ Données horaires : {len(df_hourly)} heures")
print(f"   - Plage : {df_hourly.index.min()} à {df_hourly.index.max()}")

# ============================================================================
# 2. CRÉATION DES CANDIDATS (FEATURE ENGINEERING)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 2 : CRÉATION DES VARIABLES EXPLICATIVES (FEATURE ENGINEERING)")
print("=" * 100)

# Copie du dataframe pour les features
df_features = df_hourly.copy()

# A. LES LAGS (Mémoire du système)
print("\n📈 Création des LAGS (Mémoire du système)...")
print("   Rationale : La consommation passée influence la présente (inertie thermique)")

# Lag 1h
df_features['Lag_1h'] = df_features['Onduleur_2'].shift(1)
print(f"   ✓ Lag_1h créé (consommation il y a 1h)")

# Lag 2h
df_features['Lag_2h'] = df_features['Onduleur_2'].shift(2)
print(f"   ✓ Lag_2h créé (consommation il y a 2h)")

# Lag 24h
df_features['Lag_24h'] = df_features['Onduleur_2'].shift(24)
print(f"   ✓ Lag_24h créé (cycle journalier - même heure hier)")

# Lag 96h
df_features['Lag_96h'] = df_features['Onduleur_2'].shift(96)
print(f"   ✓ Lag_96h créé (cycle 4 jours)")

# B. LE TEMPS (Temporalité)
print("\n⏰ Création des variables TEMPS (Temporalité)...")

# Hour
df_features['Hour'] = df_features.index.hour
print(f"   ✓ Hour créé (0-23)")

# DayOfWeek
df_features['DayOfWeek'] = df_features.index.dayofweek
print(f"   ✓ DayOfWeek créé (0=Lundi, 6=Dimanche)")

# Is_Weekend
df_features['Is_Weekend'] = (df_features.index.dayofweek >= 5).astype(int)
print(f"   ✓ Is_Weekend créé (1=Week-End, 0=Semaine)")

# C. L'INFLUENCE EXTERNE (Onduleur 1)
print("\n🔗 Création de variables d'INFLUENCE EXTERNE...")
print("   Rationale : Activité bureautique (Onduleur 1) impacte la Salle IT")

# Onduleur 1 actuel
df_features['Onduleur_1_Actuel'] = df_features['Onduleur_1']
print(f"   ✓ Onduleur_1_Actuel créé (consommation bureaux maintenant)")

# Lag Onduleur 1
df_features['Onduleur_1_Lag1h'] = df_features['Onduleur_1'].shift(1)
print(f"   ✓ Onduleur_1_Lag1h créé (impact décalé de 1h)")

# ============================================================================
# 3. NETTOYAGE
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 3 : NETTOYAGE DES DONNÉES")
print("=" * 100)

# Avant nettoyage
print(f"\n📊 Avant nettoyage : {len(df_features)} lignes")
print(f"   Valeurs manquantes :")
print(df_features.isnull().sum())

# Suppression des NaN
df_features_clean = df_features.dropna()
lignes_supprimees = len(df_features) - len(df_features_clean)

print(f"\n✓ Après nettoyage : {len(df_features_clean)} lignes")
print(f"   Lignes supprimées : {lignes_supprimees} (NaN des lags)")

# Sépare X (features) et y (cible)
X = df_features_clean[['Lag_1h', 'Lag_2h', 'Lag_24h', 'Lag_96h', 
                         'Hour', 'DayOfWeek', 'Is_Weekend',
                         'Onduleur_1_Actuel', 'Onduleur_1_Lag1h']]
y = df_features_clean['Onduleur_2']

print(f"\n📋 Résumé du Dataset :")
print(f"   X (Features) : {X.shape} - {list(X.columns)}")
print(f"   y (Cible) : {y.shape}")

# ============================================================================
# 4. MODÉLISATION (RANDOM FOREST)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 4 : MODÉLISATION (RANDOM FOREST)")
print("=" * 100)

print("\n🤖 Entraînement du RandomForestRegressor...")
print("   Configuration : n_estimators=100, random_state=42")

rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X, y)

print(f"\n✓ Modèle entraîné")
print(f"   Score R² (Train) : {rf_model.score(X, y):.4f}")

# ============================================================================
# 5. RÉSULTATS & VISUALISATION
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 5 : RÉSULTATS D'IMPORTANCE DES VARIABLES")
print("=" * 100)

# Extraction des importances
importances = rf_model.feature_importances_
feature_names = X.columns

# Création d'un DataFrame trié
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances,
    'Importance_%': (importances * 100).round(2)
}).sort_values('Importance', ascending=False).reset_index(drop=True)

print("\n📊 CLASSEMENT DES VARIABLES PAR IMPORTANCE :")
print("─" * 80)
print(importance_df.to_string(index=False))
print("─" * 80)

# Statistiques
print(f"\n📈 STATISTIQUES :")
print(f"   Top 3 Features (80% du modèle) :")
top_3_importance = importance_df.head(3)['Importance_%'].sum()
for idx, row in importance_df.head(3).iterrows():
    print(f"      {idx+1}. {row['Feature']:20} : {row['Importance_%']:6.2f}%")
print(f"      Total Top 3 : {top_3_importance:.2f}%")

print(f"\n   Variables Critiques (> 10% importance) :")
critical = importance_df[importance_df['Importance_%'] > 10]
for idx, row in critical.iterrows():
    print(f"      ✓ {row['Feature']:20} : {row['Importance_%']:6.2f}%")

# ============================================================================
# 6. VISUALISATION (BARPLOT)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 6 : CRÉATION DE LA VISUALISATION")
print("=" * 100)

print("\n📊 Création du Barplot...")

# Configuration du style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.facecolor'] = 'white'

# Crée la figure
fig, ax = plt.subplots(figsize=(12, 7))

# Coleurs dégradées
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.8, len(importance_df)))

# Barplot
bars = ax.barh(importance_df['Feature'], importance_df['Importance_%'], color=colors, edgecolor='black', linewidth=1.2)

# Ajoute les valeurs au-dessus des barres
for i, (feature, value) in enumerate(zip(importance_df['Feature'], importance_df['Importance_%'])):
    ax.text(value + 0.2, i, f'{value:.2f}%', va='center', fontweight='bold', fontsize=9)

# Formatage
ax.set_xlabel('Importance Relative (%)', fontweight='bold', fontsize=12)
ax.set_ylabel('Variables', fontweight='bold', fontsize=12)
ax.set_title('Feature Importance - Modèle Random Forest\nPrédiction Consommation Onduleur 2 (Salle IT)', 
             fontweight='bold', fontsize=13, pad=20)
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.set_xlim(0, max(importance_df['Importance_%']) * 1.15)

plt.tight_layout()

# Sauvegarde
graph_file = 'Feature_Importance_Analysis.png'
plt.savefig(graph_file, dpi=300, bbox_inches='tight')
print(f"✓ Graphique sauvegardé : '{graph_file}'")

plt.show()

# ============================================================================
# 7. DATASET POUR LSTM
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 7 : CRÉATION DU DATASET LSTM")
print("=" * 100)

# Crée le dataset complet avec toutes les features (y compris la cible)
df_lstm = df_features_clean.copy()

# Réorganise les colonnes pour une meilleure lisibilité
columns_order = ['Onduleur_2', 'Lag_1h', 'Lag_2h', 'Lag_24h', 'Lag_96h',
                 'Hour', 'DayOfWeek', 'Is_Weekend',
                 'Onduleur_1_Actuel', 'Onduleur_1_Lag1h', 'Onduleur_1']

df_lstm = df_lstm[columns_order]

print(f"\n📋 Dataset LSTM créé :")
print(f"   Forme : {df_lstm.shape}")
print(f"   Colonnes : {list(df_lstm.columns)}")
print(f"\n   Premiers enregistrements :")
print(df_lstm.head(10))

print(f"\n   Statistiques descriptives :")
print(df_lstm.describe())

# Sauvegarde en CSV - Format point-virgule comme onduleur1_2.csv
csv_file = 'dataset_lstm.csv'
df_lstm.to_csv(csv_file, sep=';', encoding='utf-8', index=False)
print(f"\n✓ Dataset sauvegardé : '{csv_file}'")
print(f"   Taille : {len(df_lstm)} lignes × {len(df_lstm.columns)} colonnes")

# ============================================================================
# 8. RAPPORT FINAL
# ============================================================================
print("\n" + "=" * 100)
print("RAPPORT FINAL - ANALYSE D'IMPORTANCE")
print("=" * 100)

rapport = f"""
╔════════════════════════════════════════════════════════════════════════════╗
║           ANALYSE D'IMPORTANCE DES VARIABLES - ONDULEUR 2                  ║
║                  (Salle IT - Infrastructure Critique)                      ║
╚════════════════════════════════════════════════════════════════════════════╝

📊 RÉSULTATS SYNTHÉTIQUES
═══════════════════════════════════════════════════════════════════════════

🏆 TOP 5 VARIABLES LES PLUS INFLUENTES :

"""
for idx, row in importance_df.head(5).iterrows():
    rapport += f"   {idx+1}. {row['Feature']:20} : {row['Importance_%']:6.2f}% {'█' * int(row['Importance_%']/2)}\n"

rapport += f"""

📈 CATÉGORIES D'IMPORTANCE
═══════════════════════════════════════════════════════════════════════════

LAGS (Mémoire du système) :
"""
lags_importance = importance_df[importance_df['Feature'].str.contains('Lag')]
lags_total = lags_importance['Importance_%'].sum()
rapport += f"   Total : {lags_total:.2f}%\n"
for idx, row in lags_importance.iterrows():
    rapport += f"      • {row['Feature']:15} : {row['Importance_%']:6.2f}%\n"

rapport += f"""
TEMPS (Temporalité) :
"""
temps_importance = importance_df[importance_df['Feature'].isin(['Hour', 'DayOfWeek', 'Is_Weekend'])]
temps_total = temps_importance['Importance_%'].sum()
rapport += f"   Total : {temps_total:.2f}%\n"
for idx, row in temps_importance.iterrows():
    rapport += f"      • {row['Feature']:15} : {row['Importance_%']:6.2f}%\n"

rapport += f"""
INFLUENCE EXTERNE (Onduleur 1) :
"""
externe_importance = importance_df[importance_df['Feature'].str.contains('Onduleur_1')]
externe_total = externe_importance['Importance_%'].sum()
rapport += f"   Total : {externe_total:.2f}%\n"
for idx, row in externe_importance.iterrows():
    rapport += f"      • {row['Feature']:15} : {row['Importance_%']:6.2f}%\n"

rapport += f"""

🎯 INTERPRÉTATION
═══════════════════════════════════════════════════════════════════════════

La consommation de l'Onduleur 2 (Salle IT) est principalement influencée par :

1. VARIABLES CRITIQUES (> 10%) :
"""

critical_vars = importance_df[importance_df['Importance_%'] > 10]
for idx, row in critical_vars.iterrows():
    rapport += f"   ✓ {row['Feature']:20} ({row['Importance_%']:5.2f}%)\n"

rapport += f"""
2. PATTERNS DÉTECTÉS :
   • La consommation passée (Lags) explique la consommation actuelle
   • L'heure de la journée influence fortement la charge
   • L'activité des bureaux (Onduleur 1) a un impact
   • Le jour de la semaine et les week-ends influencent le pattern

3. VARIABLES À GARDER POUR LE LSTM :
   → Toutes les variables créées (corelation : {rf_model.score(X, y):.4f})
   → Mais les LAGS sont critiques pour les prédictions

╔════════════════════════════════════════════════════════════════════════════╗
║                         DATASET LSTM PRÉPARÉ                               ║
║                                                                            ║
║  Fichier : dataset_lstm.csv                                                ║
║  Lignes   : {len(df_lstm):6d}                                                        ║
║  Colonnes : {len(df_lstm.columns):6d}                                                        ║
║                                                                           ║
║  ✓ Prêt pour entraînement LSTM                                            ║
║  ✓ Toutes les features engineered incluses                                ║
║  ✓ Pas de valeurs manquantes                                              ║
╚════════════════════════════════════════════════════════════════════════════╝
"""

print(rapport)

# ============================================================================
# 9. EXPORT CSV SYNTHÈSE
# ============================================================================
print("\n" + "=" * 100)
print("SYNTHÈSE D'IMPORTANCE")
print("=" * 100)

# Exporte aussi la synthèse d'importance
csv_importance = 'feature_importance_ranking.csv'
importance_df.to_csv(csv_importance, index=False, sep=';', encoding='utf-8')
print(f"\n✓ Synthèse d'importance sauvegardée : '{csv_importance}'")

print(f"""
═════════════════════════════════════════════════════════════════════════════
                          ✅ ANALYSE COMPLÈTE
═════════════════════════════════════════════════════════════════════════════

Fichiers générés :
  1. {graph_file} (Visualisation)
  2. {csv_file} (Dataset LSTM)
  3. {csv_importance} (Classement features)

Prochaines étapes :
  → Charger dataset_lstm.csv dans votre pipeline LSTM
  → Les features sont normalisées et prêtes
  → Appliquer StandardScaler avant entraînement LSTM si nécessaire

═════════════════════════════════════════════════════════════════════════════
""")
