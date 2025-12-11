"""
Script de Calcul des Agrégats Énergétiques pour l'Onduleur 2 (Salle IT)
Paramètres de Consommation & Facturation
"""

import pandas as pd
import numpy as np
from datetime import datetime
import sys

# ============================================================================
# 1. CHARGEMENT DES DONNÉES
# ============================================================================
print("=" * 80)
print("ÉTAPE 1 : CHARGEMENT DES DONNÉES")
print("=" * 80)

# Chemins des fichiers
file_path = r"onduleur1_2.csv"

try:
    # Charge le fichier CSV avec séparateur point-virgule
    print(f"Chargement de {file_path}...")
    df = pd.read_csv(file_path, sep=';', encoding='utf-8', low_memory=False)
    print(f"✓ Fichier chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
except Exception as e:
    print(f"✗ Erreur lors du chargement : {e}")
    sys.exit(1)

# Affiche les noms de colonnes disponibles pour identifier la colonne Onduleur 2
print("\n📋 Colonnes disponibles (extrait) :")
onduleur2_cols = [col for col in df.columns if 'kW sys' in col and ('ONDULEUR_2' in col or 'Salle IT' in col.upper() or 'SAL_DATA_ROOM' in col.upper())]
print(f"Colonnes potentielles pour Onduleur 2 : {onduleur2_cols}")

# Si pas de colonne explicite Onduleur 2, cherche les variantes
if not onduleur2_cols:
    all_kw_cols = [col for col in df.columns if 'kW sys' in col]
    print(f"\nTous les colonnes 'kW sys' disponibles : {all_kw_cols}")
    if len(all_kw_cols) >= 2:
        # Prend la 2ème colonne (Onduleur 2)
        onduleur2_col = all_kw_cols[1]
        print(f"→ Sélection de la colonne Onduleur 2 : {onduleur2_col}")
    else:
        print("✗ Impossible de localiser la colonne Onduleur 2")
        sys.exit(1)
else:
    onduleur2_col = onduleur2_cols[0]

# Création du Datetime robuste
print("\n⏰ Création de l'index Datetime...")
try:
    # Combine les colonnes Date et Time
    # Gère les cas où l'heure peut être 24:00:00
    date_time_str = df['Date'].astype(str) + ' ' + df['Time'].astype(str)
    
    # Remplace 24:00:00 par 00:00:00 du jour suivant
    date_time_str = date_time_str.str.replace(' 24:', ' 00:')
    
    df['Datetime'] = pd.to_datetime(date_time_str, format='%d-%m-%Y %H:%M:%S', errors='coerce')
    
    # Pour les cas où 24:00:00 a été remplacé, ajoute 1 jour
    for i, time_str in enumerate(df['Time'].astype(str)):
        if time_str.startswith('24:'):
            df.iloc[i, df.columns.get_loc('Datetime')] = df.iloc[i, df.columns.get_loc('Datetime')] + pd.Timedelta(days=1)
    
    df.set_index('Datetime', inplace=True)
    df.sort_index(inplace=True)
    print(f"✓ Datetime créé : {df.index.min()} à {df.index.max()}")
except Exception as e:
    print(f"✗ Erreur lors de la création du Datetime : {e}")
    sys.exit(1)

# Sélectionne la colonne Puissance de l'Onduleur 2
print(f"\n🔌 Extraction de la colonne Puissance Onduleur 2...")
try:
    puissance_col = onduleur2_col
    df_onduleur2 = df[[puissance_col]].copy()
    df_onduleur2.rename(columns={puissance_col: 'Puissance_kW'}, inplace=True)
    
    # Remplace les virgules par des points et convertit en float
    df_onduleur2['Puissance_kW'] = df_onduleur2['Puissance_kW'].astype(str).str.replace(',', '.')
    df_onduleur2['Puissance_kW'] = pd.to_numeric(df_onduleur2['Puissance_kW'], errors='coerce')
    
    # Comble les trous avec forward fill
    df_onduleur2['Puissance_kW'] = df_onduleur2['Puissance_kW'].ffill().bfill()
    
    print(f"✓ Colonne extraite : {len(df_onduleur2)} lignes")
    print(f"   - Min : {df_onduleur2['Puissance_kW'].min():.2f} kW")
    print(f"   - Max : {df_onduleur2['Puissance_kW'].max():.2f} kW")
    print(f"   - Moyenne : {df_onduleur2['Puissance_kW'].mean():.2f} kW")
    print(f"   - Valeurs manquantes restantes : {df_onduleur2['Puissance_kW'].isna().sum()}")
except Exception as e:
    print(f"✗ Erreur lors de l'extraction : {e}")
    sys.exit(1)

# ============================================================================
# 2. CALCUL DE L'ÉNERGIE (kW -> kWh)
# ============================================================================
print("\n" + "=" * 80)
print("ÉTAPE 2 : CALCUL DE L'ÉNERGIE (kW → kWh)")
print("=" * 80)

# Rééchantillonne sur une base HORAIRE en prenant la moyenne
print("Rééchantillonnage HORAIRE (moyenne)...")
df_hourly = df_onduleur2.resample('h').mean()
print(f"✓ Données horaires : {len(df_hourly)} lignes")

# Énergie horaire (kWh) = Puissance moyenne (kW) * 1h
df_hourly.rename(columns={'Puissance_kW': 'Energie_kWh'}, inplace=True)
print(f"✓ Conversion kW → kWh (avec pas = 1h) : Energie_kWh = Puissance_kW × 1h")

# ============================================================================
# 3. AGRÉGATION (Resampling)
# ============================================================================
print("\n" + "=" * 80)
print("ÉTAPE 3 : AGRÉGATION - CRÉATION DES 3 DATAFRAMES")
print("=" * 80)

# A. CONSOMMATION JOURNALIÈRE
print("\nA. Consommation JOURNALIÈRE (par Jour)...")
CONSO_JOUR = df_hourly.resample('D').sum()
CONSO_JOUR.rename(columns={'Energie_kWh': 'Conso_Journaliere_kWh'}, inplace=True)
print(f"✓ {len(CONSO_JOUR)} jours")
print(f"   - Conso min : {CONSO_JOUR['Conso_Journaliere_kWh'].min():.2f} kWh")
print(f"   - Conso max : {CONSO_JOUR['Conso_Journaliere_kWh'].max():.2f} kWh")
print(f"   - Conso moy : {CONSO_JOUR['Conso_Journaliere_kWh'].mean():.2f} kWh")

# B. CONSOMMATION HEBDOMADAIRE
print("\nB. Consommation HEBDOMADAIRE (par Semaine)...")
CONSO_HEBDO = df_hourly.resample('W').sum()
CONSO_HEBDO.rename(columns={'Energie_kWh': 'Conso_Hebdo_kWh'}, inplace=True)
print(f"✓ {len(CONSO_HEBDO)} semaines")
print(f"   - Conso min : {CONSO_HEBDO['Conso_Hebdo_kWh'].min():.2f} kWh")
print(f"   - Conso max : {CONSO_HEBDO['Conso_Hebdo_kWh'].max():.2f} kWh")
print(f"   - Conso moy : {CONSO_HEBDO['Conso_Hebdo_kWh'].mean():.2f} kWh")

# C. CONSOMMATION MENSUELLE
print("\nC. Consommation MENSUELLE (par Mois)...")
CONSO_MOIS = df_hourly.resample('ME').sum()
CONSO_MOIS.rename(columns={'Energie_kWh': 'Conso_Mensuelle_kWh'}, inplace=True)
print(f"✓ {len(CONSO_MOIS)} mois")
print(f"   - Conso min : {CONSO_MOIS['Conso_Mensuelle_kWh'].min():.2f} kWh")
print(f"   - Conso max : {CONSO_MOIS['Conso_Mensuelle_kWh'].max():.2f} kWh")
print(f"   - Conso moy : {CONSO_MOIS['Conso_Mensuelle_kWh'].mean():.2f} kWh")

# ============================================================================
# 4. ESTIMATION FACTURATION
# ============================================================================
print("\n" + "=" * 80)
print("ÉTAPE 4 : ESTIMATION FACTURATION")
print("=" * 80)

# Hypothèse de prix : 0.350 TND par kWh (prix moyen industriel)
# Note: L'instruction indique 0.291 dans la formule, on utilise cette valeur
PRIX_TND_PAR_KWH = 0.291

print(f"Prix appliqué : {PRIX_TND_PAR_KWH} TND/kWh")

# Ajoute les colonnes de coût estimé
CONSO_JOUR['Cout_Estime_TND'] = CONSO_JOUR['Conso_Journaliere_kWh'] * PRIX_TND_PAR_KWH
CONSO_HEBDO['Cout_Estime_TND'] = CONSO_HEBDO['Conso_Hebdo_kWh'] * PRIX_TND_PAR_KWH
CONSO_MOIS['Cout_Estime_TND'] = CONSO_MOIS['Conso_Mensuelle_kWh'] * PRIX_TND_PAR_KWH

print(f"✓ Colonne 'Cout_Estime_TND' ajoutée à chaque DataFrame")

# ============================================================================
# 5. STATISTIQUES DESCRIPTIVES
# ============================================================================
print("\n" + "=" * 80)
print("ÉTAPE 5 : STATISTIQUES DESCRIPTIVES")
print("=" * 80)

# Consommation totale sur toute la période
conso_totale = df_hourly['Energie_kWh'].sum()
cout_total = conso_totale * PRIX_TND_PAR_KWH

print(f"\n📊 CONSOMMATION TOTALE SUR LA PÉRIODE COMPLÈTE :")
print(f"   Période : {df_hourly.index.min().date()} à {df_hourly.index.max().date()}")
print(f"   Énergie totale : {conso_totale:,.2f} kWh")
print(f"   Coût estimé total : {cout_total:,.2f} TND")

# Journée la plus coûteuse
jour_plus_couteux = CONSO_JOUR['Cout_Estime_TND'].idxmax()
cout_jour_plus_couteux = CONSO_JOUR['Cout_Estime_TND'].max()
conso_jour_plus_couteux = CONSO_JOUR['Conso_Journaliere_kWh'].loc[jour_plus_couteux]

print(f"\n📈 JOURNÉE LA PLUS COÛTEUSE :")
print(f"   Date : {jour_plus_couteux.date()}")
print(f"   Consommation : {conso_jour_plus_couteux:,.2f} kWh")
print(f"   Coût : {cout_jour_plus_couteux:,.2f} TND")

# Moyenne de consommation par mois
moy_conso_mois = CONSO_MOIS['Conso_Mensuelle_kWh'].mean()
moy_cout_mois = CONSO_MOIS['Cout_Estime_TND'].mean()

print(f"\n📅 MOYENNE DE CONSOMMATION PAR MOIS :")
print(f"   Énergie moyenne : {moy_conso_mois:,.2f} kWh/mois")
print(f"   Coût moyen : {moy_cout_mois:,.2f} TND/mois")

# ============================================================================
# 6. EXPORT EXCEL
# ============================================================================
print("\n" + "=" * 80)
print("ÉTAPE 6 : EXPORT EXCEL")
print("=" * 80)

output_file = "Rapport_Conso_Facturation.xlsx"

try:
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # Onglet 1 : Jour
        CONSO_JOUR.to_excel(writer, sheet_name='Jour')
        print(f"✓ Onglet 'Jour' créé ({len(CONSO_JOUR)} lignes)")
        
        # Onglet 2 : Semaine
        CONSO_HEBDO.to_excel(writer, sheet_name='Semaine')
        print(f"✓ Onglet 'Semaine' créé ({len(CONSO_HEBDO)} lignes)")
        
        # Onglet 3 : Mois
        CONSO_MOIS.to_excel(writer, sheet_name='Mois')
        print(f"✓ Onglet 'Mois' créé ({len(CONSO_MOIS)} lignes)")
    
    print(f"\n✅ Fichier Excel '{output_file}' créé avec succès !")
    print(f"   Emplacement : {output_file}")
    
except ImportError:
    print("✗ openpyxl non disponible, tentative avec xlsxwriter...")
    try:
        with pd.ExcelWriter(output_file, engine='xlsxwriter') as writer:
            CONSO_JOUR.to_excel(writer, sheet_name='Jour')
            CONSO_HEBDO.to_excel(writer, sheet_name='Semaine')
            CONSO_MOIS.to_excel(writer, sheet_name='Mois')
        print(f"✅ Fichier Excel '{output_file}' créé avec succès !")
    except Exception as e:
        print(f"✗ Erreur lors de l'export Excel : {e}")

# ============================================================================
# RÉSUMÉ FINAL
# ============================================================================
print("\n" + "=" * 80)
print("✅ RÉSUMÉ FINAL")
print("=" * 80)
print(f"""
📌 ONDULEUR 2 (Salle IT) - RAPPORT CONSOMMATION & FACTURATION

Période d'analyse : {df_hourly.index.min().date()} → {df_hourly.index.max().date()}

AGRÉGATS GÉNÉRÉS :
  • DataFrame Journalier : {len(CONSO_JOUR)} jours
  • DataFrame Hebdomadaire : {len(CONSO_HEBDO)} semaines
  • DataFrame Mensuel : {len(CONSO_MOIS)} mois

MÉTRIQUES CLÉS :
  • Consommation totale : {conso_totale:,.2f} kWh
  • Coût total estimé : {cout_total:,.2f} TND
  • Consommation journalière moyenne : {CONSO_JOUR['Conso_Journaliere_kWh'].mean():,.2f} kWh
  • Journée la plus consommatrice : {jour_plus_couteux.date()} ({cout_jour_plus_couteux:,.2f} TND)

FICHIERS DE SORTIE :
  ✓ {output_file} (3 onglets : Jour, Semaine, Mois)
""")
print("=" * 80)
