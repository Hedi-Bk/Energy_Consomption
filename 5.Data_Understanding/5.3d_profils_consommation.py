"""
PROFILS DE CONSOMMATION - SECTION 5.d
Comparaison Études vs Vacances - Onduleur 2 (Salle IT)

Analyse cyclique valable pour toutes les années
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')

print("=" * 100)
print("PROFILS DE CONSOMMATION - ONDULEUR 2 (SALLE IT)")
print("Section 5.d : Analyses Comparatives (Études vs Vacances)")
print("=" * 100)

# ============================================================================
# 1. CHARGEMENT ET NETTOYAGE
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 1 : CHARGEMENT ET NETTOYAGE DES DONNÉES")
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

# Sélection et conversion de la colonne Puissance
print("\n🔌 Extraction de la colonne 'Puissance' (kW sys [AVG] Onduleur 2)...")
onduleur2_col = 'ONDULEUR_2_(TGBT_DXX) kW sys (kW) [AVG] '
try:
    df['Puissance'] = df[onduleur2_col].astype(str).str.replace(',', '.')
    df['Puissance'] = pd.to_numeric(df['Puissance'], errors='coerce')
    
    # Forward fill & backward fill
    df['Puissance'] = df['Puissance'].ffill().bfill()
    
    print(f"✓ Colonne extraite et convertie : {len(df)} lignes")
    print(f"   - Min : {df['Puissance'].min():.2f} kW")
    print(f"   - Max : {df['Puissance'].max():.2f} kW")
    print(f"   - Moyenne : {df['Puissance'].mean():.2f} kW")
except Exception as e:
    print(f"✗ Erreur : {e}")
    exit(1)

# ============================================================================
# 2. CRÉATION DES CATÉGORIES (FEATURE ENGINEERING)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 2 : CRÉATION DES CATÉGORIES (FEATURE ENGINEERING)")
print("=" * 100)

# Type de jour : Semaine vs Week-End
print("\n📅 Création de la colonne 'Type_Jour'...")
df['Type_Jour'] = df.index.dayofweek.map(lambda x: 'Week-End' if x >= 5 else 'Semaine')
print(f"✓ Type_Jour créé")
print(f"   - Semaines : {(df['Type_Jour'] == 'Semaine').sum()} lignes ")
print(f"   - Week-End : {(df['Type_Jour'] == 'Week-End').sum()} lignes ")

# Période de la journée : Jour vs Nuit
print("\n🌅 Création de la colonne 'Periode_Jour'...")
hour = df.index.hour
df['Periode_Jour'] = df.index.hour.map(
    lambda h: 'Jour' if 7 <= h <= 19 else 'Nuit'
)
print(f"✓ Periode_Jour créé")
print(f"   - Jour (07h-19h) : {(df['Periode_Jour'] == 'Jour').sum()} mesures")
print(f"   - Nuit (20h-06h) : {(df['Periode_Jour'] == 'Nuit').sum()} mesures")

# Saison
print("\n🌡️  Création de la colonne 'Saison'...")
month = df.index.month
def get_saison(m):
    
    if m in [12, 1, 2]:
        return 'Hiver'
    elif m in [3, 4, 5]:
        return 'Printemps'
    elif m in [6, 7, 8]:
        return 'Été'
    else:
        return 'Automne'

df['Saison'] = month.map(get_saison)
print(f"✓ Saison créé")
for saison in ['Hiver', 'Printemps', 'Été', 'Automne']:
    count = (df['Saison'] == saison).sum()
    print(f"   - {saison} : {count} mesures")

# ============================================================================
# 3. LOGIQUE VACANCES (CYCLIQUE)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 3 : LOGIQUE VACANCES (CYCLIQUE - Valable pour toutes les années)")
print("=" * 100)

# Initialise à 'Etudes' par défaut
df['Type_Activite'] = 'Etudes'

# Extracte mois et jour
month = df.index.month
day = df.index.day

print("\n📆 Application des règles de vacances :")

# VACANCES D'HIVER (22 Décembre -> 4 Janvier)
hiver_mask = ((month == 12) & (day >= 22)) | ((month == 1) & (day <= 4))
df.loc[hiver_mask, 'Type_Activite'] = 'Vacances'
hiver_count = hiver_mask.sum()
print(f"✓ Vacances d'Hiver (22 Déc - 04 Jan) : {hiver_count} mesures")

# VACANCES DE PRINTEMPS (23 Mars -> 5 Avril)
printemps_mask = ((month == 3) & (day >= 23)) | ((month == 4) & (day <= 5))
df.loc[printemps_mask, 'Type_Activite'] = 'Vacances'
printemps_count = printemps_mask.sum()
print(f"✓ Vacances de Printemps (23 Mars - 05 Avr) : {printemps_count} mesures")

# VACANCES D'ÉTÉ (Juillet & Août)
ete_mask = (month == 7) | (month == 8)
df.loc[ete_mask, 'Type_Activite'] = 'Vacances'
ete_count = ete_mask.sum()
print(f"✓ Vacances d'Été (Juillet - Août) : {ete_count} mesures")

# Total
vacances_count = (df['Type_Activite'] == 'Vacances').sum()
etudes_count = (df['Type_Activite'] == 'Etudes').sum()
print(f"\n📊 Résumé des périodes :")
print(f"   - Période d'Études : {etudes_count} mesures ({100*etudes_count/len(df):.1f}%)")
print(f"   - Période de Vacances : {vacances_count} mesures ({100*vacances_count/len(df):.1f}%)")

# ============================================================================
# 4. CALCUL DES MOYENNES (AGRÉGATIONS)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 4 : CALCUL DES MOYENNES (AGRÉGATIONS)")
print("=" * 100)

# Moyenne par Type_Jour
print("\n📊 Moyennes par Type de Jour :")
moyennes_jour = df.groupby('Type_Jour')['Puissance'].agg(['mean', 'std', 'min', 'max'])
for jour_type in ['Semaine', 'Week-End']:
    if jour_type in moyennes_jour.index:
        mean_val = moyennes_jour.loc[jour_type, 'mean']
        std_val = moyennes_jour.loc[jour_type, 'std']
        print(f"   {jour_type:15} : {mean_val:.3f} ± {std_val:.3f} kW")

# Moyenne par Periode_Jour
print("\n📊 Moyennes par Période de la Journée :")
moyennes_periode = df.groupby('Periode_Jour')['Puissance'].agg(['mean', 'std', 'min', 'max'])
for periode in ['Jour', 'Nuit']:
    if periode in moyennes_periode.index:
        mean_val = moyennes_periode.loc[periode, 'mean']
        std_val = moyennes_periode.loc[periode, 'std']
        print(f"   {periode:15} : {mean_val:.3f} ± {std_val:.3f} kW")

# Moyenne par Type_Activite (CLEF!)
print("\n📊 Moyennes par Type d'Activité (COMPARAISON CLÉ) :")
moyennes_activite = df.groupby('Type_Activite')['Puissance'].agg(['mean', 'std', 'min', 'max', 'count'])
for activite in ['Etudes', 'Vacances']:
    if activite in moyennes_activite.index:
        mean_val = moyennes_activite.loc[activite, 'mean']
        std_val = moyennes_activite.loc[activite, 'std']
        count_val = moyennes_activite.loc[activite, 'count']
        print(f"   {activite:15} : {mean_val:.3f} ± {std_val:.3f} kW (n={int(count_val)})")

# Moyenne par Saison
print("\n📊 Moyennes par Saison :")
moyennes_saison = df.groupby('Saison')['Puissance'].agg(['mean', 'std', 'min', 'max'])
saisons_order = ['Hiver', 'Printemps', 'Été', 'Automne']
for saison in saisons_order:
    if saison in moyennes_saison.index:
        mean_val = moyennes_saison.loc[saison, 'mean']
        std_val = moyennes_saison.loc[saison, 'std']
        print(f"   {saison:15} : {mean_val:.3f} ± {std_val:.3f} kW")

# ============================================================================
# 5. CALCUL DES INDICATEURS CLÉ
# ============================================================================
print("\n" + "=" * 100)
print("RÉSULTATS COMPARATIFS")
print("=" * 100)

moy_etudes = moyennes_activite.loc['Etudes', 'mean']
moy_vacances = moyennes_activite.loc['Vacances', 'mean']
economie_pct = ((moy_etudes - moy_vacances) / moy_etudes) * 100

print(f"""
--- RÉSULTATS COMPARATIFS ---
Moyenne en période d'ÉTUDES : {moy_etudes:.3f} kW
Moyenne en période de VACANCES : {moy_vacances:.3f} kW
Différence absolue : {moy_etudes - moy_vacances:.3f} kW
Économie potentielle durant les vacances : {economie_pct:.1f} %
""")

# ============================================================================
# 6. VISUALISATION (DASHBOARD 2x2)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 6 : CRÉATION DE LA VISUALISATION (DASHBOARD 2x2)")
print("=" * 100)

print("\n📊 Création du dashboard 4 graphiques...")

# Prépare le style
sns.set_style("whitegrid")
plt.rcParams['figure.facecolor'] = 'white'

# Crée la figure avec 4 subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('PROFILS DE CONSOMMATION - ONDULEUR 2 (SALLE IT)', 
             fontsize=16, fontweight='bold', y=0.995)

# ========== HAUT-GAUCHE : Type de Jour ==========
ax = axes[0, 0]
data_jour = df.groupby('Type_Jour')['Puissance'].agg(['mean', 'std']).reset_index()
data_jour = data_jour.set_index('Type_Jour').reindex(['Semaine', 'Week-End'])
colors_jour = ['#3498db', '#e74c3c']
bars1 = ax.bar(data_jour.index, data_jour['mean'], yerr=data_jour['std'], 
               capsize=5, alpha=0.75, color=colors_jour, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Puissance Moyenne (kW)', fontweight='bold', fontsize=11)
ax.set_title('Consommation par Type de Jour', fontweight='bold', fontsize=12)
ax.set_ylim(0, df['Puissance'].max() * 1.15)
ax.grid(axis='y', alpha=0.3)

# Affiche les valeurs
for i, bar in enumerate(bars1):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f} kW',
            ha='center', va='bottom', fontweight='bold', fontsize=10)

# ========== HAUT-DROITE : Période de Jour ==========
ax = axes[0, 1]
data_periode = df.groupby('Periode_Jour')['Puissance'].agg(['mean', 'std']).reset_index()
data_periode = data_periode.set_index('Periode_Jour').reindex(['Jour', 'Nuit'])
colors_periode = ['#f39c12', '#2c3e50']
bars2 = ax.bar(data_periode.index, data_periode['mean'], yerr=data_periode['std'],
               capsize=5, alpha=0.75, color=colors_periode, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Puissance Moyenne (kW)', fontweight='bold', fontsize=11)
ax.set_title('Consommation par Période de la Journée', fontweight='bold', fontsize=12)
ax.set_ylim(0, df['Puissance'].max() * 1.15)
ax.grid(axis='y', alpha=0.3)

# Affiche les valeurs
for i, bar in enumerate(bars2):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f} kW',
            ha='center', va='bottom', fontweight='bold', fontsize=10)

# ========== BAS-GAUCHE : Type d'Activité (CLÉ!) ==========
ax = axes[1, 0]
data_activite = df.groupby('Type_Activite')['Puissance'].agg(['mean', 'std']).reset_index()
data_activite = data_activite.set_index('Type_Activite').reindex(['Etudes', 'Vacances'])
colors_activite = ['#27ae60', '#8e44ad']
bars3 = ax.bar(data_activite.index, data_activite['mean'], yerr=data_activite['std'],
               capsize=5, alpha=0.75, color=colors_activite, edgecolor='black', linewidth=2)
ax.set_ylabel('Puissance Moyenne (kW)', fontweight='bold', fontsize=11)
ax.set_title('COMPARAISON : Études vs Vacances (CLEF)', fontweight='bold', fontsize=12, color='darkred')
ax.set_ylim(0, df['Puissance'].max() * 1.15)
ax.grid(axis='y', alpha=0.3)

# Affiche les valeurs et l'économie
for i, bar in enumerate(bars3):
    height = bar.get_height()
    label = bar.get_x() + bar.get_width()/2.
    ax.text(label, height,
            f'{height:.2f} kW',
            ha='center', va='bottom', fontweight='bold', fontsize=11)

# Ajoute l'annotation d'économie
ax.text(0.5, 0.95, f'Économie : {economie_pct:.1f} %',
        transform=ax.transAxes, ha='center', va='top',
        fontsize=11, fontweight='bold', 
        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7, edgecolor='red', linewidth=2))

# ========== BAS-DROITE : Saison ==========
ax = axes[1, 1]
data_saison = df.groupby('Saison')['Puissance'].agg(['mean', 'std']).reset_index()
data_saison = data_saison.set_index('Saison').reindex(['Hiver', 'Printemps', 'Été', 'Automne'])
colors_saison = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
bars4 = ax.bar(data_saison.index, data_saison['mean'], yerr=data_saison['std'],
               capsize=5, alpha=0.75, color=colors_saison, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Puissance Moyenne (kW)', fontweight='bold', fontsize=11)
ax.set_title('Consommation par Saison', fontweight='bold', fontsize=12)
ax.set_ylim(0, df['Puissance'].max() * 1.15)
ax.grid(axis='y', alpha=0.3)
ax.tick_params(axis='x', rotation=45)

# Affiche les valeurs
for i, bar in enumerate(bars4):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f} kW',
            ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()

# Sauvegarde
graph_file = 'Profils_Consommation_Dashboard.png'
plt.savefig(graph_file, dpi=300, bbox_inches='tight')
print(f"✓ Dashboard sauvegardé : '{graph_file}'")

plt.show()

# ============================================================================
# 7. TABLEAU RÉCAPITULATIF
# ============================================================================
print("\n" + "=" * 100)
print("TABLEAU RÉCAPITULATIF - MOYENNES PAR CATÉGORIE")
print("=" * 100)

# Crée un DataFrame récapitulatif
summary_data = []

# Type de Jour
for jour_type in ['Semaine', 'Week-End']:
    mask = df['Type_Jour'] == jour_type
    mean_val = df[mask]['Puissance'].mean()
    std_val = df[mask]['Puissance'].std()
    summary_data.append({
        'Catégorie': 'Type de Jour',
        'Valeur': jour_type,
        'Moyenne (kW)': mean_val,
        'Écart-type (kW)': std_val,
        'Count': mask.sum()
    })

# Période de Jour
for periode in ['Jour', 'Nuit']:
    mask = df['Periode_Jour'] == periode
    mean_val = df[mask]['Puissance'].mean()
    std_val = df[mask]['Puissance'].std()
    summary_data.append({
        'Catégorie': 'Période',
        'Valeur': periode,
        'Moyenne (kW)': mean_val,
        'Écart-type (kW)': std_val,
        'Count': mask.sum()
    })

# Type d'Activité
for activite in ['Etudes', 'Vacances']:
    mask = df['Type_Activite'] == activite
    mean_val = df[mask]['Puissance'].mean()
    std_val = df[mask]['Puissance'].std()
    summary_data.append({
        'Catégorie': 'Activité',
        'Valeur': activite,
        'Moyenne (kW)': mean_val,
        'Écart-type (kW)': std_val,
        'Count': mask.sum()
    })

# Saison
for saison in ['Hiver', 'Printemps', 'Été', 'Automne']:
    mask = df['Saison'] == saison
    mean_val = df[mask]['Puissance'].mean()
    std_val = df[mask]['Puissance'].std()
    summary_data.append({
        'Catégorie': 'Saison',
        'Valeur': saison,
        'Moyenne (kW)': mean_val,
        'Écart-type (kW)': std_val,
        'Count': mask.sum()
    })

summary_df = pd.DataFrame(summary_data)

print("\n")
print(summary_df.to_string(index=False))

# Exporte en CSV
csv_file = 'Profils_Consommation_Synthese.csv'
summary_df.to_csv(csv_file, index=False, sep=';')
print(f"\n✓ Synthèse exportée : '{csv_file}'")

# ============================================================================
# CONCLUSION
# ============================================================================
print("\n" + "=" * 100)
print("✅ ANALYSE COMPLÈTE")
print("=" * 100)

print(f"""
Fichiers générés :
  • Dashboard graphique : {graph_file}
  • Synthèse CSV : {csv_file}

INSIGHTS CLÉ :
  ✓ Consommation en période d'études : {moy_etudes:.3f} kW
  ✓ Consommation en période de vacances : {moy_vacances:.3f} kW
  ✓ Réduction durant les vacances : {economie_pct:.1f} %
  ✓ Consommation Semaine vs Week-End : {moyennes_jour.loc['Semaine', 'mean']:.3f} vs {moyennes_jour.loc['Week-End', 'mean']:.3f} kW
  ✓ Consommation Jour vs Nuit : {moyennes_periode.loc['Jour', 'mean']:.3f} vs {moyennes_periode.loc['Nuit', 'mean']:.3f} kW

Période d'analyse : {df.index.min().date()} → {df.index.max().date()}
Nombre total de mesures : {len(df):,}
""")
print("=" * 100)
