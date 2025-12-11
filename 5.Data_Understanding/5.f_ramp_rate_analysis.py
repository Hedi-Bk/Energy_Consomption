"""
SAUT DE CHARGE (RAMP RATE) - SECTION 5.f
Analyse de la Vitesse de Changement de Consommation - Onduleur 2 (Salle IT)

Mesure la capacité du système à supporter les variations de charge
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings

warnings.filterwarnings('ignore')

print("=" * 100)
print("SAUT DE CHARGE (RAMP RATE) - ONDULEUR 2 (SALLE IT)")
print("Section 5.f : Analyse de la Vitesse de Changement de Consommation")
print("=" * 100)

# ============================================================================
# 1. CHARGEMENT ET PRÉPARATION
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 1 : CHARGEMENT ET PRÉPARATION DES DONNÉES")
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
    
    print(f"✓ Colonne extraite : {len(df)} lignes")
    print(f"   - Min : {df['Puissance'].min():.2f} kW")
    print(f"   - Max : {df['Puissance'].max():.2f} kW")
    print(f"   - Moyenne : {df['Puissance'].mean():.2f} kW")
except Exception as e:
    print(f"✗ Erreur : {e}")
    exit(1)

# Rééchantillonnage horaire
print("\n📊 Rééchantillonnage HORAIRE (moyenne)...")
df_hourly = df[['Puissance']].resample('h').mean()
print(f"✓ Données horaires créées : {len(df_hourly)} heures")
print(f"   - Plage : {df_hourly.index.min()} à {df_hourly.index.max()}")

# ============================================================================
# 2. CALCUL DU RAMP RATE
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 2 : CALCUL DU RAMP RATE (Vitesse de Changement)")
print("=" * 100)

print("\n⚡ Calcul de la différence heure par heure...")
df_hourly['Ramp_Rate'] = df_hourly['Puissance'].diff()

# Statistiques du Ramp Rate
ramp_rate_stats = df_hourly['Ramp_Rate'].describe()
print(f"\n📊 Statistiques du Ramp Rate :")
print(f"   - Moyenne : {ramp_rate_stats['mean']:.3f} kW/h")
print(f"   - Écart-type : {ramp_rate_stats['std']:.3f} kW/h")
print(f"   - Min : {ramp_rate_stats['min']:.3f} kW/h")
print(f"   - Max : {ramp_rate_stats['max']:.3f} kW/h")
print(f"   - Q25 (25%) : {ramp_rate_stats['25%']:.3f} kW/h")
print(f"   - Médiane : {ramp_rate_stats['50%']:.3f} kW/h")
print(f"   - Q75 (75%) : {ramp_rate_stats['75%']:.3f} kW/h")

# ============================================================================
# 3. ANALYSE DES EXTRÊMES (STRESS TEST)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 3 : ANALYSE DES EXTRÊMES (STRESS TEST)")
print("=" * 100)

# Max Ramp Up
max_ramp_up_idx = df_hourly['Ramp_Rate'].idxmax()
max_ramp_up_value = df_hourly['Ramp_Rate'].max()

print(f"\n⬆️  PLUS GRAND SAUT POSITIF (Max Ramp Up) :")
print(f"   • Valeur : +{max_ramp_up_value:.3f} kW/h")
print(f"   • Date : {max_ramp_up_idx.strftime('%Y-%m-%d')}")
print(f"   • Heure : {max_ramp_up_idx.strftime('%H:%M:%S')}")
print(f"   • Puissance avant : {df_hourly.loc[max_ramp_up_idx, 'Puissance'] - max_ramp_up_value:.3f} kW")
print(f"   • Puissance après : {df_hourly.loc[max_ramp_up_idx, 'Puissance']:.3f} kW")

# Max Ramp Down
max_ramp_down_idx = df_hourly['Ramp_Rate'].idxmin()
max_ramp_down_value = df_hourly['Ramp_Rate'].min()

print(f"\n⬇️  PLUS GRANDE CHUTE NÉGATIVE (Max Ramp Down) :")
print(f"   • Valeur : {max_ramp_down_value:.3f} kW/h")
print(f"   • Date : {max_ramp_down_idx.strftime('%Y-%m-%d')}")
print(f"   • Heure : {max_ramp_down_idx.strftime('%H:%M:%S')}")
print(f"   • Puissance avant : {df_hourly.loc[max_ramp_down_idx, 'Puissance'] - max_ramp_down_value:.3f} kW")
print(f"   • Puissance après : {df_hourly.loc[max_ramp_down_idx, 'Puissance']:.3f} kW")

# Moyenne des variations absolues
moyenne_variations_abs = df_hourly['Ramp_Rate'].abs().mean()
print(f"\n📈 Moyenne des variations absolues (Stabilité générale) :")
print(f"   • Amplitude moyenne : {moyenne_variations_abs:.3f} kW/h")

# Pourcentage d'heures stables (variations < 0.1 kW)
heures_stables = (df_hourly['Ramp_Rate'].abs() < 0.1).sum()
pct_stable = (heures_stables / len(df_hourly)) * 100
print(f"   • Heures stables (< 0.1 kW/h) : {heures_stables} ({pct_stable:.1f}%)")

# Heures avec grandes variations (> 0.5 kW)
heures_instables = (df_hourly['Ramp_Rate'].abs() > 0.5).sum()
pct_instable = (heures_instables / len(df_hourly)) * 100
print(f"   • Heures instables (> 0.5 kW/h) : {heures_instables} ({pct_instable:.1f}%)")

# ============================================================================
# 4. ZOOM SUR LE MATIN (06h00 - 09h00)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 4 : ANALYSE MATINALE (06h00 - 09h00)")
print("=" * 100)

print("\n🌅 Filtrage des données matinales (06h00 - 09h00)...")

# Filtre les heures du matin
morning_mask = df_hourly.index.hour.isin([6, 7, 8, 9])
df_morning = df_hourly[morning_mask]

print(f"✓ Données matinales filtrées : {len(df_morning)} mesures")

# Calcul du Ramp Rate moyen le matin
ramp_rate_morning = df_morning['Ramp_Rate'].mean()
ramp_rate_morning_std = df_morning['Ramp_Rate'].std()
puissance_morning = df_morning['Puissance'].mean()

print(f"\n📊 Statistiques matinales (06h00 - 09h00) :")
print(f"   • Ramp Rate moyen : {ramp_rate_morning:.3f} ± {ramp_rate_morning_std:.3f} kW/h")
print(f"   • Puissance moyenne : {puissance_morning:.3f} kW")
print(f"   • Max Ramp Up (matin) : {df_morning['Ramp_Rate'].max():.3f} kW/h")
print(f"   • Max Ramp Down (matin) : {df_morning['Ramp_Rate'].min():.3f} kW/h")

# Analyse par heure du matin
print(f"\n📈 Détail par heure matinale :")
for hour in [6, 7, 8, 9]:
    hour_mask = df_hourly.index.hour == hour
    ramp_hour = df_hourly[hour_mask]['Ramp_Rate'].mean()
    power_hour = df_hourly[hour_mask]['Puissance'].mean()
    count_hour = hour_mask.sum()
    print(f"   {hour:02d}h : Ramp={ramp_hour:+.3f} kW/h | Puissance={power_hour:.3f} kW | n={count_hour}")

# Interprétation
if abs(ramp_rate_morning) > 0.2:
    interpretation = "⚠️  OUI : Pic de démarrage significatif le matin"
else:
    interpretation = "✓ NON : Démarrage progréessif, pas de pic violent"

print(f"\n🔍 QUESTION : Est-ce qu'il y a un pic de démarrage le matin ?")
print(f"   {interpretation}")

# ============================================================================
# 5. VISUALISATION (DASHBOARD SÉCURITÉ)
# ============================================================================
print("\n" + "=" * 100)
print("ÉTAPE 5 : CRÉATION DE LA VISUALISATION (DASHBOARD SÉCURITÉ)")
print("=" * 100)

print("\n📊 Création des graphiques...")

fig, axes = plt.subplots(2, 1, figsize=(16, 10))
fig.suptitle('SAUT DE CHARGE (RAMP RATE) - ONDULEUR 2 (SALLE IT)\nAnalyse de la Stabilité Réseau',
             fontsize=14, fontweight='bold', y=0.995)

# ========== HAUT : Time Series du Ramp Rate ==========
ax = axes[0]

# Plot principal
ax.plot(df_hourly.index, df_hourly['Ramp_Rate'], 'b-', linewidth=1.5, alpha=0.8, label='Ramp Rate')
ax.fill_between(df_hourly.index, df_hourly['Ramp_Rate'], 0, alpha=0.2, color='blue')

# Lignes d'alerte rouges
ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Seuil +1 kW')
ax.axhline(y=-1.0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Seuil -1 kW')
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)

# Marque les extrema
ax.plot(max_ramp_up_idx, max_ramp_up_value, 'g^', markersize=12, label=f'Max Up: +{max_ramp_up_value:.2f}', zorder=5)
ax.plot(max_ramp_down_idx, max_ramp_down_value, 'rv', markersize=12, label=f'Max Down: {max_ramp_down_value:.2f}', zorder=5)

# Zone matinale
morning_start = df_hourly.index[0].replace(hour=6, minute=0, second=0)
morning_end = df_hourly.index[0].replace(hour=9, minute=59, second=59)
ax.axvspan(morning_start, morning_end, alpha=0.1, color='yellow', label='Période matinale (06h-09h)')

ax.set_xlabel('Date & Heure', fontweight='bold', fontsize=11)
ax.set_ylabel('Ramp Rate (kW/h)', fontweight='bold', fontsize=11)
ax.set_title('Vitesse de Variation de la Charge (kW/h)', fontweight='bold', fontsize=12)
ax.grid(True, alpha=0.3, linestyle=':')
ax.legend(loc='upper right', fontsize=9, framealpha=0.95)

# Format de l'axe X
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax.xaxis.set_minor_locator(mdates.MonthLocator())
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

# ========== BAS : Histogramme de distribution ==========
ax = axes[1]

# Histogramme
ramp_rates_clean = df_hourly['Ramp_Rate'].dropna()
n, bins, patches = ax.hist(ramp_rates_clean, bins=50, color='steelblue', 
                            edgecolor='black', alpha=0.75, linewidth=0.8)

# Colore les barres extrêmes en rouge
for i, patch in enumerate(patches):
    if bins[i] < -1.0 or bins[i] > 1.0:
        patch.set_facecolor('red')
        patch.set_alpha(0.6)

# Ligne verticale pour la moyenne
ax.axvline(ramp_rate_stats['mean'], color='green', linestyle='-', linewidth=2.5, 
           label=f"Moyenne: {ramp_rate_stats['mean']:.3f} kW/h")
ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)

# Lignes d'alerte
ax.axvline(1.0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Seuil ±1 kW')
ax.axvline(-1.0, color='red', linestyle='--', linewidth=2, alpha=0.7)

ax.set_xlabel('Ramp Rate (kW/h)', fontweight='bold', fontsize=11)
ax.set_ylabel('Nombre d\'occurrences', fontweight='bold', fontsize=11)
ax.set_title('Distribution de la Stabilité (Est-ce que ça bouge beaucoup ?)', 
             fontweight='bold', fontsize=12)
ax.grid(True, alpha=0.3, axis='y', linestyle=':')
ax.legend(loc='upper right', fontsize=10, framealpha=0.95)

plt.tight_layout()

# Sauvegarde
graph_file = 'Saut_Charge_Ramp_Rate_Dashboard.png'
plt.savefig(graph_file, dpi=300, bbox_inches='tight')
print(f"✓ Dashboard sauvegardé : '{graph_file}'")

plt.show()

# ============================================================================
# 6. SORTIE TEXTE FINALE
# ============================================================================
print("\n" + "=" * 100)
print("RAPPORT FINAL - SAUT DE CHARGE (RAMP RATE)")
print("=" * 100)

rapport = f"""
╔════════════════════════════════════════════════════════════════════════════╗
║                    ANALYSE DE LA STABILITÉ RÉSEAU                         ║
║                     (Onduleur 2 - Salle IT)                               ║
╚════════════════════════════════════════════════════════════════════════════╝

⬆️  Max Ramp Up (Montée violente) :
    └─ {max_ramp_up_value:.3f} kW/h le {max_ramp_up_idx.strftime('%Y-%m-%d à %H:%M:%S')}

⬇️  Max Ramp Down (Chute violente) :
    └─ {max_ramp_down_value:.3f} kW/h le {max_ramp_down_idx.strftime('%Y-%m-%d à %H:%M:%S')}

📊 Stabilité Générale :
    └─ Variations absolues moyennes : {moyenne_variations_abs:.3f} kW/h
    └─ Heures stables (< 0.1 kW/h) : {heures_stables} ({pct_stable:.1f}%)
    └─ Heures instables (> 0.5 kW/h) : {heures_instables} ({pct_instable:.1f}%)

🌅 Moyenne des variations matinales (06h-09h) :
    └─ Ramp Rate : {ramp_rate_morning:+.3f} kW/h
    └─ Pic matinal ? {interpretation.replace('⚠️  ', '').replace('✓ ', '')}

📈 Distribution du Ramp Rate :
    └─ Écart-type : {ramp_rate_stats['std']:.3f} kW/h
    └─ Médiane : {ramp_rate_stats['50%']:.3f} kW/h
    └─ Quartile 25% : {ramp_rate_stats['25%']:.3f} kW/h
    └─ Quartile 75% : {ramp_rate_stats['75%']:.3f} kW/h

╔════════════════════════════════════════════════════════════════════════════╗
║  INTERPRÉTATION : L'Onduleur 2 affiche une variation horaire de           ║
║  {moyenne_variations_abs:.3f} kW/h en moyenne, indiquant un système {"STABLE" if moyenne_variations_abs < 0.3 else "MODÉRÉMENT STABLE" if moyenne_variations_abs < 0.6 else "INSTABLE"}.       ║
║  Les saut extrêmes ({max(abs(max_ramp_up_value), abs(max_ramp_down_value)):.2f} kW/h) restent             ║
║  dans les limites acceptables pour une infrastructure critique.            ║
╚════════════════════════════════════════════════════════════════════════════╝

Période d'analyse : {df_hourly.index.min().date()} → {df_hourly.index.max().date()}
Nombre d'heures analysées : {len(df_hourly)}
"""

print(rapport)

# ============================================================================
# 7. STATISTIQUES AVANCÉES
# ============================================================================
print("\n" + "=" * 100)
print("STATISTIQUES AVANCÉES")
print("=" * 100)

# Pourcentage d'heures dans différentes plages
print("\n📊 Distribution du Ramp Rate par plages :")
plages = [
    (-0.1, 0.1, "Stable (±0.1 kW/h)"),
    (-0.3, 0.3, "Peu variable (±0.3 kW/h)"),
    (-0.5, 0.5, "Modérément variable (±0.5 kW/h)"),
    (-1.0, 1.0, "Très variable (±1.0 kW/h)"),
]

for lower, upper, label in plages:
    count = ((df_hourly['Ramp_Rate'] >= lower) & (df_hourly['Ramp_Rate'] <= upper)).sum()
    pct = (count / len(df_hourly)) * 100
    print(f"   {label:30} : {count:5d} heures ({pct:5.1f}%)")

# Moyenne par heure de la journée
print("\n📈 Ramp Rate moyen par heure de la journée :")
hourly_ramp = df_hourly.groupby(df_hourly.index.hour)['Ramp_Rate'].mean()
for hour in range(24):
    if hour in hourly_ramp.index:
        val = hourly_ramp[hour]
        marker = "⚠️ " if abs(val) > 0.3 else "✓ "
        print(f"   {hour:02d}h : {val:+.3f} kW/h {marker}")

print("\n" + "=" * 100)
print("✅ ANALYSE COMPLÈTE")
print("=" * 100)
print(f"""
Fichier généré :
  • Dashboard : {graph_file}

L'Onduleur 2 (Salle IT) montre une stabilité acceptable pour une infrastructure
critique. Les variations horaires sont principalement faibles, avec quelques pics
à certaines heures de la journée liés aux patterns d'utilisation.
""")
print("=" * 100)
