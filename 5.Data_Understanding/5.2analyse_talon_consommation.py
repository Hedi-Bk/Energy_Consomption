"""
ANALYSE DU TALON DE CONSOMMATION (BASE LOAD) - ONDULEUR 2
Section 5.b : Consommation minimale de creux (Heures Creuses)

Objectif : Déterminer le "Talon de Consommation" de la Salle IT
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

print("=" * 90)
print("ANALYSE DU TALON DE CONSOMMATION (BASE LOAD) - ONDULEUR 2 (SALLE IT)")
print("=" * 90)

# ============================================================================
# 1. PRÉPARATION : CHARGEMENT ET NETTOYAGE DES DONNÉES
# ============================================================================
print("\n" + "=" * 90)
print("ÉTAPE 1 : PRÉPARATION - CHARGEMENT ET NETTOYAGE DES DONNÉES")
print("=" * 90)

# Charge le fichier CSV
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
    # Gère les heures 24:00:00
    date_time_str = df['Date'].astype(str) + ' ' + df['Time'].astype(str)
    date_time_str = date_time_str.str.replace(' 24:', ' 00:')
    df['Datetime'] = pd.to_datetime(date_time_str, format='%d-%m-%Y %H:%M:%S', errors='coerce')
    
    # Ajuste les heures 24:00:00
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
lignes_avant_dedupliquage = len(df)
df = df[~df.index.duplicated(keep='first')]
lignes_apres_dedupliquage = len(df)
doublons_supprimes = lignes_avant_dedupliquage - lignes_apres_dedupliquage
print(f"\n🔄 Suppression des doublons : {doublons_supprimes} doublons supprimés")
print(f"   Lignes avant : {lignes_avant_dedupliquage}, après : {lignes_apres_dedupliquage}")

# Sélectionne la colonne Puissance de l'Onduleur 2
print("\n🔌 Extraction de la colonne 'Puissance' (kW sys [AVG] Onduleur 2)...")
onduleur2_col = 'ONDULEUR_2_(TGBT_DXX) kW sys (kW) [AVG] '
try:
    df_onduleur2 = df[[onduleur2_col]].copy()
    df_onduleur2.rename(columns={onduleur2_col: 'Puissance'}, inplace=True)
    
    # Conversion numérique (remplace virgules par points)
    df_onduleur2['Puissance'] = df_onduleur2['Puissance'].astype(str).str.replace(',', '.')
    df_onduleur2['Puissance'] = pd.to_numeric(df_onduleur2['Puissance'], errors='coerce')
    
    print(f"✓ Colonne extraite : {len(df_onduleur2)} lignes")
    print(f"   - Min initial : {df_onduleur2['Puissance'].min():.2f} kW")
    print(f"   - Max : {df_onduleur2['Puissance'].max():.2f} kW")
    print(f"   - Moyenne : {df_onduleur2['Puissance'].mean():.2f} kW")
    print(f"   - Valeurs NaN : {df_onduleur2['Puissance'].isna().sum()}")
except Exception as e:
    print(f"✗ Erreur : {e}")
    exit(1)

# FILTRE IMPORTANT : Exclut les valeurs ≤ 0.1 (pannes de capteur)
print("\n⚠️  FILTRE CRITIQUES : Suppression des valeurs ≤ 0.1 kW")
print("   Raison : Une valeur de 0 indique une panne de capteur, pas la consommation réelle")

# Comptage avant filtrage
valeurs_zero = (df_onduleur2['Puissance'] <= 0.1).sum()
valeurs_valides_avant = len(df_onduleur2)

# Filtrage
df_onduleur2_filtered = df_onduleur2[df_onduleur2['Puissance'] > 0.1].copy()

# Comptage après filtrage
valeurs_valides_apres = len(df_onduleur2_filtered)
valeurs_eliminees = valeurs_valides_avant - valeurs_valides_apres

print(f"\n   📊 Statistiques du filtrage :")
print(f"      • Valeurs initiales : {valeurs_valides_avant}")
print(f"      • Valeurs ≤ 0.1 kW détectées : {valeurs_zero}")
print(f"      • Valeurs éliminées : {valeurs_eliminees}")
print(f"      • Valeurs conservées : {valeurs_valides_apres}")
print(f"      • Pourcentage conservé : {(valeurs_valides_apres/valeurs_valides_avant)*100:.2f}%")

# Utilise le DataFrame filtré pour l'analyse
df_onduleur2 = df_onduleur2_filtered

# ============================================================================
# 2. ANALYSE DU MINIMUM ABSOLU
# ============================================================================
print("\n" + "=" * 90)
print("ÉTAPE 2 : ANALYSE DU MINIMUM ABSOLU")
print("=" * 90)

min_power = df_onduleur2['Puissance'].min()
min_index = df_onduleur2['Puissance'].idxmin()
min_date = min_index.strftime('%Y-%m-%d')
min_time = min_index.strftime('%H:%M:%S')

print(f"\n🔻 Valeur Minimale Absolue Enregistrée :")
print(f"   • Puissance : {min_power:.3f} kW")
print(f"   • Date : {min_date}")
print(f"   • Heure : {min_time}")
print(f"   • DateTime complet : {min_index}")

# ============================================================================
# 3. ANALYSE DU PROFIL "CREUX" (HEURES CREUSES)
# ============================================================================
print("\n" + "=" * 90)
print("ÉTAPE 3 : ANALYSE DU PROFIL DE CREUX (HEURES CREUSES)")
print("=" * 90)

# Calcule la consommation moyenne par heure de la journée
print("\n📈 Calcul du profil moyen journalier par heure...")
hourly_profile = df_onduleur2.groupby(df_onduleur2.index.hour)['Puissance'].mean()

print(f"✓ Profil calculé pour les {len(hourly_profile)} heures de la journée")

# Affiche le profil horaire
print("\n   Profil Moyen Journalier (kW par heure) :")
print("   " + "-" * 60)
for hour in range(24):
    if hour in hourly_profile.index:
        power = hourly_profile[hour]
        bar = "█" * int(power / 0.2)
        print(f"   {hour:02d}h : {power:6.2f} kW {bar}")
    else:
        print(f"   {hour:02d}h : Pas de données")

# Identifie l'heure du creux type (consommation moyenne la plus basse)
creux_hour = hourly_profile.idxmin()
creux_power = hourly_profile.min()

print(f"\n🌙 Heure Typique du Creux (Consommation Moyenne Minimum) :")
print(f"   • Heure : {creux_hour}h (ou {creux_hour:02d}:00)")
print(f"   • Puissance Moyenne : {creux_power:.3f} kW")

# ============================================================================
# 4. ANALYSE DE LA NUIT (00h00 - 06h00) - BASE LOAD ESTIMÉE
# ============================================================================
print("\n" + "=" * 90)
print("ÉTAPE 4 : CONSOMMATION DE NUIT (00h00 - 06h00) - BASE LOAD ESTIMÉE")
print("=" * 90)

# Filtre les heures de nuit
nuit_mask = df_onduleur2.index.hour.isin(range(0, 7))
df_nuit = df_onduleur2[nuit_mask]

nuit_moyenne = df_nuit['Puissance'].mean()
nuit_min = df_nuit['Puissance'].min()
nuit_max = df_nuit['Puissance'].max()
nuit_std = df_nuit['Puissance'].std()
nuit_count = len(df_nuit)

print(f"\n📊 Statistiques de la Consommation Nocturne (00h00 - 06h00) :")
print(f"   • Moyenne : {nuit_moyenne:.3f} kW")
print(f"   • Minimum : {nuit_min:.3f} kW")
print(f"   • Maximum : {nuit_max:.3f} kW")
print(f"   • Écart-type : {nuit_std:.3f} kW")
print(f"   • Nombre de points : {nuit_count}")

# ============================================================================
# 5. RAPPORT FINAL
# ============================================================================
print("\n" + "=" * 90)
print("RAPPORT FINAL : TALON DE CONSOMMATION (BASE LOAD)")
print("=" * 90)

rapport = f"""
╔════════════════════════════════════════════════════════════════════════════╗
║                   TALON DE CONSOMMATION - ONDULEUR 2                       ║
║                         (Salle IT - Data Room)                             ║
╚════════════════════════════════════════════════════════════════════════════╝

📍 VALEUR MINIMALE ABSOLUE ENREGISTRÉE :
   └─ {min_power:.3f} kW
   └─ Date & Heure : {min_date} à {min_time}

⏰ HEURE TYPIQUE DU CREUX (Consommation Moyenne Minimum) :
   └─ {creux_hour}h (ou {creux_hour:02d}:00)
   └─ Puissance Moyenne : {creux_power:.3f} kW

🌙 CONSOMMATION MOYENNE DE NUIT (BASE LOAD ESTIMÉE) :
   └─ {nuit_moyenne:.3f} kW (période 00h00 - 06h00)
   └─ Plage : {nuit_min:.3f} - {nuit_max:.3f} kW
   └─ Écart-type : {nuit_std:.3f} kW

📊 DONNÉES FILTRÉES :
   └─ Valeurs ≤ 0.1 kW éliminées : {valeurs_eliminees}
   └─ Données valides conservées : {valeurs_valides_apres} ({(valeurs_valides_apres/valeurs_valides_avant)*100:.1f}%)
   └─ Période d'analyse : {df_onduleur2.index.min().date()} → {df_onduleur2.index.max().date()}

╔════════════════════════════════════════════════════════════════════════════╗
║  INTERPRÉTATION : Le talon de consommation minimum est estimé à            ║
║  {nuit_moyenne:.3f} kW, correspondant aux équipements critiques qui restent  ║
║  actifs 24h/24 dans la Salle IT (serveurs, climatisation minimale, etc.).  ║
╚════════════════════════════════════════════════════════════════════════════╝
"""

print(rapport)

# ============================================================================
# 6. VISUALISATION : PROFIL MOYEN JOURNALIER
# ============================================================================
print("\n" + "=" * 90)
print("ÉTAPE 6 : CRÉATION DE LA VISUALISATION GRAPHIQUE")
print("=" * 90)

print("\n📊 Création du graphique : 'Profil Moyen Journalier'...")

# Prépare les données pour le graphique
heures = np.arange(0, 24)
puissances = []

for hour in heures:
    if hour in hourly_profile.index:
        puissances.append(hourly_profile[hour])
    else:
        puissances.append(np.nan)

puissances = np.array(puissances)

# Crée la figure
fig, ax = plt.subplots(figsize=(14, 7))

# Plot du profil moyen
ax.plot(heures, puissances, 'b-o', linewidth=2.5, markersize=6, label='Profil Moyen Journalier')

# Ligne horizontale pour le minimum absolu
ax.axhline(y=min_power, color='red', linestyle='--', linewidth=2, 
           label=f'Minimum Absolu : {min_power:.3f} kW')

# Ligne horizontale pour le base load (moyenne nuit)
ax.axhline(y=nuit_moyenne, color='orange', linestyle='-.', linewidth=2,
           label=f'Base Load (Nuit) : {nuit_moyenne:.3f} kW')

# Ombre pour les heures de nuit
ax.axvspan(0, 6, alpha=0.15, color='blue', label='Heures de Nuit (00h-06h)')

# Formatage
ax.set_xlabel('Heure de la Journée', fontsize=12, fontweight='bold')
ax.set_ylabel('Puissance Moyenne (kW)', fontsize=12, fontweight='bold')
ax.set_title('Analyse du Talon de Consommation (Onduleur 2 - Salle IT)', 
             fontsize=14, fontweight='bold', pad=20)

ax.set_xticks(heures)
ax.set_xticklabels([f'{h:02d}h' for h in heures])
ax.grid(True, alpha=0.3, linestyle=':', linewidth=0.8)
ax.legend(loc='upper right', fontsize=10, framealpha=0.95)

# Annotations
ax.annotate(f'Creux: {creux_power:.3f} kW\nà {creux_hour}h',
            xy=(creux_hour, creux_power),
            xytext=(creux_hour + 2, creux_power + 0.5),
            arrowprops=dict(arrowstyle='->', color='darkblue', lw=1.5),
            fontsize=10,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))

plt.tight_layout()

# Sauvegarde
graph_file = 'Analyse_Talon_Consommation.png'
plt.savefig(graph_file, dpi=300, bbox_inches='tight')
print(f"✓ Graphique sauvegardé : '{graph_file}'")

# Affichage
plt.show()

# ============================================================================
# CONCLUSION
# ============================================================================
print("\n" + "=" * 90)
print("✅ ANALYSE COMPLÈTE")
print("=" * 90)
print(f"""
Fichiers générés :
  • Graphique : {graph_file}
  • Rapport : Affiché ci-dessus

Prochaines étapes :
  • Utiliser le Base Load ({nuit_moyenne:.3f} kW) pour les calculs de dimensionnement
  • Analyser les pics de consommation et les variations horaires
  • Planifier les actions d'optimisation énergétique
""")
print("=" * 90)
