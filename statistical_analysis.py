import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf

# 1. CONFIGURATION
sns.set(style="whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

def load_and_clean_data(filepath):
    print(f"Chargement des données depuis {filepath}...")
    try:
        df = pd.read_csv(filepath, sep=';', parse_dates={'Datetime': ['Date', 'Time']}, dayfirst=True, index_col='Datetime')
        df.columns = df.columns.str.strip()
        print("Chargement réussi.")
        return df
    except Exception as e:
        print(f"Erreur de chargement: {e}")
        raise

def find_column(df, keywords):
    for col in df.columns:
        if all(k in col for k in keywords):
            return col
    raise ValueError(f"Colonne non trouvée pour les mots-clés: {keywords}")

def main():
    # 1. CHARGEMENT
    df = load_and_clean_data('onduleur1_2.csv')
    
    # Identification des colonnes cibles
    col_ond1 = find_column(df, ["ONDULEUR_1", "kW sys", "AVG"])
    col_ond2 = find_column(df, ["ONDULEUR_2", "kW sys", "AVG"])
    
    print(f"Colonne Onduleur 1: {col_ond1}")
    print(f"Colonne Onduleur 2: {col_ond2}")
    
    # Préparation du DataFrame pour l'analyse
    # On se concentre sur l'Onduleur 2 comme demandé
    analysis_df = pd.DataFrame()
    analysis_df['Target'] = pd.to_numeric(df[col_ond2], errors='coerce')
    analysis_df['Target_Ond1'] = pd.to_numeric(df[col_ond1], errors='coerce')
    
    # Nettoyage des NaN éventuels
    analysis_df.dropna(inplace=True)
    
    # Ajout des features temporelles
    analysis_df['Heure'] = analysis_df.index.hour
    analysis_df['JourSemaine'] = analysis_df.index.dayofweek # 0=Lundi, 6=Dimanche
    
    # --- ANALYSE 1 : MATRICE DE CORRÉLATION ---
    print("\n--- Analyse 1 : Matrice de Corrélation ---")
    plt.figure(figsize=(10, 8))
    corr_matrix = analysis_df[['Target', 'Heure', 'JourSemaine', 'Target_Ond1']].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f")
    plt.title("Matrice de Corrélation : Onduleur 2 vs Facteurs")
    plt.show()
    
    # --- ANALYSE 2 : AUTOCORRÉLATION (ACF) ---
    print("\n--- Analyse 2 : Autocorrélation (ACF) ---")
    plt.figure(figsize=(12, 6))
    # On utilise la méthode plot_acf de statsmodels
    # lags=48 pour voir 48 heures (si données horaires) ou 48 points.
    # Les données sont probablement au quart d'heure. 48h = 48 * 4 = 192 points.
    # L'utilisateur a demandé "lags=48" explicitement.
    plot_acf(analysis_df['Target'], lags=48, title="Autocorrélation de la Puissance (Onduleur 2) - 48 Lags")
    plt.xlabel("Lag")
    plt.ylabel("Autocorrelation")
    plt.show()
    
    # --- ANALYSE 3 : DÉCOMPOSITION SAISONNIÈRE ---
    print("\n--- Analyse 3 : Décomposition Saisonnière ---")
    # Rééchantillonnage horaire pour simplifier et réduire le bruit
    df_resampled = analysis_df[['Target']].resample('1h').mean().dropna()
    
    # Décomposition (Période = 24 heures)
    decomposition = seasonal_decompose(df_resampled['Target'], model='additive', period=24)
    
    fig = decomposition.plot()
    fig.set_size_inches(15, 12)
    fig.suptitle("Décomposition Saisonnière (Resample 1H, Période 24H)", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Ajustement pour le titre global
    plt.show()

if __name__ == "__main__":
    main()
