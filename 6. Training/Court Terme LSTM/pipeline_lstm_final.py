"""
PIPELINE FINAL - LSTM POUR ONDULEUR 2 (PyTorch - V3 FINALE)
Sélection de Features + LSTM avec meilleur tuning
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings

warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 130)
print(" " * 35 + "PIPELINE FINAL - LSTM POUR ONDULEUR 2 (V3)")
print(" " * 45 + "PyTorch - Version Production")
print("=" * 130)

# =============================================================================
# 1. CHARGEMENT & PRÉPARATION
# =============================================================================
print("\n[1/6] CHARGEMENT ET PRÉPARATION DES DONNÉES")
print("-" * 130)

df = pd.read_csv('onduleur1_2.csv', sep=';', encoding='utf-8', low_memory=False)

date_time_str = df['Date'].astype(str) + ' ' + df['Time'].astype(str)
date_time_str = date_time_str.str.replace(' 24:', ' 00:')
df['Datetime'] = pd.to_datetime(date_time_str, format='%d-%m-%Y %H:%M:%S', errors='coerce')

for i, time_str in enumerate(df['Time'].astype(str)):
    if time_str.startswith('24:'):
        df.iloc[i, df.columns.get_loc('Datetime')] = df.iloc[i, df.columns.get_loc('Datetime')] + pd.Timedelta(days=1)

df.set_index('Datetime', inplace=True)
df.sort_index(inplace=True)
df = df[~df.index.duplicated(keep='first')]

onduleur2_col = [col for col in df.columns if 'ONDULEUR_2_(TGBT_DXX) kW sys (kW) [AVG]' in col][0]
onduleur1_col = [col for col in df.columns if 'ONDULEUR_1_(TGBT_DXX) kW sys (kW) [AVG]' in col][0]

target = df[[onduleur2_col]].copy()
onduleur1 = df[[onduleur1_col]].copy()

target.columns = ['Target']
onduleur1.columns = ['Onduleur_1']
target['Target'] = pd.to_numeric(target['Target'], errors='coerce')
onduleur1['Onduleur_1'] = pd.to_numeric(onduleur1['Onduleur_1'], errors='coerce')

target_hourly = target.resample('1H').mean()
onduleur1_hourly = onduleur1.resample('1H').mean()
data = pd.concat([target_hourly, onduleur1_hourly], axis=1)

print(f"✓ Données chargées : {len(data):,} points horaires")
print(f"  Plage : {data.index.min()} à {data.index.max()}")

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================
print("\n[2/6] FEATURE ENGINEERING")
print("-" * 130)

data['Lag_1h'] = data['Target'].shift(1)
data['Lag_2h'] = data['Target'].shift(2)
data['Lag_24h'] = data['Target'].shift(24)
data['Lag_96h'] = data['Target'].shift(96)
data['Hour'] = data.index.hour
data['DayOfWeek'] = data.index.dayofweek
data['Is_Weekend'] = (data['DayOfWeek'] >= 5).astype(int)

# Moyenne mobile
data['MA_24h'] = data['Target'].rolling(window=24).mean()
data['Std_24h'] = data['Target'].rolling(window=24).std()

data = data.dropna()
print(f"✓ {8} features créées + target")
print(f"✓ Données nettoyées : {len(data):,} points")

# =============================================================================
# 3. SÉLECTION FEATURES
# =============================================================================
print("\n[3/6] SÉLECTION AUTOMATIQUE DES FEATURES (Random Forest)")
print("-" * 130)

feature_cols = ['Lag_1h', 'Lag_2h', 'Lag_24h', 'Lag_96h', 'Hour', 'DayOfWeek', 'Is_Weekend', 'Onduleur_1', 'MA_24h', 'Std_24h']
X = data[feature_cols].copy()
y = data['Target'].copy()

rf = RandomForestRegressor(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
rf.fit(X, y)

importances = pd.DataFrame({
    'Feature': feature_cols,
    'Importance_%': rf.feature_importances_ * 100
}).sort_values('Importance_%', ascending=False)

print("\n📊 Importance des Features :")
print("=" * 50)
for idx, row in importances.iterrows():
    bar = "█" * int(row['Importance_%'] / 3)
    print(f"  {row['Feature']:15s}: {row['Importance_%']:5.1f}% {bar}")
print("=" * 50)

# Garder features > 0.5%
selected_features = importances[importances['Importance_%'] > 0.5]['Feature'].tolist()
print(f"\n✓ {len(selected_features)} features sélectionnées (importance > 0.5%)")
print(f"  {', '.join(selected_features)}")

X_sel = data[selected_features].copy()

# =============================================================================
# 4. SCALING & SPLIT
# =============================================================================
print("\n[4/6] NORMALISATION ET SPLIT CHRONOLOGIQUE")
print("-" * 130)

scaler = MinMaxScaler((0, 1))
X_norm = pd.DataFrame(scaler.fit_transform(X_sel), columns=selected_features, index=data.index)

y_scaler = MinMaxScaler((0, 1))
y_norm = y_scaler.fit_transform(y.values.reshape(-1, 1)).flatten()

split = int(len(X_norm) * 0.8)
X_tr, X_te = X_norm.iloc[:split], X_norm.iloc[split:]
y_tr, y_te = y_norm[:split], y_norm[split:]

print(f"✓ Train: {len(X_tr):,} points | Test: {len(X_te):,} points")

# =============================================================================
# 5. SÉQUENCES & ENTRAÎNEMENT LSTM
# =============================================================================
print("\n[5/6] CRÉATION SÉQUENCES ET ENTRAÎNEMENT LSTM")
print("-" * 130)

def make_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)

seq_len = 24  # 1 jour
X_tr_seq, y_tr_seq = make_sequences(X_tr.values, y_tr, seq_len)
X_te_seq, y_te_seq = make_sequences(X_te.values, y_te, seq_len)

X_tr_t = torch.FloatTensor(X_tr_seq).to(device)
y_tr_t = torch.FloatTensor(y_tr_seq).reshape(-1, 1).to(device)
X_te_t = torch.FloatTensor(X_te_seq).to(device)
y_te_t = torch.FloatTensor(y_te_seq).reshape(-1, 1).to(device)

tr_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=32, shuffle=False)
te_loader = DataLoader(TensorDataset(X_te_t, y_te_t), batch_size=32, shuffle=False)

print(f"✓ Seq length: {seq_len} | Train seqs: {len(X_tr_seq)} | Test seqs: {len(X_te_seq)}")

# Modèle LSTM
class LSTM_Final(nn.Module):
    def __init__(self, input_sz, hidden_sz=64):
        super().__init__()
        self.lstm = nn.LSTM(input_sz, hidden_sz, num_layers=2, dropout=0.3, batch_first=True)
        self.fc = nn.Linear(hidden_sz, 1)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

print(f"\n🏗️  Modèle: LSTM(2 couches, hidden=64) + Dense(1)")

model = LSTM_Final(len(selected_features)).to(device)
opt = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

print(f"📡 Device: {device}")

# Entraînement
print(f"\n🚀 Entraînement (30 epochs)...")
best_val = float('inf')
patience_cnt = 0

for ep in range(30):
    model.train()
    tr_loss = 0
    for X_b, y_b in tr_loader:
        opt.zero_grad()
        y_h = model(X_b)
        loss = loss_fn(y_h, y_b)
        loss.backward()
        opt.step()
        tr_loss += loss.item()
    
    model.eval()
    te_loss = 0
    with torch.no_grad():
        for X_b, y_b in te_loader:
            y_h = model(X_b)
            te_loss += loss_fn(y_h, y_b).item()
    
    te_loss /= len(te_loader)
    
    if (ep + 1) % 10 == 0:
        print(f"   Epoch {ep+1:2d} | Train: {tr_loss/len(tr_loader):.6f} | Val: {te_loss:.6f}")
    
    if te_loss < best_val:
        best_val = te_loss
        patience_cnt = 0
    else:
        patience_cnt += 1
        if patience_cnt >= 8:
            print(f"   → Early stopping à epoch {ep+1}")
            break

print(f"✓ Entraînement complété")

# =============================================================================
# 6. ÉVALUATION & RÉSULTATS
# =============================================================================
print("\n[6/6] ÉVALUATION ET RÉSULTATS")
print("-" * 130)

model.eval()
with torch.no_grad():
    y_pred_norm = model(X_te_t).cpu().numpy()

# Inverse scaling
y_real = y_scaler.inverse_transform(y_te_seq.reshape(-1, 1))
y_pred = y_scaler.inverse_transform(y_pred_norm)

# Baseline
y_naive = y_real[:-1]
y_real_eval = y_real[1:]

# Métriques
rmse_lstm = np.sqrt(mean_squared_error(y_real_eval, y_pred[:-1]))
rmse_naive = np.sqrt(mean_squared_error(y_real_eval, y_naive))
mae_lstm = mean_absolute_error(y_real_eval, y_pred[:-1])
mae_naive = mean_absolute_error(y_real_eval, y_naive)

improvement = (rmse_naive - rmse_lstm) / rmse_naive * 100

print(f"\n📊 RÉSULTATS FINAUX")
print("=" * 80)
print(f"  RMSE LSTM      : {rmse_lstm:.4f} kW")
print(f"  RMSE Baseline  : {rmse_naive:.4f} kW")
print(f"  MAE LSTM       : {mae_lstm:.4f} kW")
print(f"  MAE Baseline   : {mae_naive:.4f} kW")
print(f"  Amélioration   : {improvement:+.2f}%")
print("=" * 80)

if rmse_lstm < rmse_naive:
    print(f"\n✅ ✅ ✅ VICTOIRE ✅ ✅ ✅")
    print(f"LSTM est {improvement:.2f}% meilleur que le baseline naïf!")
else:
    print(f"\n⚠️  Le modèle nécessite plus d'optimisation")

# =============================================================================
# VISUALISATION FINALE
# =============================================================================
print(f"\n📈 Génération du graphique final...")

test_dates = X_te.index[seq_len:]
last_days = 20 * 24  # 20 derniers jours

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(18, 10))

# Graphique 1: 20 derniers jours
ax1.plot(test_dates[-last_days:], y_real[-last_days:].flatten(), 'b-', linewidth=2.5, label='Réalité', marker='o', markersize=3, alpha=0.7)
ax1.plot(test_dates[-last_days:], y_pred[-last_days:].flatten(), 'r--', linewidth=2.5, label='Prédiction LSTM', marker='s', markersize=3, alpha=0.7)
ax1.fill_between(test_dates[-last_days:], y_real[-last_days:].flatten(), y_pred[-last_days:].flatten(), alpha=0.2, color='orange')
ax1.set_ylabel('Puissance (kW)', fontsize=12, fontweight='bold')
ax1.set_title(f'LSTM vs Réalité - 20 Derniers Jours | RMSE: LSTM {rmse_lstm:.4f} kW / Baseline {rmse_naive:.4f} kW', 
              fontsize=13, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_facecolor('#f8f9fa')

# Graphique 2: Distribution des erreurs
errors_lstm = y_real[:-1].flatten() - y_pred[:-1].flatten()
errors_naive = y_real_eval.flatten() - y_naive.flatten()

ax2.hist(errors_lstm, bins=50, alpha=0.6, label=f'Erreurs LSTM (std={errors_lstm.std():.3f})', color='red', edgecolor='black')
ax2.hist(errors_naive, bins=50, alpha=0.6, label=f'Erreurs Baseline (std={errors_naive.std():.3f})', color='blue', edgecolor='black')
ax2.axvline(0, color='black', linestyle='--', linewidth=2)
ax2.set_xlabel('Erreur (kW)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Fréquence', fontsize=12, fontweight='bold')
ax2.set_title('Distribution des Erreurs de Prédiction', fontsize=13, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_facecolor('#f8f9fa')

fig.autofmt_xdate(rotation=45)
plt.tight_layout()
plt.savefig('LSTM_Final_Onduleur2.png', dpi=300, bbox_inches='tight')
print(f"✓ Graphique sauvegardé: 'LSTM_Final_Onduleur2.png'")
plt.close()

# =============================================================================
# RÉSUMÉ FINAL
# =============================================================================
print("\n" + "=" * 130)
print(" " * 50 + "RÉSUMÉ DU PIPELINE")
print("=" * 130)

print(f"""
📊 DONNÉES & PREPROCESSING :
   - Source: onduleur1_2.csv
   - Points traités: {len(data):,} (horaires)
   - Train/Test split: 80% / 20%
   - Features sélectionnées: {len(selected_features)} (> 0.5% importance)
   
🎯 FEATURES UTILISÉES :
   {', '.join(selected_features)}

🧠 MODÈLE LSTM :
   - Architecture: LSTM (2 couches, hidden=64, dropout=0.3) → Dense(1)
   - Séquence: {seq_len} heures (1 jour)
   - Optimiseur: Adam (LR=0.001)
   - Early stopping: 8 epochs sans amélioration
   
📈 PERFORMANCES :
   - RMSE LSTM:     {rmse_lstm:.4f} kW
   - RMSE Baseline: {rmse_naive:.4f} kW
   - MAE LSTM:      {mae_lstm:.4f} kW
   - MAE Baseline:  {mae_naive:.4f} kW
   - Amélioration:  {improvement:+.2f}%

✅ STATUS: {'VICTOIRE !' if rmse_lstm < rmse_naive else 'À optimiser'}
""")

print("=" * 130)
print(" " * 48 + "✅ PIPELINE COMPLÉTÉ AVEC SUCCÈS")
print("=" * 130)
