# ⚡ Prédiction Consommation Électrique - Système Intelligent LSTM

**Système de prédiction basé sur l'apprentissage profond pour la consommation d'électité**

---

## 📋 Table des Matières

1. [Vue d'ensemble](#vue-densemble)
2. [Structure du Projet](#structure-du-projet)
3. [Versions Disponibles](#versions-disponibles)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Détails Techniques](#détails-techniques)
7. [FAQ](#faq)

---

## 🎯 Vue d'ensemble

Ce projet implémente un **système intelligent de prédiction de consommation électrique** basé sur des réseaux LSTM (Long Short-Term Memory) entraînés avec GPU.

### Capacités Principales

✅ **Prédiction 30 jours** (730 heures) basée sur 30 jours d'historique
✅ **Prédiction 72 heures** basée sur 72 heures d'historique
✅ **Calcul automatique des coûts** en Dinars Tunisiens (DT)
✅ **Visualisation interactive** avec Plotly
✅ **Interface web** simple avec Streamlit
✅ **Modèles pré-entraînés** sur GPU (prêts à l'emploi)

---

## 📁 Structure du Projet

```
FINAL_APP/
├── README.md                          # Ce fichier
├── MANUEL_UTILISATION.txt            # Guide détaillé d'utilisation
├── dataset_LSTM_Long.csv             # Dataset complet pour entraînement
│
├── v_LSTM_torch/                     # VERSION PRINCIPALE (PyTorch + GPU)
│   ├── app_30J.py                    # ⭐ Application Streamlit (30 jours)
│   ├── app_72h.py                    # ⭐ Application Streamlit (72 heures)
│   ├── exemple_30j.csv               # Fichier test (730 heures)
│   ├── exemple_72h.csv               # Fichier test (72 heures)
│   │
│   ├── train.ipynb                   # Notebook d'entraînement GPU
│   ├── train_quick.py                # Script d'entraînement rapide (CPU)
│   ├── model.py                      # Définition du modèle LSTM
│   │
│   ├── model_long/                   # Modèle pré-entraîné 30 jours
│   │   ├── lstm_30j_model.pt         # Poids du modèle (GPU-trained)
│   │   ├── config.pkl                # Hyperparamètres
│   │   └── scaler.pkl                # Normalisateur StandardScaler
│   │
│   ├── models/                       # Modèle pré-entraîné 72h
│   │   ├── lstm_consumption_model.pt # Poids du modèle
│   │   ├── config.pkl                # Hyperparamètres
│   │   └── scaler.pkl                # Normalisateur StandardScaler
│   │
│   └── __pycache__/                  # Cache Python (à ignorer)
│
└── v_LSTM_Dart/                      # Version alternative (Darts - expérimentale)
    └── [structure similaire]
```

---

## 🚀 Versions Disponibles

### Version 1️⃣ : Prédiction 30 Jours (app_30J.py)

**Meilleure pour :** Planification mensuelle, analyse long terme

| Aspect           | Détail                               |
| ---------------- | ------------------------------------ |
| **Entrée**       | 730 heures (30 jours) d'historique   |
| **Sortie**       | 730 heures (30 jours) de prédictions |
| **Contexte**     | 1 mois complet                       |
| **Architecture** | 2 couches LSTM (128 hidden units)    |
| **Entraînement** | 10 epochs sur GPU                    |
| **Modèle**       | `model_long/lstm_30j_model.pt`       |

### Version 2️⃣ : Prédiction 72 Heures (app_72h.py)

**Meilleure pour :** Court terme, ajustements rapides

| Aspect           | Détail                             |
| ---------------- | ---------------------------------- |
| **Entrée**       | 72 heures (3 jours) d'historique   |
| **Sortie**       | 72 heures (3 jours) de prédictions |
| **Contexte**     | Très court terme                   |
| **Architecture** | 1 couche LSTM (64 hidden units)    |
| **Entraînement** | 3 epochs (entraînement rapide)     |
| **Modèle**       | `models/lstm_consumption_model.pt` |

---

## 💾 Installation

### Prérequis

- Python 3.8+
- pip ou conda
- CUDA 11.8+ (optionnel, pour GPU - recommended)

### Étapes

#### 1. Cloner le Repository

```bash
git clone https://github.com/Hedi-Bk/Energy_Consomption.git
cd code_ML
```

#### 2. Créer l'Environnement Virtuel

```bash
python -m venv .venv
# Sous Windows
.\.venv\Scripts\activate
# Sous Linux/Mac
source .venv/bin/activate
```

#### 3. Installer les Dépendances

```bash
pip install -r requirements.txt
```

Dépendances principales :

- `torch` : Framework deep learning
- `streamlit` : Interface web
- `pandas` : Manipulation de données
- `numpy` : Calculs numériques
- `scikit-learn` : Normalisation et preprocessing
- `plotly` : Visualisation interactive

#### 4. Vérifier l'Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import streamlit; print(f'Streamlit: {streamlit.__version__}')"
```

---

## ⚡ Quick Start

### Option A : Prédiction 30 Jours

```bash
cd FINAL_APP/v_LSTM_torch
streamlit run app_30J.py
```

**Dans l'interface Streamlit :**

1. Ouvrez http://localhost:8501
2. Téléchargez `exemple_30j.csv` ou un fichier CSV avec 730 heures
3. Visualisez l'historique et les prédictions du mois suivant
4. Consultez les coûts estimés en DT

### Option B : Prédiction 72 Heures

```bash
cd FINAL_APP/v_LSTM_torch
streamlit run app_72h.py
```

**Dans l'interface Streamlit :**

1. Ouvrez http://localhost:8502 (port différent)
2. Téléchargez `exemple_72h.csv` ou un fichier CSV avec 72 heures
3. Visualisez l'historique et les prédictions des 3 jours suivants
4. Consultez les coûts estimés

---

## 🔧 Détails Techniques

### Architecture du Modèle (30 Jours)

```
Input (730, 7)
    ↓
LayerNorm
    ↓
LSTM Layer 1 (128 hidden) + Dropout(0.2)
    ↓
LSTM Layer 2 (128 hidden) + Dropout(0.2)
    ↓
Dense 128 → 64 + ReLU + Dropout(0.2)
    ↓
Dense 64 → 32 + ReLU + Dropout(0.2)
    ↓
Dense 32 → 1
    ↓
Output (730, 1)
```

### Features Utilisées (7)

1. **Onduleur_1_Actuel** - Courant électrique de l'onduleur (kW)
2. **Hour** - Heure du jour (0-23)
3. **DayOfWeek** - Jour de la semaine (0-6, 0=lundi)
4. **Is_Weekend** - Indicateur week-end (1=oui, 0=non)
5. **Lag_24h** - Consommation il y a 24 heures
6. **Lag_96h** - Consommation il y a 96 heures (4 jours)
7. **Target** - Consommation kW (variable à prédire)

### Entraînement

**Modèle 30 jours (model_long) :**

- Dataset : 11,583 heures historiques
- Epochs : 10
- Batch Size : 32
- Optimizer : Adam (lr=0.001, weight_decay=1e-5)
- Loss : MSELoss
- Device : GPU (CUDA)

**Modèle 72h (models) :**

- Dataset : 11,583 heures historiques
- Epochs : 3
- Batch Size : 32
- Optimizer : Adam
- Loss : MSELoss
- Device : CPU (compatible GPU)

### Normalisation

- **Méthode** : StandardScaler (sklearn)
- **Fitting** : Sur l'ensemble d'entraînement
- **Application** : Avant prédiction et inverse après

---

## 📊 Format des Données

### Structure CSV Requise

**Délimiteur :** Point-virgule (;)
**Encodage :** UTF-8

**Colonnes (dans cet ordre) :**

```csv
Onduleur_1_Actuel;Hour;DayOfWeek;Is_Weekend;Lag_24h;Lag_96h;Target
57456.6;0;1;0;29064.2;28852.225;29064.2
57459.65;1;1;0;29067.025;28855.05;29067.025
...
```

**Exigences :**

- 🔴 Modèle 30 jours : **Exactement 730 lignes** (+ header)
- 🔵 Modèle 72h : **Exactement 72 lignes** (+ header)
- Tous les champs doivent être numériques
- Pas de valeurs manquantes (NaN)

---

## 💰 Calcul des Coûts

**Prix du kWh :** 0.291 DT (Dinars Tunisiens)

**Formules utilisées :**

```
Coût horaire = Consommation (kWh) × 0.291 DT/kWh
Coût mensuel = Σ(Consommation horaire) × 0.291 DT/kWh
Différence = Coût prédit - Coût historique
Variation (%) = (Coût prédit - Coût historique) / Coût historique × 100%
```

---

## 🔧 Entraîner Votre Propre Modèle

### Méthode 1 : Notebook Jupyter (Recommandé pour GPU)

```bash
cd FINAL_APP/v_LSTM_torch
jupyter notebook train.ipynb
```

**Avantages :**

- Interface interactive
- Visualisation du training
- Ajustement des hyperparamètres facile
- Meilleur support GPU

### Méthode 2 : Script Python (Rapide)

```bash
cd FINAL_APP/v_LSTM_torch
python train_quick.py
```

**Avantages :**

- Entraînement rapide (3 epochs)
- Pas de GPU requis
- Idéal pour tests

---

## 🐛 Troubleshooting

### ❌ Erreur : "Modèle non trouvé"

**Cause :** Les fichiers du modèle ne sont pas aux bons endroits

**Solution :**

```bash
# Vérifier que ces fichiers existent :
# Pour app_30J.py :
FINAL_APP/v_LSTM_torch/model_long/lstm_30j_model.pt
FINAL_APP/v_LSTM_torch/model_long/config.pkl
FINAL_APP/v_LSTM_torch/model_long/scaler.pkl

# Pour app_72h.py :
FINAL_APP/v_LSTM_torch/models/lstm_consumption_model.pt
FINAL_APP/v_LSTM_torch/models/config.pkl
FINAL_APP/v_LSTM_torch/models/scaler.pkl
```

### ❌ Erreur : "Données insuffisantes"

**Cause :** Le fichier CSV n'a pas le bon nombre de lignes

**Solution :**

- Modèle 30J : Besoin de **730 lignes** exactement
- Modèle 72h : Besoin de **72 lignes** exactement
- Utilisez les fichiers exemple : `exemple_30j.csv` ou `exemple_72h.csv`

### ❌ Erreur : "Colonnes manquantes"

**Cause :** Le CSV n'a pas les bonnes colonnes

**Solution :**
Vérifiez que votre CSV contient exactement ces 7 colonnes (dans cet ordre) :

```
Onduleur_1_Actuel;Hour;DayOfWeek;Is_Weekend;Lag_24h;Lag_96h;Target
```

### ⚠️ Prédictions bizarres / NaN

**Cause :** Normalisation incorrecte ou données invalides

**Solution :**

1. Vérifier que les données ne contiennent pas de NaN
2. Vérifier que les valeurs sont numériques
3. Réentraîner le modèle si vous avez changé les données

### 🐢 App lente

**Cause :** Utilisation du CPU au lieu du GPU

**Solution :**

1. Vérifier que CUDA est installé : `python -c "import torch; print(torch.cuda.is_available())"`
2. Si False : installer CUDA (voir documentation PyTorch)
3. Si True : Le GPU sera utilisé automatiquement

---

## 📚 Ressources Supplémentaires

- **Dataset complet** : `dataset_LSTM_Long.csv`
- **Scripts de nettoyage** : `4.scripts/clean_data.py`
- **Notebook d'analyse** : `5.Data understanding/`
- **Scripts de features** : `4.scripts/list_features.py`

---

## 👥 Auteurs et Crédits

- **Développement** : Système d'apprentissage profond pour Smart Grid
- **Framework** : PyTorch + Streamlit
- **Données** : Historique de consommation électrique réelle
- **Université** : ASL - Groupe 2 - Smart Grid TP

---

## 📄 License

Projet académique - Libre d'utilisation dans le cadre éducatif

---

## 📞 Support

Pour les problèmes ou questions :

1. Consultez le `MANUEL_UTILISATION.txt`
2. Vérifiez les logs de la console Streamlit
3. Réentraînez le modèle si nécessaire

---

**Dernière mise à jour :** Décembre 2025
**Version :** 2.0 (PyTorch + GPU)
**Status :** ✅ Production Ready
