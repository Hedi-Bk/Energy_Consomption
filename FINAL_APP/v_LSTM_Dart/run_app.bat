@echo off
REM Script batch pour lancer l'application Streamlit DARTS LSTM

echo.
echo ========================================
echo  DARTS LSTM - Application Streamlit
echo ========================================
echo.

REM Vérifier si l'environnement virtuel existe
if not exist ".venv" (
    echo ❌ Environnement virtuel non trouvé!
    echo.
    echo Création de l'environnement virtuel...
    python -m venv .venv
    if errorlevel 1 (
        echo ❌ Erreur lors de la création de l'env virtuel
        pause
        exit /b 1
    )
    echo ✅ Environnement virtuel créé
    echo.
)

REM Activer l'environnement virtuel
echo Activation de l'environnement virtuel...
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo ❌ Erreur lors de l'activation de l'env virtuel
    pause
    exit /b 1
)
echo ✅ Environnement virtuel activé
echo.

REM Vérifier si streamlit est installé
echo Vérification des dépendances...
pip show streamlit > nul 2>&1
if errorlevel 1 (
    echo ⚠️  Streamlit non trouvé, installation en cours...
    pip install -r requirements.txt
    if errorlevel 1 (
        echo ❌ Erreur lors de l'installation des dépendances
        pause
        exit /b 1
    )
    echo ✅ Dépendances installées
    echo.
)

REM Vérifier que le modèle existe
if not exist "DARTS_MODEL\darts_lstm_model.pt" (
    echo ❌ ERREUR: Le modèle DARTS n'est pas trouvé!
    echo    Vérifiez que le dossier DARTS_MODEL existe
    echo    avec le fichier darts_lstm_model.pt
    echo.
    pause
    exit /b 1
)
echo ✅ Modèle DARTS trouvé
echo.

REM Lancer Streamlit
echo ========================================
echo Lancement de l'application...
echo ========================================
echo.
echo 🚀 Application disponible à:
echo    http://localhost:8501
echo.
echo Appuyez sur Ctrl+C pour arrêter l'application
echo ========================================
echo.

streamlit run app_darts.py

pause
