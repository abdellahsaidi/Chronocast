@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -m venv .venv || goto erreur
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto erreur
echo Ouvrez http://127.0.0.1:5000 dans votre navigateur.
.venv\Scripts\python.exe app.py
pause
exit /b
:erreur
echo Echec de l installation. Verifiez la version de Python et la connexion Internet.
pause
