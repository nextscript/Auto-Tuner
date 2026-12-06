@echo off
REM Startet den AutoTuner Qt-Launcher ohne sichtbares Terminal-Fenster.
REM Nutzt das projekteigene .venv (pythonw.exe = kein Konsolenfenster).

cd /d "%~dp0"

REM -- Pfade: AutoTuner nutzt automatisch die gespeicherten Ordner aus ---------
REM %USERPROFILE%\.autotuner\autotuner_settings.json (Modelle + llama.cpp).
REM Nur als optionaler Fallback/Override auskommentieren:
REM set "AUTOTUNER_MODELS=I:\models"
REM set "LLAMA_CPP_DIR=L:\LAB\ai-local"

REM -- venv-Interpreter bevorzugen, sonst auf globales pythonw zurueckfallen --
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" (
    echo [WARN] .venv nicht gefunden - nutze globales pythonw.
    echo        venv anlegen:  py -m venv .venv ^&^& .venv\Scripts\activate ^&^& pip install -r requirements.txt
    set "PYW=pythonw"
)

REM start "" entkoppelt den Prozess vom aktuellen cmd-Fenster.
start "" "%PYW%" "%~dp0qt_launcher.py" %*