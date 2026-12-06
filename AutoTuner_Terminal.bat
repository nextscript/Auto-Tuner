@echo off
REM Wechselt ins Verzeichnis dieser .bat-Datei (egal von wo aus gestartet)
cd /d "%~dp0"

REM ---------------------------------------------------------------------------
REM AutoTuner laedt Modell- und llama.cpp-Ordner automatisch aus den
REM gespeicherten Einstellungen (%USERPROFILE%\.autotuner\autotuner_settings.json).
REM Nur wenn du diese Pfade gezielt fuer diese Sitzung ueberschreiben willst,
REM entferne das REM bei den beiden folgenden Zeilen:
REM set "AUTOTUNER_MODELS=I:\models"
REM set "LLAMA_CPP_DIR=L:\LAB\ai-local"
REM ---------------------------------------------------------------------------

REM -- venv-Interpreter bevorzugen, sonst auf globales python zurueckfallen ----
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [WARN] .venv nicht gefunden - nutze globales python.
    echo        venv anlegen:  py -m venv .venv ^&^& .venv\Scripts\activate ^&^& pip install -r requirements.txt
    set "PY=python"
)

REM Auto-Tuner starten und alle uebergebenen Argumente weiterreichen.
"%PY%" auto_tuner.py %*

REM Fenster offen halten, falls ein Fehler kommt - sonst klappt es zu
pause