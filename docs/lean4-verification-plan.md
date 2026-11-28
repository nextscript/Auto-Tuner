# Ablaufplan: Formale Verifikation des Auto-Tuners mit Lean 4

Dieses Dokument beschreibt einen vollständigen, schrittweisen Plan vom **aktuellen Stand im Repository** bis zum fertig verifizierten, per Differential-Testing an Python gekoppelten und in GitHub Actions abgesicherten **Lean-4-Verifikationspaket**.

---

## 1. Ausgangslage (Stand jetzt) & Zielbild

### Aktueller Stand im Repo
- **Codebase**: Python-Anwendung (u. a. `tuner.py` ~6.975 LOC, `scanner.py` ~2.230 LOC, `hardware.py` ~2.218 LOC, `control_api.py` ~1.129 LOC, `adaptive_memory.py` 142 LOC, `performance_target.py` 292 LOC, `settings_loader.py` 406 LOC, `qt_launcher.py` ~15.047 LOC).
- **Test- & CI-Setup**:
  - Lokale Umgebung: `python` und `pytest` vorhanden; `elan` / `lean` / `lake` sind noch **nicht** installiert.
  - CI (`.github/workflows/ci.yml`): `ruff`, `pytest` auf Windows/Linux/macOS × Python 3.10–3.14 sowie 6 Linux-Distro-Container.
  - Packaging: `build_exe.py` / PyInstaller für Windows, Linux und macOS.
- **Numerik im Bestand**: Budget- und Split-Berechnungen arbeiten aktuell durchgängig mit IEEE-754-`float` in GiB (inkl. `1e-9`-Toleranzen, `round(..., 3)` und `math.log2`).

### Kernprinzipien für das Design
1. **Verification Gap schließen**: Lean 4 beweist keinen Python-Code direkt. Damit Beweise und Python-Implementierung nicht auseinanderdriften, wird ab Phase 4 ein kompiliertes **Lean-Orakel** per **Differential-Property-Testing (`pytest` + `hypothesis`)** automatisiert gegen die echten Python-Funktionen geprüft.
2. **Exakte Arithmetik statt `Float`**: In Lean 4 ist `Float` opak (keine algebraischen Beweisregeln). Alle verifizierten Kerne rechnen in **exakten Bytes / MiB (`Nat` / `Int`)** oder **skalierten Ganzzahlen** (z. B. Faktor `× 100` für KV-Quants) und vermeiden Divisionen per Kreuzmultiplikation.
3. **Kein Mathlib-Ballast am Anfang**: Wir nutzen bewusst **nur Lean 4 Core / Std** (inkl. `omega`, `simp`, `decide`) ohne Mathlib. Das hält `lake build` lokal und in CI im Bereich von wenigen Sekunden statt Minuten/Gigabyte.
4. **Bestehende CI & Releases bleiben unangetastet**: Alles rund um Lean liegt isoliert in `formal/`. Die bestehenden Python-/Distro-/Release-Jobs brauchen kein Lean; stattdessen kommt ein eigener `formal-verify`-Job in `.github/workflows/ci.yml`.

### Scope: Was wird verifiziert — und was bewusst nicht?

| Kategorie | Module / Funktionen | Entscheidung |
|---|---|---|
| **In-Scope (Kern)** | `tuner.py:_split_layers_by_bytes`, `tuner.py:_pick_kv_quant`, `tuner.py:kv_quant_factor`, `adaptive_memory.py` (`eligible`, `fits`, `plan`), `tuner.py:_decide_moe_offload`, `tuner.py:_decide_offload`, `tuner.py:_gpu_usable_cap_gb`, `settings_loader.py:match_profile`, `performance_target.py:resolve_performance_target`, `tuner.py` Flag-Konfliktmatrix (`build_command` / `build_diffusion_command` / `veto_unsafe_mlock`), `control_api.py:ControlApiServer` (Zustandsmaschine) | **Formal in Lean 4 beweisen + Differential-Tests gegen Python** |
| **Out-of-Scope** | `qt_launcher.py` (GUI), `hardware.py` (WMI/DXGI/Registry/`lspci`/`nvidia-smi`), `server_process.py` & `launcher.py` (OS-Signale/Subprocess/Win32-Polling), `scanner.py` (Regex-Heuristiken auf Community-Dateinamen), empirische Buffer-Schätzungen (`compute_buffer_estimate_gb`, `_kv_headroom_reserve`), der 2.270-Zeilen-Monolith `_compute_config` als Ganzes, `llama.cpp`-Build-Version-Gates (`b10839..b12811`) | **Bleibt bei `pytest` / Integrationstests** (formale Beweise bringen hier keinen realen Mehrwert) |

---

## 2. Geplante Verzeichnisstruktur im Repository

```text
Auto Tuner/
├── formal/                                  # Eigenständiges Lean-4-Lake-Projekt
│   ├── lean-toolchain                       # Gepinnte stabile Lean-4-Version
│   ├── lakefile.toml                        # Lake-Konfiguration (Lib + Oracle-Exe)
│   ├── README.md                            # Kurzanleitung: lokal bauen & prüfen
│   └── AutoTunerFormal/
│       ├── Basic.lean                       # Gemeinsame Typen, Bytes/MiB-Helfer, Listen-Lemmas
│       ├── TensorSplit.lean                 # Phase 1: _split_layers_by_bytes
│       ├── KvPolicy.lean                    # Phase 2: kv_quant_factor & _pick_kv_quant
│       ├── AdaptiveMemory.lean              # Phase 3: adaptive_memory.fits & plan
│       ├── Offload.lean                     # Phase 5a: _decide_moe_offload & _decide_offload
│       ├── ProfilePrecedence.lean           # Phase 5b: match_profile & resolve_performance_target
│       ├── CommandInvariants.lean           # Phase 5c: CLI-Konfliktmatrix & veto_unsafe_mlock
│       ├── ControlApi.lean                  # Phase 6: Zustandsmaschine + Lease-/Rollback-Beweise
│       └── Oracle.lean                      # Phase 4: JSON-Batch-CLI für Differential-Tests
├── test_formal_differential.py              # Phase 4/5/6: pytest + hypothesis gegen Lean-Orakel
├── .github/workflows/ci.yml                 # Phase 7: zusätzlicher Job `formal-verify`
└── .gitignore                               # Phase 0: `formal/.lake/` ignorieren
```

> **Warum `formal/` als eigener Unterordner?**
> `ruff`, `mypy`, `pyright`, `pytest` (für normale Runs) und `build_exe.py` scannen Python-Dateien im Root. Durch `formal/` bleibt das gesamte Lean-Ökosystem sauber getrennt und stört keinen bestehenden Workflow.

---

## 3. Phasenplan (Stand jetzt → Fertig)

```text
Phase 0: Setup & Gerüst (1–2 h)
   │
   ▼
Phase 1: Tensor Split (tuner.py:_split_layers_by_bytes)         ◄── Pilot 1 (höchster algorithmischer Wert)
   │
   ▼
Phase 2: KV-Quant-Policy (tuner.py:_pick_kv_quant)              ◄── Pilot 2 (Policy + Edge-Case-Check)
   │
   ▼
Phase 3: Adaptive Memory (adaptive_memory.py)                   ◄── Pilot 3 (Budget & Stage-Optimalität)
   │
   ▼
Phase 4: Lean-Orakel & Differential-Testing (pytest+hypothesis) ◄── MEILENSTEIN 1 (ab hier kein Spec-Drift!)
   │
   ▼
Phase 5: Offload, Präzedenzregeln & CLI-Konfliktmatrix          ◄── Kern-Abdeckung der Planungslogik
   │
   ▼
Phase 6: Control API Zustandsmaschine (control_api.py)          ◄── Induktive Safety- & Rollback-Beweise
   │
   ▼
Phase 7: CI-Integration, Zero-sorry-Gate & Doku                 ◄── MEILENSTEIN 2 (Zielzustand fertig)
   │
   ▼
[Optional] Phase 8: Verified Core direkt aus Python aufrufen    ◄── Nur bei Bedarf an 0-%-Runtime-Gap
```

---

### Phase 0: Tooling & Projekt-Gerüst einrichten
**Geschätzter Aufwand**: 1–2 Stunden

#### Schritte
1. **Lean 4 über `elan` installieren (Windows)**:
   - Offiziellen `elan`-Installer für Windows ausführen (installiert `elan`, `lean`, `lake`).
   - Im Terminal prüfen: `elan --version`, `lean --version`, `lake --version`.
   - Optional für Komfort: VS-Code-Extension `leanprover.lean4` installieren (zeigt den Proof-State live pro Zeile im Infoview).
2. **Stabile Toolchain festpinnen**:
   - In `formal/lean-toolchain` eine konkrete stabile Version eintragen (z. B. `leanprover/lean4:v4.18.0` oder die aktuellste stabile Release-Version zum Startzeitpunkt — niemals `nightly` oder `stable` unpinned, damit CI reproduzierbar bleibt).
3. **Lake-Projekt anlegen**:
   - `formal/lakefile.toml` mit einer Library `AutoTunerFormal` und (später) einem Executable `autotuner-oracle`.
   - In `lakefile.toml` Compiler-Optionen streng setzen (z. B. Warnungen bei ungenutzten Variablen / `sorry` sichtbar halten).
4. **Repository-Hygiene**:
   - In `.gitignore` den Eintrag `formal/.lake/` ergänzen (Build-Artefakte gehören nicht ins Git).
   - Prüfen, dass `ruff check .` und `pytest` durch den neuen `formal/`-Ordner nicht beeinträchtigt werden.
5. **Dev-Test-Abhängigkeit für Phase 4 vorbereiten**:
   - `hypothesis` lokal im Dev-venv installieren (nicht in `requirements.txt` für Endnutzer aufnehmen, sondern nur in CI/Dev).

#### Akzeptanzkriterien (Done)
- `cd formal && lake build` läuft in < 5 Sekunden fehlerfrei durch.
- Ein triviales Test-Theorem in `AutoTunerFormal/Basic.lean` kompiliert ohne Warnung.
- `pytest` und `ruff check .` im Repo-Root bleiben unverändert grün.

---

### Phase 1: Pilotmodul 1 — Tensor Split (`tuner.py:_split_layers_by_bytes`)
**Referenz im Code**: `tuner.py` Zeilen 3660–3760  
**Geschätzter Aufwand**: 4–6 Stunden (inkl. Lean-4-Einarbeitung)

#### Warum hier starten?
`_split_layers_by_bytes` ist der sauberste nicht-triviale Algorithmus im gesamten Repo: ~95 Zeilen, keinerlei I/O, zwei echte Phasen (Front-Fill + adjacent Fix-up Pass) und reale Gefahr subtiler Off-by-one- oder Cap-Verletzungs-Bugs bei asymmetrischen MoE-Layern.

#### Modellierung in Lean (`formal/AutoTunerFormal/TensorSplit.lean`)
- Eingaben als exakte ganze Zahlen in Bytes (`List Nat`):
  - `layerBytes : List Nat`
  - `caps : List Nat`
- **Elimination von `float` + `1e-9`**:
  - Statt `acc + w > targets[j]` mit `targets[j] = totalBytes * (cap / totalCap)` rechnen wir exakt über Kreuzmultiplikation:
    - Abstand nach Überschreiten: `(acc + w) * totalCap - totalBytes * cap`
    - Abstand bei Stopp davor: `totalBytes * cap - acc * totalCap`
  - Statt `acc + w > caps[j] + 1e-9` exakt `acc + w > caps[j]`.
- Aufteilen in zwei sauber verifizierbare Hilfsfunktionen:
  1. `frontFill (layerBytes caps : List Nat) : List Nat`
  2. `fixupStep` + `fixupLoop (fuel : Nat) (layerBytes caps counts : List Nat) : List Nat`
  3. `splitLayersByBytes (layerBytes caps : List Nat) : List Nat`

#### Zu beweisende Theoreme
1. **`split_length`**: `(splitLayersByBytes layerBytes caps).length = caps.length`
2. **`split_sum_layers`**: `(splitLayersByBytes layerBytes caps).sum = layerBytes.length` (Partitionserhaltung: kein Layer verloren, keiner doppelt).
3. **`split_degenerate_nonzero`**: Bei `caps.length > 0` und `layerBytes.length > 0` existiert mindestens ein `c ∈ counts` mit `c > 0` (niemals ein ungültiges `--tensor-split 0,0,...`).
4. **`frontFill_front_caps`**: Nach `frontFill` erfüllt jede vordere GPU `j < caps.length - 1`: `devBytes layerBytes counts j ≤ caps[j]`.
5. **`fixup_preserves_invariants`**: Jeder Fix-up-Schritt erhält `counts.length = caps.length`, `counts.sum = layerBytes.length` und `∀ j < n - 1, devBytes j ≤ caps[j]`.
6. **`fixup_terminates_and_stable`**: Mit `fuel = layerBytes.length * caps.length` (oder exaktem Potential: Summe der Device-Indizes aller Layer nimmt bei jedem Shift strikt ab!) erreicht `fixupLoop` einen Fixpunkt.
7. **`fixup_local_optimality`**: Im Fixpunkt gibt es kein `j < n - 1`, bei dem GPU `j + 1` über `caps[j + 1]` liegt, `counts[j + 1] > 0` ist, und ihr erster Layer auf GPU `j` noch unter `caps[j]` passen würde.

#### Konkreter Abgleich mit Python
- Prüfen, ob das exakte Kreuzmultiplikations-Kriterium in `tuner.py:_split_layers_by_bytes` ebenfalls direkt (oder in Bytes) übernommen werden sollte, um die `+ 1e-9`-Float-Heuristik zu entfernen. *(Optional; dokumentieren vor jeder Code-Änderung.)*

#### Akzeptanzkriterien (Done)
- Alle 7 Theoreme in `TensorSplit.lean` ohne `sorry` und ohne `axiom` bewiesen.

---

### Phase 2: Pilotmodul 2 — KV-Quant-Policy (`tuner.py:_pick_kv_quant`)
**Referenz im Code**: `tuner.py` Zeilen 2880–2915 (`kv_quant_factor`) und Zeilen 3829–3908 (`_pick_kv_quant`, `_turbo_quant_for`)  
**Geschätzter Aufwand**: 2–4 Stunden

#### Modellierung in Lean (`formal/AutoTunerFormal/KvPolicy.lean`)
- Induktiver Typ `KvQuant`:
  `f16 | f8_e4m3 | q8_0 | q5_0 | q4_0 | turbo4 | turbo3 | turbo3_tcq | turbo2 | turbo2_tcq`
- `quantFactorPct : KvQuant → Nat` (exakte Prozentwerte von F16: `100, 50, 55, 40, 32, 27, 24, 20, 16, 13`).
- `turboQuantFor : KvQuant → KvQuant` (1:1-Abbildung von `_TURBO_QUANT_MAP`).
- `pickKvQuant` auf Basis exakter Ganzzahl-Vergleiche (Budget in KiB/Bytes statt `float * 1024 * 0.98`, d. h. `budgetUnits * 98` vs. `targetCtx * perTokUnits * 100`).

#### Zu beweisende Theoreme
1. **`quantFactorPct_pos`**: `∀ q, quantFactorPct q > 0` (niemals Division durch 0).
2. **`quantFactor_monotone_ladder`**:
   `quantFactorPct .f16 > quantFactorPct .q8_0 > quantFactorPct .q5_0 > quantFactorPct .q4_0 > quantFactorPct .turbo4 > quantFactorPct .turbo3 > quantFactorPct .turbo2`.
3. **`pick_clamps_target_ctx`**: Wenn `modelMaxCtx > 0`, beeinflusst ein `targetCtx > modelMaxCtx` das Ergebnis nicht gegenüber `modelMaxCtx`.
4. **`pick_prefers_q8_when_fits`**: Ohne Pins und ohne Turbo gilt: Passt `(q8_0, q8_0)` für das effektive `targetCtx` ins Budget, gibt `pickKvQuant` exakt `(.q8_0, .q8_0)` zurück.
5. **`pick_q4_fallback_iff`**: Ohne Pins und ohne Turbo gibt `pickKvQuant` genau dann `(.q4_0, .q4_0)` zurück, wenn `(.q8_0, .q8_0)` das effektive `targetCtx` **nicht** ins Budget bringt.
6. **`pick_never_upgrades_to_f16`**: Ohne expliziten F16-Pin gibt `pickKvQuant` niemals `.f16` zurück (sichert explizit die Policy-Aussage im Docstring L3845–L3846 ab).
7. **`pick_respects_manual_pins`**: Wenn `forceK = some k` (bei `turbo = false`), ist das Ergebnis-K immer `k` (analog für `forceV`).

#### Bekannter Edge-Case aus der Code-Analyse (bewusst klären!)
In `tuner.py` Zeilen 3904–3906 wendet `_pick_kv_quant` bei `turbo=True` das Mapping `_turbo_quant_for` am Ende auch dann an, wenn nur **ein** Pin (`force_cache_k` ODER `force_cache_v`) gesetzt war — während `_compute_config` (L5183) bei **beiden** gesetzten Pins `_pick_kv_quant` komplett überspringt.
- **Aufgabe in Phase 2**: Bewusst entscheiden, welches Verhalten gewünscht ist („Pin gewinnt immer über Turbo“ vs. „Turbo mappt auch einzelne Pins“), in Lean als Spezifikation festlegen und den Python-Code (inkl. Test in `test_kv_policy.py`) danach ausrichten.

#### Akzeptanzkriterien (Done)
- Alle 7 Theoreme ohne `sorry` bewiesen; Entscheidung zum `turbo + single-pin`-Edge-Case dokumentiert.

---

### Phase 3: Pilotmodul 3 — Adaptive Memory (`adaptive_memory.py`)
**Referenz im Code**: `adaptive_memory.py` Zeilen 11–142 (`eligible`, `fits`, `plan`)  
**Geschätzter Aufwand**: 3–5 Stunden

#### Modellierung in Lean (`formal/AutoTunerFormal/AdaptiveMemory.lean`)
- Strukturen in exakten MiB (`Nat`):
  - `HostFootprint`, `DeviceFootprint`, `SafetyBands`, `SystemFreeMem`
  - `CandidateCfg` (enthält Footprint, `ctx`, `batch`, `ubatch`, `adaptiveMemory`, `disableVision`, `disableDraft`, `loadMode`, `noMmap`, `mlock`, `nCpuMoe`)
- `fits (cfg : CandidateCfg) (sys : SystemFreeMem) (safety : SafetyBands) : Bool`
- `Stage := Fin 4` (Stage 0 = alle Features, Stage 1 = kein Prompt-Cache, Stage 2 = kein Draft, Stage 3 = keine Vision).
- `plan (compute : Stage → Option CandidateCfg) (sys : SystemFreeMem) (safety : SafetyBands) (hasMmproj isWindows forceMlock : Bool) : Option CandidateCfg`
  - Modelliert exakt die Schleife L94–L138 und die Auswahl des ersten Maximums nach `ctx` (wie Pythons `max(candidates, key=lambda c: c.ctx)`).

#### Zu beweisende Theoreme
1. **`plan_sound_fits`**: `plan ... = some cfg → fits cfg sys safety = true` (Budget-Garantie für jede zurückgegebene Konfiguration).
2. **`plan_enforces_bounds`**: `plan ... = some cfg → cfg.adaptiveMemory = true ∧ cfg.batch ≤ 256 ∧ cfg.ubatch ≤ 128`.
3. **`plan_windows_streams_without_mmap`**: Wenn `isWindows = true ∧ forceMlock = false`, dann `cfg.noMmap = true ∧ cfg.mlock = false ∧ cfg.loadMode = .none`.
4. **`plan_degradation_order`**: `cfg.disableVision = true → cfg.disableDraft = true` (Vision wird niemals deaktiviert, während Draft noch aktiv bleibt).
5. **`plan_vision_flag_requires_mmproj`**: `hasMmproj = false → cfg.disableVision = false`.
6. **`plan_maximizes_ctx`**: Für jede Stage `s : Fin 4`, deren `compute s` ein passendes Ergebnis `c` liefert, gilt `c.ctx ≤ cfg.ctx`.
7. **`plan_tiebreak_prefers_lower_stage`**: Existiert eine passende Stage `s` mit maximalem `ctx`, wählt `plan` die **kleinste** solche Stage (erhält maximal viele Nutzer-Features).
8. **`plan_none_iff_all_fail`**: `plan ... = none ↔ ∀ s : Fin 4, ¬(∃ c, compute s = some c ∧ fits c sys safety)`.

#### Akzeptanzkriterien (Done)
- Alle 8 Theoreme ohne `sorry` bewiesen.

---

### Phase 4: Brücke zu Python — Lean-Orakel & Differential-Testing (MEILENSTEIN 1)
**Referenz im Code**: Neue Dateien `formal/AutoTunerFormal/Oracle.lean` und `test_formal_differential.py`  
**Geschätzter Aufwand**: 3–5 Stunden

> **Warum schon jetzt und nicht ganz am Schluss?**
> Ab Phase 4 ist das Verification Gap geschlossen. Jede weitere Lean-Spezifikation (Phasen 5 und 6) wird ab sofort direkt gegen den laufenden Python-Code geprüft — Bugs und Spec-Drift fallen sofort auf.

#### Schritte
1. **Batch-JSON-Protokoll in `formal/AutoTunerFormal/Oracle.lean`**:
   - Liest zeilenweise JSON-Requests von `stdin` (`{"op": "split_layers", ...}`, `{"op": "pick_kv_quant", ...}`, `{"op": "adaptive_plan", ...}`) und schreibt pro Zeile ein JSON-Ergebnis nach `stdout`.
   - Lean 4 enthält `Lean.Data.Json` direkt in der Standard-Installation (kein externes Paket nötig!).
   - Ein einzelner Subprozess verarbeitet hunderte Testfälle in Millisekunden (kein Prozess-Start-Overhead pro Testfall).
2. **Executable in `formal/lakefile.toml` registrieren**:
   - `[[lean_exe]] name = "autotuner-oracle" root = "AutoTunerFormal.Oracle"`
   - Kompilieren mit `cd formal && lake build autotuner-oracle`.
3. **Differential-Testsuite `test_formal_differential.py` schreiben**:
   - Startet das Orakel als `pytest`-Session-Fixture.
   - **Verhalten ohne Lean-Binary**:
     - Wenn `AUTOTUNER_REQUIRE_FORMAL=1` (in CI-Job `formal-verify`): harter Fail, falls Binary fehlt.
     - Lokal ohne `formal/.lake/build/bin/autotuner-oracle`: sauberer `pytest.skip(...)`, damit normale Entwickler und die Python-Matrix-Jobs nicht blockiert werden.
   - **Property-Based Tests mit `hypothesis`**:
     - `test_split_layers_matches_oracle`: 500+ zufällige Layer-/GPU-Konfigurationen (inkl. 1 GPU, 4 GPUs, leere Listen, 0-Caps, stark asymmetrische MoE-Layer mit Prefix-Nullen).
     - `test_pick_kv_quant_matches_oracle`: Kombinationen aus Budgets, `target_ctx`, `model_max_ctx`, `turbo`, Pins, asymmetrischen K/V-Anteilen.
     - `test_adaptive_memory_plan_matches_oracle`: Zufällige 4-Stage-Ergebnisse mit Gleichständen bei `ctx`, teilweisen `MemoryError`s und Budget-Überschreitungen.
4. **Abweichungen analysieren**:
   - Jede Differenz zwischen Python und Lean-Orakel klassifizieren:
     - *Echter Bug in Python* → dokumentieren & gezielt fixen.
     - *Reine Float-Rundungsdifferenz an exakter Grenze* → in `test_formal_differential.py` gezielt prüfen (oder Python auf exakte Ganzzahl-Logik umstellen).
     - *Fehler im Lean-Modell* → Lean-Modell korrigieren und Beweise nachziehen.

#### Akzeptanzkriterien (Done)
- `cd formal && lake build` + `AUTOTUNER_REQUIRE_FORMAL=1 pytest test_formal_differential.py` laufen vollständig grün durch (≥ 500 generierte Fälle pro Funktion).
- **Meilenstein 1 erreicht**: Du hast ein vorzeigbares, produktiv getestetes Lean-4-Verifikationspaket für die 3 wichtigsten Algorithmen.

---

### Phase 5: Kern-Erweiterung — Offload, Präzedenzregeln & CLI-Konfliktmatrix
**Geschätzter Aufwand**: 8–12 Stunden (in 3 unabhängige Teilpakete zerlegbar)

#### Teilpaket 5a: MoE- & Dense-Offload + GPU-Caps (`formal/AutoTunerFormal/Offload.lean`)
**Referenz im Code**: `tuner.py` Zeilen 3262–3600 (`_decide_offload`, `_decide_moe_offload`, `_gpu_usable_cap_gb`)

- **Zu beweisende Theoreme**:
  1. **GPU-Cap (`_gpu_usable_cap_gb`)**:
     - `0 ≤ usable ≤ free_vram` und `usable ≤ total_vram - floor` (bei `total_vram ≥ floor`).
     - Secondary-GPU-Ausschluss: `¬isPrimary ∧ rawUsable < 2048 MiB → usable = 0`.
  2. **MoE Exact-Experts-Pfad (`_decide_moe_offload`, L3466–L3492)**:
     - Prefix-Summe korrekt: `cpuBytes(count) = fixedCpu + (expertLayers.take count).sum`.
     - Massenerhaltung: `gpuBytes + cpuBytes = modelBytes`.
     - Grenz-Korrektheit: `0 ≤ count ≤ nLayers`, `fullOffload ↔ count = 0`.
     - Budget-Korrektheit: Jeder zurückgegebene Plan erfüllt `cpuBytes ≤ freeRam` und `spare ≥ headroomAbsolute`.
     - Optimalität: Existiert eine Wahl mit `spare ≥ rawKvReserve`, wird das **minimale** `count` (maximale GPU-Experten) gewählt; sonst das Maximum von `spare` über alle zulässigen Wahlen.
  3. **Dense Two-Pool-Pfad (`_decide_offload`, L3308–L3363)**:
     - Grenz-Korrektheit: `0 ≤ layersOnGpu ≤ nLayers`, `ngl = 999 ↔ full = true`.
     - Optimalität: Wenn mindestens eine Layer-Verteilung `totalKvCapacity ≥ kvReserve` in beiden Pools erfüllt, wird die mit den **meisten GPU-Layern** gewählt; sonst die mit maximaler `totalKvCapacity` (Tie-Break: meiste GPU-Layer).
  4. **Ehrliche Modellierung des nicht-exakten Fallback-Pfads**:
     - Explizit als eigener Fall modellieren, dass im historischen Non-Exact-Fallback (L3510–L3550) bei RAM-Knappheit statt Hard-Fail bewusst eine Overcommit-Planung mit Warnung zulässig ist — keine falschen Versprechen in den Theoremen!

#### Teilpaket 5b: Profile- & Performance-Target-Präzedenz (`formal/AutoTunerFormal/ProfilePrecedence.lean`)
**Referenz im Code**: `settings_loader.py` Zeilen 313–406 (`match_profile`), `performance_target.py` Zeilen 267–283 (`resolve_performance_target`)

- **Zu beweisende Theoreme**:
  1. **`resolve_target_total`**: Gibt für beliebige (auch ungültige/leere) Strings immer eines der 4 gültigen Targets (`safe`, `balanced`, `throughput`, `low_vram`) zurück.
  2. **`resolve_target_precedence`**: Gültiger `cliChoice` gewinnt immer über `profileChoice` und `default`; ungültiger `cliChoice` delegiert exakt an `profileChoice`.
  3. **`match_profile_blocked_arch_wins`**: Existiert ein Profil mit `runtime_block_reason ≠ ""` und passender `arch_fallback`, wird es **niemals** durch ein generisches Filename-Pattern überschrieben.
  4. **`match_profile_authoritative_arch_wins`**: Wenn `best` nicht blockiert ist, aber ein anderes Profil `arch_authoritative = true` für `arch` deklariert (und `arch ∉ best.arch_fallback`), gewinnt das autoritative Architektur-Profil (z. B. DeepSeek-V4.1 vs. V4).
  5. **`match_profile_longest_pattern`**: Ohne Sonder-Override gewinnt unter allen passenden Filename-Patterns immer das längste (bzw. das erste bei Gleichstand).
  6. **`match_profile_total`**: Gibt immer ein Profil zurück (Fallback auf generisches `_default` oder Builtin-Default).

#### Teilpaket 5c: CLI-Konfliktmatrix & `mlock`-Sicherheit (`formal/AutoTunerFormal/CommandInvariants.lean`)
**Referenz im Code**: `tuner.py` Zeilen 3973–4019 (`effective_load_mode`, `veto_unsafe_mlock`), Zeilen 6740–6759 (`build_diffusion_command`), Zeilen 6961–7350 (`build_command`)

- **Zu beweisende Theoreme**:
  1. **`spec_type_no_mtp_ngram_mod_conflict`**: `buildSpecTypes` erzeugt niemals gleichzeitig `"draft-mtp"` und `"ngram-mod"` (verhindert llama.cpp #23154 Crash).
  2. **`spec_type_allows_mtp_with_ngram_map`**: Mit `ngram_method = "ngram-map-k4v"` und integriertem MTP sind beide gleichzeitig enthalten.
  3. **`diffusion_schedule_xor`**: In `buildDiffusionSchedule` werden niemals `--diffusion-eps` und `--diffusion-block-length` gleichzeitig emittiert; sind beide gesetzt, gewinnt `block-length`.
  4. **`veto_mlock_safe`**: Nach `vetoUnsafeMlock` ist auf einem GPU-System ohne `forceMlock` und mit unbekanntem oder altem Build (`build < MIN_DISTINCT_MLOCK_BUILD`) der effektive Load-Mode niemals `mlock` oder `mmap+mlock`.
  5. **`adaptive_command_overrides_consistent`**: Wenn `cfg.adaptiveMemory = true`, erzwingt die Command-Normalisierung immer `batch ≤ 256`, `ubatch ≤ 128`, `loadMode = .none`, `noMmap = true`, `mlock = false`, sowie Vision-Aus bei `disableVision` und Speculative/Ngram-Aus bei `disableDraft`.
  6. **`multi_gpu_external_draft_requires_device`**: Bei aktivem `tensorSplit` und externem Drafter ohne `draftDevice` wird der Start immer abgelehnt.

#### Differential-Tests ergänzen
- Alle Funktionen aus 5a, 5b und 5c an `Oracle.lean` und `test_formal_differential.py` anbinden.

#### Akzeptanzkriterien (Done)
- Alle Theoreme in `Offload.lean`, `ProfilePrecedence.lean` und `CommandInvariants.lean` ohne `sorry` bewiesen.
- Differential-Tests für alle drei Module grün.

---

### Phase 6: Control API Zustandsmaschine (`control_api.py`)
**Referenz im Code**: `control_api.py` Zeilen 479–730 (`clear_active`, `_ensure_model_locked`, `acquire_proxy_lease`, `_release_proxy_lease`, `stop_active`)  
**Geschätzter Aufwand**: 5–8 Stunden

#### Modellierung in Lean (`formal/AutoTunerFormal/ControlApi.lean`)
- Zustand `ApiState`:
  - `activeModel : Option ModelId`
  - `activeRuntime : Option RuntimeId`
  - `backendUrl : Option Url`
  - `loadingModel : Option ModelId`
  - `inflight : Nat`
  - `snapshot : Option ActiveSnapshot` (während eines laufenden Switches)
- Induktive Übergangsrelation `Step : ApiState → Action → ApiState → Prop` mit allen realen Aktionen:
  - `startSwitch (m : ModelId) (r : Option RuntimeId)` (nur wenn `inflight = 0` und nicht bereits aktiv)
  - `finishSwitchOk (m : ModelId) (url : Url) (r : RuntimeId)`
  - `finishSwitchFail (m : ModelId) (backendUntouched : Bool)`
  - `clearActive` (z. B. GUI stoppt Server während eines Switches!)
  - `acquireLease` (nur wenn `activeModel.isSome ∧ backendUrl.isSome`)
  - `releaseLease`
  - `stopActive` (nur wenn `inflight = 0`)
- Induktive Erreichbarkeit `Reachable : ApiState → Prop` ausgehend von `initialState`.

#### Zu beweisende Safety-Invarianten (`∀ s, Reachable s → ...`)
1. **`inv_mutual_exclusion`**: `¬(s.activeModel.isSome ∧ s.loadingModel.isSome)` — ein Modell ist niemals gleichzeitig aktiv und im Ladevorgang.
2. **`inv_active_implies_url`**: `s.activeModel.isSome ↔ s.backendUrl.isSome` — kein aktives Modell ohne gültige Backend-URL.
3. **`inv_inflight_blocks_switch_and_stop`**: Wenn `s.inflight > 0`, schlagen `startSwitch` (auf anderes Modell/Runtime) und `stopActive` immer mit `model_busy` fehl.
4. **`inv_inflight_implies_active`**: Solange `s.inflight > 0` und kein externer `clearActive`-Abbruch kam (bzw. unter regulärem Betrieb ohne Zwangsabbruch), bleibt das geleaste Modell aktiv und unverändert.
5. **`inv_rollback_exact`**: Wenn nach `startSwitch` unmittelbar `finishSwitchFail (backendUntouched := true)` folgt (ohne zwischenzeitliches `clearActive`), entspricht der Folgezustand exakt dem Zustand vor `startSwitch`.
6. **`inv_clear_prevents_stale_rollback`**: Wenn während eines laufenden Switches `clearActive` auftritt und danach `finishSwitchFail (backendUntouched := true)` eintrifft, wird der alte Zustand **nicht** fälschlich restauriert (genau der Guard aus `control_api.py` L663–L665!).

#### Stateful Differential-Test in Python
- In `test_formal_differential.py` eine `hypothesis.stateful.RuleBasedStateMachine` bauen, die zufällige Aktionssequenzen (inkl. Switch-Fehlschlägen mit `backend_untouched=True/False`, parallelen Leases, `clear_active` mitten im Switch) sowohl gegen das Lean-Orakel als auch gegen eine echte `ControlApiServer`-Instanz (mit Mock-Callbacks) ausführt und nach jedem Schritt die Zustände vergleicht.

#### Akzeptanzkriterien (Done)
- Alle 6 Invarianten induktiv über `Reachable` ohne `sorry` bewiesen.
- Stateful Hypothesis-Test läuft mit ≥ 200 Sequenzen à 20+ Schritten fehlerfrei gegen `ControlApiServer`.

---

### Phase 7: CI-Integration, Zero-`sorry`-Gate & Dokumentation (MEILENSTEIN 2)
**Referenz im Code**: `.github/workflows/ci.yml`, `formal/README.md`  
**Geschätzter Aufwand**: 2–3 Stunden

#### Schritte
1. **Zero-`sorry`- & Axiom-Prüfung automatisieren**:
   - Kleines Prüf-Skript (oder Lean-Meta-Check `AutoTunerFormal/VerifyAxioms.lean` mit `#print axioms ...`), das sicherstellt:
     - Kein einziges `sorry` im gesamten `formal/`-Baum (`sorryAx` verboten).
     - Keine selbst eingeführten `axiom`-Deklarationen; nur Standard-Lean-Axiome (`propext`, `Classical.choice`, `Quot.sound`).
2. **Neuen CI-Job `formal-verify` in `.github/workflows/ci.yml` hinzufügen**:
   - Läuft auf `ubuntu-latest` (schnell, günstig, parallel zur Python-Matrix).
   - Schritte:
     1. `actions/checkout`
     2. `elan` installieren (gepinnt aus `formal/lean-toolchain`) + `actions/cache` auf `~/.elan` und `formal/.lake`.
     3. `cd formal && lake build` (kompiliert & verifiziert alle Beweise).
     4. `cd formal && lake build autotuner-oracle` + Zero-`sorry`/Axiom-Check.
     5. Python 3.12 + `pip install -r requirements.txt pytest hypothesis`.
     6. `AUTOTUNER_REQUIRE_FORMAL=1 pytest test_formal_differential.py -v`.
   - Bestehende Jobs (`lint`, `test`-Matrix, `linux-distros`) bleiben **vollständig unverändert**.
3. **Dokumentation (`formal/README.md`)**:
   - Kurze Erklärung: Was ist bewiesen, wie baut man es lokal, wann muss man `formal/` anfassen?
   - **Wichtige Wartungsregel festhalten**:
     - Neue YAML-Modelle in `settings/`, GUI-Änderungen in `qt_launcher.py`, Hardware-Probing in `hardware.py` oder neue `llama.cpp`-Build-Fixes erfordern **keinerlei** Arbeit in Lean!
     - Nur Änderungen an den 6 verifizierten Kern-Algorithmen erfordern eine Anpassung in `formal/` — und CI erinnert über `test_formal_differential.py` automatisch daran.

#### Akzeptanzkriterien (Done)
- GitHub-Actions-Job `formal-verify` ist grün.
- Alle bestehenden CI-Jobs (`lint`, `test`, `linux-distros`) sind unverändert grün.
- **Meilenstein 2 erreicht**: Vollständige Umsetzung der Empfehlung.

---

## 4. Gesamtaufwand & empfohlene Checkpoints

| Phase | Inhalt | Nutzen für sich allein |
|---|---|---:|---|
| **0** | `elan`/Lean 4 Setup & `formal/`-Gerüst | Lauffähige Umgebung |
| **1** | Tensor Split (`_split_layers_by_bytes`) | Erster echter, nicht-trivialer Beweis |
| **2** | KV-Quant-Policy (`_pick_kv_quant`) | Policy-Beweis + Klärung `turbo+pin`-Edge-Case |
| **3** | Adaptive Memory (`adaptive_memory.py`) | Budget- & Stage-Optimalität bewiesen |
| **4** | Lean-Orakel + Differential-Testing | **Checkpoint 1**: Kein Spec-Drift, echte Python-Prüfung |
| **5** | Offload + Präzedenz + CLI-Konfliktmatrix | Abdeckung der gesamten Planungs-Kernlogik |
| **6** | Control API Zustandsmaschine | Formale Safety-/Lease-/Rollback-Garantien |
| **7** | CI-Job `formal-verify` + Zero-`sorry`-Gate | **Checkpoint 2 (Ziel)**: Dauerhaft in CI abgesichert |
| **Gesamt (Phase 0–7)** | **Vollständige Empfehlung** | **Sauber verteilt auf ca. 4–7 Wochenenden** |

---

## 5. Typische Fallstricke (und wie dieser Plan sie vermeidet)

1. **„Ich versuche, `_compute_config` komplett zu formalisieren.“** → Scheitert an 2.270 Zeilen schnell wechselnder `llama.cpp`-Sonderfälle. *Lösung*: Nur die reinen Entscheidungskerne isolieren.
2. **„Ich benutze `Float` in Lean 4.“** → Blockiert jeden nicht-trivialen Beweis. *Lösung*: Alles in `Nat` (Bytes/MiB/Prozent) und Kreuzmultiplikation.
3. **„Ich ziehe sofort Mathlib rein.“** → Gigabytes an Cache, lange Ladezeiten, unnötige Komplexität. *Lösung*: Lean 4 Core + `omega`/`decide` reichen für alle Phasen 1–6.
4. **„Lean und Python laufen auseinander.“** → Beweise werden wertlose Papier-Doku. *Lösung*: Orakel + `hypothesis`-Differential-Tests bereits in Phase 4 und Pflicht-Check in CI ab Phase 7.
5. **„Ich lasse `sorry` liegen.“** → Ein einziges `sorry` entwertet die Beweiskette. *Lösung*: Automatisches Axiom-/Zero-`sorry`-Gate in Phase 7.
