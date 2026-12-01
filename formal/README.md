# Auto-Tuner Formal Verification (Lean 4)

Dieses Verzeichnis enthält die formale Lean-4-Verifikation der mathematischen und
Zustandsmaschinen-Kerne des Auto-Tuners sowie das JSON-Orakel für automatisierte
Differential-Property-Tests (`tests/test_formal_differential.py`) gegen die laufende
Python-Implementierung.

## Was ist formal bewiesen?

Alle Beweise nutzen ausschließlich **Lean 4 Core/Std** (kein Mathlib, keine eigenen
Axiome, kein `sorry`, exakt in `Nat`/Kreuzmultiplikation statt `Float`):

| Modul | Python-Ziel | Bewiesene Kerneigenschaften |
|---|---|---|
| `AutoTunerFormal/TensorSplit.lean` | `tuner.py:_split_layers_by_bytes` | Längen- & Layer-Partitionserhaltung, nie all-zero, Front-Cap-Sicherheit, Fix-up-Invarianten, Terminierung via Potentialfunktion, lokale Fixpunkt-Optimalität |
| `AutoTunerFormal/KvPolicy.lean` | `tuner.py:kv_quant_factor`, `_pick_kv_quant` | Positive Faktoren (`quantFactor800`, inkl. exaktes `q2_1` = `20/128 = 5/32 = 0.15625`), strenge Kompressions-Monotonie, `model_max_ctx`-Clamping, Q8-Präferenz, Q4-Fallback-Äquivalenz, opt-in Q2-Degradation (`Q4/Q4 → Q4/Q2 → Q2/Q2`), kein stilles F16-Upgrade, Pin- & `manual+turbo`-Treue |
| `AutoTunerFormal/MoeCache.lean` | `tuner.py:plan_moe_cache`, `moe_weight_pools` | Host-Cache erfordert Device-Cache (`--moe-cache-host-mib → --moe-cache-mib > 0`), Capability-Gating, Dense/CPU-only aus, Opt-in-Pflicht, Auto-Host nur bei Capacity + SSD + RAM-Spill, VRAM/RAM/Unified-Budget-Soundness, keine Überallokation über Experten hinaus, CPU-Share-Schranken, exakte GPU+CPU+Disk-Massenerhaltung (kein Double-Counting) |
| `AutoTunerFormal/AdaptiveMemory.lean` | `adaptive_memory.py` (`eligible`, `fits`, `plan`) | Zwei-Pool-Budget-Soundness (inkl. `moe_cache_vram_gb`, `moe_cache_host_ram_gb`, `draft_kv_vram_gb`), Batch/Ubatch-Schranken (`≤256`/`≤128`), Windows-Streaming-Vertrag, geordnete Feature-Degradation (`vision → draft`), maximale Kontextlänge & Tie-Breaking zugunsten früherer Stages |
| `AutoTunerFormal/Offload.lean` | `tuner.py:_gpu_usable_cap_gb`, `_decide_moe_offload` (exact), `_decide_offload` (two-pool) | Per-GPU-Cap-Grenzen & Secondary-Schwelle, MoE-Prefix-Massenerhaltung/Budget/Optimalität (preferred & fallback), Dense-Two-Pool-Budget & maximale GPU-Layer |
| `AutoTunerFormal/ProfilePrecedence.lean` | `performance_target.py:resolve_performance_target`, `settings_loader.py:match_profile` | Target-Präzedenz (`CLI > Profile > Default > balanced`), blockierte Architekturen unüberschreibbar, `arch_authoritative`-Override, längstes Filename-Pattern |
| `AutoTunerFormal/CommandInvariants.lean` | `tuner.py:build_command`, `build_diffusion_command`, `veto_unsafe_mlock`, `emit_moe_cache_flag_names`, `q2_auto_eligible`, `adjust_system_for_running_servers` | Kein `draft-mtp` + `ngram-mod`-Konflikt (#23154), `draft-mtp` + `ngram-map-k4v` erlaubt, Diffusion-Schedule-XOR, sicheres `mlock`-Veto, Adaptive-Launch-Normalisierung, Multi-GPU-Drafter-Device-Guard, MoE-Cache-CLI-Gating, Q2-Backend-Gate (nur CPU/Vulkan), kein Double-Counting fertiger Server |
| `AutoTunerFormal/ControlApi.lean` | `control_api.py:ControlApiServer` | Induktive Safety über alle erreichbaren Zustände: Mutual Exclusion (`active` vs `loading`), Active-URL-Äquivalenz, Lease-Schutz bei `inflight > 0`, exakter Rollback bei `backend_untouched`, kein Stale-Rollback nach `clear_active` |

## Lokal bauen & prüfen

Voraussetzung: `elan` (installiert automatisch die in `formal/lean-toolchain` gepinnte Lean-4-Version).

```bash
# 1. Alle Beweise prüfen und Orakel-Binary bauen
cd formal
lake build

# 2. Kernel-Level Zero-sorry- & Axiom-Gate prüfen
lake env lean AutoTunerFormal/VerifyAxioms.lean

# 3. Differential-Property-Tests (inkl. ControlApi Stateful State Machine) gegen Python laufen lassen
cd ..
AUTOTUNER_REQUIRE_FORMAL=1 pytest tests/test_formal_differential.py -v
```

Ohne gebautes Orakel-Binary überspringt `tests/test_formal_differential.py` sich automatisch,
sofern `AUTOTUNER_REQUIRE_FORMAL=1` nicht gesetzt ist.

## Wartungsregeln

- **Keine Lean-Arbeit nötig** bei: neuen YAML-Profilen in `settings/`, GUI-Änderungen in
  `qt_launcher.py`, Hardware-Probing in `hardware.py`, Scanner-Regex-Anpassungen in
  `scanner.py`, oder neuen `llama.cpp`-Build-Version-Gates.
- **Lean-Anpassung nötig** nur bei semantischen Änderungen an den 7 oben gelisteten
  Entscheidungskernen — der CI-Job `formal-verify` meldet jede Abweichung zwischen
  Python und Lean-Orakel sofort über `test_formal_differential.py`.
