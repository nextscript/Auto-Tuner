# AutoTuner for llama.cpp

Interactive launcher for `llama-server` that **detects your hardware**,
**scans your local GGUF collection**, and **auto-tunes** context length,
KV-cache quantization, GPU offload, threading, and batch size to fit in
the RAM/VRAM you actually have free — without manual edits.

# GUI & TUI Design (v5.7.4)

GUI (Auto Settings — Dark Theme):
![GUI Auto Settings](docs/images/image.png)

GUI (Expert Settings):
![GUI Expert Settings](docs/images/gui-expert.png)

GUI (Light Theme):
![GUI Light Theme](docs/images/gui-light.png)

TUI (Terminal):
![TUI](docs/images/tui.png)

Performance Test Result:
![Test](docs/images/image1.png)

**Live benchmark dashboard:** [See how the tested models run on the maintainer's hardware](https://dawasteh.github.io/Auto-Tuner/).

## Features

- **Interactive terminal menu** — pick from whatever GGUFs are in your
  models folder, no editing required.
- **End-to-end OCR documents (GUI + TUI)** — OCR models get a 📄 action that
  accepts images, multi-frame TIFF/GIF, PDF, Word/Office/OpenDocument,
  presentation, spreadsheet, or whole-folder input. Office files are converted
  with LibreOffice **before** the model claims RAM; PDFs are rendered with
  PyMuPDF; pages are normalized with Pillow and sent through llama-server's
  multimodal API. Per-page files, a combined Markdown/text result, and a hashed
  JSON manifest go to the selected output folder. The source documents are
  never modified.
- **Visible throughput logs** — AutoTuner emits `--perf` on current
  llama.cpp builds so the separate terminal keeps showing prompt/eval
  timings and tokens/s; append `--no-perf` if you want quieter logs.
- **Hardware auto-detection** — works on **AMD (ROCm)**, **NVIDIA**,
  **Intel**, and **Apple Silicon** (unified memory). Multi-GPU is
  supported via automatic `--tensor-split`. The split strategy depends on
  the model type:
  - **Sequential Primary-First Multi-GPU Waterfall** (since `v5.8.8`): a model
    that fits the primary (largest / highest-priority) card is pinned to it so
    the secondary GPU stays free; models that exceed the primary card fill the
    largest GPU up to its safe VRAM cap **first** (e.g. `32 GB` card packed
    full before touching the `16 GB` card), spill only the remainder onto the
    secondary GPU, and spill to DDR5 RAM only once all GPUs are full. For huge
    Direct-I/O MoE models (`> 1.2× free RAM`) on `b13435+`, AutoTuner uses
    `--moe-cache-fit` (with `--no-repack` and automatic Windows HIP host-RAM
    pinning) so `llama-server` fills every GPU right up to the safe margin.

  Device visibility is derived from the selected binary's own
  `--list-devices` table. AutoTuner emits only that backend's selector
  (`HIP_VISIBLE_DEVICES` or `GGML_VK_VISIBLE_DEVICES`) when known, so HIP and
  Vulkan's different physical-device order cannot silently select the wrong GPU.
- **Formally verified planning & state-machine core (Lean 4)** — 82
  machine-checked theorems (zero `sorry`, standard axioms only) across 8 modules
  in [formal/](formal/README.md) cover multi-GPU tensor splitting, Q8-first +
  experimental Q2 KV policy, MoE GPU/host cache planning & GPU+CPU+Disk mass
  conservation, adaptive two-pool memory fallback, MoE/dense offload optimality,
  profile/target precedence, CLI conflict & capability-gating invariants, and
  `ControlApiServer` lease/rollback safety — continuously cross-checked against
  the live Python code via a compiled Lean 4 JSON oracle and Hypothesis
  differential tests (`formal-verify` CI job).
- **Free-memory aware, Q8-first KV & experimental Q2 KV support** — Auto prefers
  symmetric `q8_0` for long-context and tool-calling quality, without spending
  spare memory on F16/BF16. Q4 is only a fallback when Q8 cannot hold the target
  context; incompatible runners/head dimensions use F16. Experimental **Q2_1 /
  Q2_0M** KV quantization (upstream Draft [PR #33243](https://github.com/ggml-org/llama.cpp/pull/33243) /
  [RFC #33261](https://github.com/ggml-org/llama.cpp/issues/33261), `2.50 bpw`,
  factor `0.15625` exact) is available in the Expert K/V dropdowns and as an
  opt-in automatic fallback (`Q4/Q4 → Q4/Q2 → Q2/Q2`) **only** when the
  selected `llama-server` binary advertises `q2_1`/`q2_0m` in `--help`, runs on
  **CPU or Vulkan**, has Flash Attention enabled, and the model's head
  dimensions are divisible by `64` (`QK2_1 = 64`). Never auto-selected on CUDA,
  HIP/ROCm, Metal, SYCL, or mainline builds without Q2 support. Speculative
  drafter KV (`--spec-draft-type-k/v`) is budgeted and alignment-checked
  independently.
- **MoE Cache & Storage-Hierarchy Awareness (VRAM → RAM → NVMe/SSD → Archive)** —
  Integrates mainline `--moe-cache-mib` (`b11538+`) and `--moe-cache-cpu-share`
  (`b12191+`) together with experimental SSD-backed MoE host caching
  (`--moe-cache-host-mib`, upstream Draft [PR #33248](https://github.com/ggml-org/llama.cpp/pull/33248))
  into the unified memory planner, Expert panel, and CLI. Detects the GGUF's
  storage tier (`nvme`, `ssd`, `hdd`, `network`, `removable`) and free space
  across Windows, Linux, and macOS; never emits `--moe-cache-host-mib` on
  unsupported builds or without `--moe-cache-mib > 0`; never assumes SSD cache
  beats RAM/mmap on HDD, network storage, or when RAM already holds the experts;
  and shows an explicit unavailable state in the GUI when the selected binary
  lacks PR #33248.
- **Per-family YAML profiles** in `settings/` — override sampling,
  max context, chat template, and llama-server flags per model family.
  Easy for contributors to extend without touching Python. Each profile's
  `notes` explanation is shown in the configuration preview and follows the
  interface language through the language packs' `profile_notes`.
- **Companion-file auto-pairing** — sibling files don't pollute the
  model menu, they're attached to their main model:
  - `mmproj` projectors → vision (longest-prefix wins). The `mmproj`
    marker is detected **anywhere in the filename**, not just as a
    leading `mmproj-` prefix — so a projector named with the marker
    mid-name (e.g. `qwen3.6-35b-a3b-mxfp4-moe-mmproj-f16.gguf`, where the
    vendor put the quant label before `mmproj`) is now paired correctly.
    Projectors saved with a literal **`.mmproj` extension** (some audio
    projectors) are picked up too, even though they don't match the
    `*.gguf` glob. Matching is separator-tolerant (`-moe` vs `_moe` no
    longer blocks a pair) but still size-specific, so a 2B model never
    grabs a 0.8B projector. When a model ships **several projector
    precisions** side by side (`…-bf16`, `…-f16`, `…-f32`), all are kept
    as candidates and a **dropdown** in the Launch options lets you switch
    between them. The auto pick prefers the **highest precision**
    (f32 > f16 > bf16) on an otherwise-equal name match; your manual
    choice is remembered per model.
  - `*-assistant-*.gguf` / `*-draft-*.gguf` / `mtp-*.gguf` / `dspark-*.gguf`
    → speculative decoding (smallest matching sibling wins). A leading `mtp-`
    explicitly marks an external draft head even when newer Qwen-based heads
    are several GiB; large infix `…-MTP-…` target models remain normal runnable
    models. EAGLE-3, DFlash, and b10329 DSpark sidecars are also classified from
    GGUF architecture/tensor metadata and receive their required `--spec-type`.
  - **LoRA adapters (`*-lora*.gguf`, `lora/` / `loras/` / `adapter/` / `adapters/`)**
    → detected automatically from GGUF adapter headers (`general.type=adapter` /
    `adapter.type=lora` / `*.lora_a` tensors, including 3D MoE experts and
    Hadamard-rotated GSQ-RCO quants), excluded from the standalone model list,
    and filtered by architecture/base-model compatibility. Configure one or more
    adapters per model via the GUI `LoRA:` selector (with `--lora-init-without-apply`
    preloading and Windows-safe `--lora` + post-start `POST /lora-adapters`
    scaling) and live-toggle/scale them at runtime without reloading the base
    model via **⚡ LoRAs…**, the Control API (`GET/POST /api/v1/lora-adapters`),
    or Pi (`/autotuner lora`).
- **Themes and appearance editor** — choose built-in System, Dark, Dark Gray, Light, High Contrast, or the pink-accented Midnight Rose theme in **⚙ Settings**, or copy one in the in-app color/font editor and save it as a safe JSON user theme. See the complete [theme guide](docs/themes.md).
- **Favorite models stay at the top** — click the star left of a model name
  to mark it. Active and inactive star colors follow the selected theme, and
  the choice is persisted across AutoTuner restarts.
- **Persistent folder tree** — folders and the Favorites section start open,
  but every branch you manually open or close keeps that exact state when you
  switch list/folder views and after restarting AutoTuner.
- **Capability badges in the model list** — symbols make it obvious
  what each model can do at a glance:
  - 👁 vision (mmproj projector paired)
  - ⚡ draft  (assistant sibling for speculative decoding)
  - 🧠 thinking (chat template emits `<think>` / `reasoning_content`)
  - 🛠 tool-use (chat template advertises `tool_calls` / `function_call`)
  - 📄 OCR/document parsing (known OCR architecture/name)

  Detection reads the GGUF chat template directly — no name-based
  guessing — so `Qwen3-Coder` (no thinking) and `Qwen3-Embedding`
  (neither thinking nor tools) are correctly excluded.
- **Model actions on right-click** — choose **GGUF-Ordner öffnen** to open the
  containing directory, or use **Expert Settings kopieren/einfügen** to transfer
  the active performance mode's complete Expert snapshot to another model. The
  internal clipboard retains the source mode (`safe`, `balanced`, `throughput`,
  or `low_vram`) so settings cannot silently land in a different mode.
- **Reads GGUF metadata** — pulls `n_layers` and `context_length`
  straight from the file so partial GPU offload (`-ngl`) is exact.
- **Author-recommended samplers from GGUF metadata** — many models embed
  their recommended sampler defaults in `general.sampling.*`
  (e.g. Qwen3.5/3.6 ship `temp 1.0 / top_k 20 / top_p 0.95`). The tuner
  now reads these and uses them to fill any sampling value a matched YAML
  profile leaves unspecified. Priority per field is: a **matched family
  profile's explicit value** wins first (these are hand-tuned), then the
  **GGUF recommendation**, then the generic default. The practical effect:
  a model with **no tailored profile** (so it would otherwise fall back to
  the generic `temp 0.7 / top_k 40`) now runs on its intended samplers —
  a frequent cause of repetition loops and broken tool-calls on models
  tuned for a low `top_k` with a non-zero `min_p`.
- **Six setting profiles per model and performance mode** — switch between
  untouched **Auto**, benchmarked **Perform**, and four renameable **Custom**
  profiles. Editing Auto/Perform forks safely into a free Custom slot, and each
  non-Auto slot stores independent variants per drafter/MTP head.
- **Measured performance suite** — click **🚀 Performance test** to run
  **Quick** (≤3.125% ctx / 16k prompt / 128 decode), **Standard** (12.5% / 64k
  prompt), or **Custom** (0.01–100% uncapped) benchmarks using isolated
  `llama-server` runs, `/tokenize`-calibrated prompts, and atomic checkpoints
  with graceful **Stop after Model / Mode** boundaries. Results are cached by
  exact binary, backend, devices, and placement; Settings → **Performance
  profiles** exports/imports the portable profile bank. AutoTuner never changes
  clocks, voltage, fan curves, or power limits.
- **Graphical performance report + public benchmark page** — **📊 Performance
  report** writes a self-contained HTML dashboard under `~/.autotuner/reports`.
  `python scripts/publish_benchmarks.py` exports a path-redacted static snapshot to
  `benchmark-site/` for the
  [public GitHub Pages dashboard](https://dawasteh.github.io/Auto-Tuner/)
  ([guide](docs/benchmark-pages.md)).
- **Fast startup and cached metadata** — GGUF headers are scanned in parallel
  with hardware probing and cached under `~/.autotuner/cache` by path/size/mtime.
- **Diagnostics & debug mode** — **🔍 Diagnose** shows KV/MoE/hybrid analysis
  and can generate a redacted support report or full Markdown GGUF inventory in
  `~/.autotuner/reports`. Settings offers an opt-in **Debug mode** without
  enabling server prompt logging.
- **Multi-server with GPU load-balancing** — launch several models concurrently
  on sequential free ports (`1234`, `1235`, `1236`, …). Additional models
  re-read live VRAM, steer onto the emptier card, and refuse with a clear
  message if no GPU has room.
- **Host-memory prompt caching (`--cache-ram`)** — auto-enabled with a 2048 MiB
  default cap (editable in GUI or `--cache-ram-mib`), including vision caching
  on `b10045+` builds.
- **Sticky GUI choices, layout, font & single instance** — per-model mmproj,
  draft/MTP, thinking, n-gram, prompt-cache, target, Expert overrides, window
  geometry, splitter positions, fork parent folder, and global font size
  persist in `~/.autotuner/autotuner_settings.json`. Settings also controls
  per-user login autostart, optional *Start minimized after login*, and
  *Hide on close* to the tray. A second launch raises the existing instance
  instead of opening a duplicate (`AUTOTUNER_ALLOW_MULTIPLE_INSTANCES=1`
  disables the guard).
- **Reasoning controls** — per-model Effort (`auto` / `off` / `minimal` / `low`
  / `medium` / `high` / `extra_high`), Think-budget (`--reasoning-budget`), and
  optional `--reasoning-preserve` live in the Expert panel.

### Vision control

You can disable vision (mmproj) support in two ways:

1. **Command-line flag**:

   ```bash
   python auto_tuner.py --model "Qwen3.6" --novision
   ```

2. **GUI checkbox** in *Launch options*. A second checkbox can keep an
   active projector in system RAM (`--no-mmproj-offload`); the memory preview
   then moves its footprint from VRAM to RAM. When the model ships several
   projector precisions (`…-bf16` / `…-f16` / `…-f32`), an **mmproj
   dropdown** appears above the checkboxes so you can pick which one to
   load. The chosen projector is remembered per model in
   `autotuner_settings.json` under `mmproj_selection`. The auto pick
   defaults to the highest precision available.

> **Note on prompt caching + vision:** llama.cpp **b10045+** can cache
> multimodal prompts. AutoTuner enables it on those builds; older or
> unprobeable binaries safely fall back to `--cache-ram 0` while Vision is
> active. This was runtime-verified on b10058 with a repeated Gemma 4 image
> request (`cached_tokens`: 0 → 279).

### OCR documents

The shared GUI/TUI presets use the publishers' task prompts: GLM-OCR
`Text Recognition:`, PaddleOCR-VL `OCR:`, and dots.ocr
`Extract the text content from this image.` You can still override the prompt.

Select an OCR model with its matching mmproj (for example
`Unlimited-OCR-BF16.gguf` + `mmproj-Unlimited-OCR-F16.gguf`). In the Qt GUI,
click **📄 OCR…** or double-click the OCR model. Choose one or more files/folders,
an output folder, PDF page range, DPI, output format, and token budget. The GUI
converts/prepares documents first, loads the model, verifies the server's model
alias, shows page progress, and optionally releases the server/VRAM afterward.

Terminal equivalent:

```bash
python auto_tuner.py \
  --model "Unlimited-OCR" \
  --ocr-input document.pdf \
  --ocr-input scans/ \
  --ocr-output ocr-results \
  --ocr-pages 1-5 \
  --ocr-dpi 220 \
  --ocr-max-tokens 4096 \
  --non-interactive --yes
```

PDF rendering requires PyMuPDF and image normalization requires Pillow (both are
installed by `requirements.txt`). Word/Office/OpenDocument input additionally
requires a local LibreOffice installation; without it AutoTuner gives a clear
error and leaves the source untouched. Unlimited-OCR uses its verified
`document parsing.` prompt, compatible F16 KV with Flash Attention off,
deterministic sampling, and requires llama.cpp b10287+. **There is no CMake/build flag for `max_tiles=32`.** The value
comes from the projector GGUF metadata. For the full 32-tile Unlimited-OCR
path, the mmproj must contain `clip.vision.preproc_max_tiles=32`; AutoTuner
warns when an older projector would silently fall back to 9 tiles. Reconvert
Unlimited-OCR's mmproj with a current `convert_hf_to_gguf.py --mmproj` (the
current converter writes 32 automatically), or download a newly converted
projector. Rebuilding `llama-server` cannot repair an old mmproj.

AutoTuner's OCR workflow uses the persistent OpenAI-compatible HTTP server, not
`llama-mtmd-cli`. Therefore a llama.cpp directory is shown in the fork picker
only after it contains `build/bin/Release/llama-server.exe` (or the native
Linux/macOS binary). DeepSeek-OCR v1/v2 (`PROJECTOR_TYPE_DEEPSEEKOCR` /
`PROJECTOR_TYPE_DEEPSEEKOCR2`, PR #17400) has been merged into mainline
llama.cpp since July 2026, so all OCR models (DeepSeek-OCR, Unlimited-OCR,
GLM-OCR, PaddleOCR-VL, dots.ocr) run directly on the standard mainline recipes
(`llama_prerelease_vulkan_build.ps1` / `llama_prerelease_hip_build.ps1` or
`llama_stable_*`). The legacy PR #17400 `ocr_*` scripts were retired in v5.7.5.

## Installation

```bash
git clone https://github.com/DaWasteh/Auto-Tuner.git
cd "Auto-Tuner"
pip install -r requirements.txt
```

You also need a working `llama-server` binary. The tuner automatically discovers binaries in common local setups (like `C:\LAB\ai-local\`), or you can specify one via `--server`.

## Update (GUI-Button oder Terminal)

In der Qt-GUI gibt es oben in der Toolbar den Button **⬆ Update**. Die laufende
Version steht im Fenstertitel sowie in den Update-Dialogen und -Meldungen. In einem
Source-Start prüft er den Git-Branch beziehungsweise das GitHub-Source-ZIP, nicht
Release-Assets. In einem echten `git clone` nutzt
er `git pull --ff-only`; in einem heruntergeladenen ZIP/Release-Ordner ohne
`.git` lädt er automatisch das aktuelle GitHub-Source-ZIP herunter und spielt
es über die bestehende Installation. Bei geänderter `requirements.txt` führt
er automatisch `pip install -r requirements.txt` aus. Vor dem Update wird
`autotuner_settings.json` gesichert und danach wiederhergestellt — deine
lokalen Pfade, Ports, Overrides und UI-Einstellungen werden also nicht
überschrieben (auch bei älteren Klonen, in denen die Datei noch versehentlich
von Git getrackt wird). Nach einem erfolgreichen Update AutoTuner neu starten.

Danke für die Update-Button-Idee an [nextscript](https://github.com/nextscript).

Wenn du AutoTuner per `git clone` installiert hast, kannst du neue Versionen
weiterhin über das Terminal holen. Deine persönlichen Einstellungen bleiben
auch dabei erhalten: Python-Start und kompilierte App verwenden gemeinsam
`~/.autotuner/autotuner_settings.json`.

**1. In den App-Ordner wechseln** (dorthin, wo du geklont hast):

```bash
cd "H:/GitHub/Auto Tuner"
```

**2. Aktuelle Änderungen herunterladen:**

```bash
git pull
```
Falls du lokal an den Python-Dateien herumgepfuscht hast und `git pull`
mit einem Konflikt abbricht, kannst du deine lokalen Änderungen
verwerfen und den Upstream-Stand übernehmen:

```bash
git stash            # lokale Änderungen kurz beiseite legen
git pull
git stash drop       # beiseite gelegte Änderungen verwerfen
# oder: git stash pop  → Änderungen wiederherstellen (evtl. Konflikte lösen)
```

> ⚠️ In aktuellen Klonen ist `autotuner_settings.json` gitignored; `git stash`
> berührt sie dann nicht. Wenn dein alter Klon die Datei noch als geändert
> anzeigt, nutze bevorzugt den **⬆ Update**-Button — er sichert und restored
> die Datei explizit.

**3. Abhängigkeiten aktualisieren** (nur nötig, wenn sich `requirements.txt`
geändert hat — schadet aber nie):

```bash
pip install -r requirements.txt
```
Falls du eine virtuelle Umgebung nutzt, aktiviere sie vorher. Projekt-Konvention:
Windows nutzt `.venv`, Ubuntu/Linux nutzt `.venv_linux`.

```bash
# Ubuntu/Linux
python3 -m venv .venv_linux
.venv_linux/bin/python -m pip install -r requirements.txt
source .venv_linux/bin/activate
```

```bat
REM Windows
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**4. App starten** — danach einfach wie gewohnt:

```bash
python qt_launcher.py        # GUI
# oder
python auto_tuner.py         # Terminal
```

**Kurzform** (wenn sich nichts an den Abhängigkeiten geändert hat):

```bash
git pull && python qt_launcher.py
```

## Compiled build (.exe / Linux binary)

Für Einsteiger gibt es kompilierte **noconsole**-Versionen ohne separate
Python-Installation: **Windows 10/11 x64** (`.exe`), **Linux x64** und
**macOS Apple Silicon arm64**. Der Linux-Build wird bei jedem Release
automatisiert auf **Ubuntu, Fedora, Arch Linux, Linux Mint, CachyOS, Kali
Linux und Debian** gestartet; Windows und macOS erhalten zusätzlich einen
nativen Frozen-Binary-Smoke-Test. Alle drei Builds verwenden denselben
**⬆ Update**-Button.

Der macOS-Build ist derzeit nicht mit einer kostenpflichtigen Apple Developer
ID signiert/notarisiert. Gatekeeper kann deshalb beim ersten Start warnen:
App im Finder mit **Rechtsklick → Öffnen** starten und die Rückfrage bestätigen;
falls nötig unter **Systemeinstellungen → Datenschutz & Sicherheit → Dennoch
öffnen** freigeben. Nur das Asset aus dem offiziellen AutoTuner-GitHub-Release
verwenden. Intel-Macs und ARM-Linux sind derzeit Source-Installationen, keine
bereitgestellten Frozen-Assets.

### Bauen

PyInstaller kann nicht cross-kompilieren — die `.exe` wird **auf Windows**,
der Linux-Binary **auf Linux** und der macOS-Build **auf macOS** erzeugt. Alle
landen als Assets im selben GitHub-Release. GitHub Actions prüft den Quellcode
zusätzlich in nativen Containern der oben genannten Linux-Distributionen.

```bash
# einmalig im Build-Environment:
python -m pip install pyinstaller
python -m pip install -r requirements.txt

# dann das jeweilige Binary bauen:
python build_exe.py
# → Windows: dist/AutoTuner.exe   |   Linux: dist/AutoTuner-Linux
```

`build_exe.py` bündelt `settings/*.yaml` und das App-Icon aus `assets/` als
read-only Daten mit; unter Windows wird `assets/AutoTuner.ico` zusätzlich in
die `.exe` eingebettet. Python- und Frozen-Starts teilen Einstellungen,
Benchmarkdaten, Themes, Reports und Logs unter `~/.autotuner` (Windows z. B.
`C:\Users\Name\.autotuner`). Beim ersten v5.2.8-Start werden ältere Dateien
aus Source- und EXE-Ordnern zusammengeführt und unverändert gesichert.

### Release / Auto-Update

1. `autotuner_version.py` → `VERSION` hochzählen (z. B. `"1.1.0"`).
2. Commit + Tag **`v1.1.0`** (das Tag-Format `v<VERSION>` ist Pflicht — der
   Updater streift das führende `v` vor dem Vergleich).
3. Der Release-Workflow erstellt die drei ZIP-Assets für Windows, Linux und
   macOS. Veröffentlicht wird erst, nachdem das Linux-Binary die Smoke-Tests
   auf allen unterstützten Distributionen bestanden hat.
4. Der Update-Button in der kompilierten Version holt sich automatisch das
   zum laufenden OS passende Asset, lädt es herunter und tauscht das Binary
   über einen Swap-Shim nach Neustart aus (Windows sperrt die laufende `.exe`,
   deshalb der Shim; auf Linux geht das direkte `mv` über das laufende ELF).

> Source-Installationen (Entwickler) nutzen weiterhin den git/ZIP-Updater; die
> kompilierte Version wählt automatisch den Binary-Swap-Pfad (`sys.frozen`).

## Usage

Point it at a folder of `*.gguf` models — it will recurse:

```bash
python auto_tuner.py --models-path /path/to/models
```

Or set the environment variable once:

```bash
export AUTOTUNER_MODELS=/path/to/models     # Linux / macOS
setx  AUTOTUNER_MODELS  D:\models           # Windows
python auto_tuner.py
```

Pick a model from the menu. Once it's running, point your client at:

```
http://127.0.0.1:1234
```

Works with the built-in **llama.cpp Web UI**, **VS Code** extensions
like Continue / Cline, **Open WebUI**, or any OpenAI-API client.

### Terminal TUI

```bash
python auto_tuner.py
```

The dependency-free terminal interface is designed for enthusiasts who prefer a
fast keyboard workflow. It shows the shared **AutoTuner version**, responsive
model cards, capability badges, the active performance target/GPU pin, and a
compact memory/config summary. ANSI color is used only in compatible TTYs;
logs, pipes, and `--plain` automatically use an ASCII-only, ANSI-free view.

For repeatable scripts, use an unambiguous model with `--non-interactive` (or
`--dry-run` / `--yes`). These paths do not read prompts: available vision,
draft, thinking, and n-gram features use their normal defaults. n-gram is on by
default for every model; use `--no-ngram` to disable it (`--ngram` remains a
compatible explicit-on spelling). The terminal UI shares the launch engine, but the GUI
remains the place for persisted per-model Expert controls; advanced
llama-server options can still be passed after `--`. OCR models expose the same
shared document pipeline through `--ocr-input` / `--ocr-output`; the job-owned
server is stopped automatically when processing finishes.

### Qt GUI

```bash
python qt_launcher.py
```

Same engine as the terminal launcher, plus a few quality-of-life bits
that only make sense with persistent state:

- **Compact, persistent secondary toolbar and live languages.** Fonts, Update,
  and Settings now stay under **⋯**, leaving the primary model/runtime row
  wider. The second row remains open until **⋯** is clicked again. Its language
  selector includes English (UK), German, Dutch, Swedish, Japanese, French,
  Greek, Polish, and Russian. Every hover explanation ("In short" / "Technical
  details"), dialog, Expert label, and model-row tooltip follows the selected
  language live. Validated custom JSON packs live under
  `~/.autotuner/languages`, fall back to English for missing strings, and can be
  created from the generated template described in
  [`docs/languages.md`](docs/languages.md).
- **Opt-in local model-control API.** Settings can start a bearer-authenticated,
  loopback-only OpenAI endpoint that lists the live AutoTuner catalogue and
  atomically switches to a requested model with its saved launch settings. It
  stops only the prior API-managed server, waits for `/health`, and preserves
  SSE streaming through the proxy. The dynamic Pi provider is in
  [`integrations/pi/autotuner.ts`](integrations/pi/autotuner.ts); endpoint and
  security details are in [`docs/control-api.md`](docs/control-api.md).
- **OCR dialog and progress.** OCR models show **📄 OCR…**; double-clicking one
  opens the same workflow as the TUI. Inputs are prepared off the GUI thread,
  mutable launch controls are locked until the validated server starts, Cancel
  interrupts LibreOffice/HTTP/model loading, and successful output can be opened
  directly from the completion dialog.
- **Sticky per-model options.** Choose mmproj and draft/MTP directly from
  their dropdowns (`none` disables either feature), then toggle thinking /
  n-gram / prompt-cache as needed. n-gram starts on but can be disabled per
  model. Choices survive model switches and restarts.
- **Expert settings are saved per model *and performance target* (autosave).**
  Auto-cascade pins and full Manual setups are independently persisted for
  `safe`, `balanced`, `throughput`, and `low_vram`; changing the toolbar target
  restores that target's values instead of leaking one winner into every mode.
  Auto-mode saves re-cascade against current hardware. A context proven by the
  isolated real benchmark is stored as an exact Manual profile so a later static
  estimate cannot silently clamp it. **⟲ Reset** resets only the current mode.
  Settings → **Performance profiles** exports/imports these snapshots and their
  measurement evidence without copying unrelated application settings.
- **Run several models at once.** Launch stays enabled while servers are
  running — each new model is placed on the **emptier GPU** and given the
  **next free port** (1234, 1235, 1236, …). Stop a server and its port is
  freed for the next launch. If no card has room, the GUI tells you
  instead of overcommitting a full GPU.
- **GPU pin dropdown (toolbar → *GPU*).** Click-path equivalent of the
  CLI `--gpu` flag: choose **Auto** for the usual free-VRAM-aware
  selection, or pick a card by name to **hard-pin** the next launch to it
  and hide the others. The card list is filled from detected hardware, so
  it shows your actual GPUs (e.g. *R9700*, *9070*) rather than fixed
  labels. Use it to force a second server onto the still-empty card
  instead of letting it pile onto the busy one. The choice is persisted as
  `forced_gpu` in `autotuner_settings.json` and feeds the same
  `compute_config(force_gpu=…)` path as the CLI flag, so the config
  preview updates the instant you change it.
- **Fork picker remembers the parent folder.** Hit *📂 Fork* and
  pick a directory that holds multiple `*_llama.cpp` builds — every
  build appears in the dropdown next time too, not just the last one
  you used. The active build within that container is also restored.
- **Live config preview.** The right pane recomputes
  context / KV / placement whenever you tick a checkbox or change the
  performance target — no need to launch first.
- **Honest load status (`/health` handshake).** After launch the status
  bar shows *Loading model* and only flips to *Ready* once the server's
  `GET /health` returns 200. Big MoE models can take a while to load (or
  fail mid graph-build) — the GUI no longer claims "Running" the instant
  the PID exists. A crash during load is surfaced as *Server exited*.
- **Window geometry + inner layout persistence.** Window size, position,
  maximize-state and toolbar status are saved, **and** the inner pane
  arrangement (model-list vs config width, log-panel height) is restored
  via each splitter's own `saveState()` — not just the outer window.
- **Font persistence.** The global QApplication font size is persisted
  and applied immediately on start (`_change_font`). No more flash of the
  default font size.
- **Reasoning panel (Expert panel).** New section with:
  - Dropdown "Effort": `auto` / `off` / `minimal` / `low` /
      `medium` / `high` / `extra_high`
  - SpinBox "Think budget": `-1` = off, `0` = stop immediately, `N` =
      token budget
  - Checkbox "Preserve reasoning history" → `--reasoning-preserve`
  The values are translated into `--reasoning`, `--reasoning-budget`,
  `--chat-template-kwargs` and `--reasoning-preserve` in
  `cfg.extra_cli_flags`.

### Useful flags

| Flag | Description |
|---|---|
| `--models-path PATH` | Folder to scan (default `./models`, env `AUTOTUNER_MODELS`) |
| `--settings-path PATH` | Folder with YAML profiles (default `./settings`) |
| `--server PATH` | Path to `llama-server` (default looks on `$PATH`, env `LLAMA_SERVER`) |
| `--host HOST` | Bind address (default `127.0.0.1`) |
| `--port N` | Server port (default `1234`). In the GUI this is the **base** port; each additional concurrent server gets the next free one (1235, 1236, …) |
| `--ctx N` | Override the auto-tuned context length |
| `--model SUBSTR` | Skip the menu, pick a model by name substring |
| `--gpu NAME` | Hard-pin the server to a single GPU by name substring (e.g. `--gpu 9070`, `--gpu R9700`). Overrides the persisted `forced_gpu`; omit for free-VRAM-aware auto selection. The GUI exposes the same pin via the toolbar **GPU** dropdown |
| `--ngram` / `--no-ngram` | Explicitly enable / disable default-on n-gram self-speculative decoding |
| `--no-mmproj-offload` | Keep an active vision projector in system RAM instead of VRAM; its size is moved into the RAM budget |
| `--cache-ram-mib MIB` | Bound host prompt caching (`-1` unlimited, `0` disabled); without this flag the saved GUI cache limit is used |
| `--no-prompt-cache` | Disable host-memory prompt caching (`--cache-ram 0`). Caching is auto-on; Vision requires llama.cpp b10045+ and falls back to off on older/unprobeable builds |
| `--ocr-input PATH` | Run OCR for a file or recursively for a folder; repeat for several inputs |
| `--ocr-output DIR` | Parent folder for the timestamped OCR job/results |
| `--ocr-pages RANGE` | PDF/multi-frame page selection such as `1-3,5` (default all) |
| `--ocr-dpi N` | PDF render DPI, safely clamped to 72–600 (default 220) |
| `--ocr-max-tokens N` | Maximum generated tokens per page (default 4096) |
| `--ocr-format {markdown,text}` | Per-page and combined output format |
| `--ocr-keep-rendered` | Keep normalized/rendered PNG pages for inspection |
| `--ocr-keep-grounding` | Preserve OCR bounding-box/grounding markup instead of cleaning it |
| `--dry-run` | Print the command and OCR plan, don't start the server; never opens TUI prompts when used with `--model` |
| `--yes / -y` | Skip the launch confirmation prompt and use non-interactive defaults with `--model` |
| `--non-interactive` | Require `--model` and never read prompts; intended for scripts/CI |
| `--mode {chat,coding}` | Select profile sampling mode (default: saved GUI preference or `chat`) |
| `--plain`, `--no-color` | Use ASCII-only output, or retain Unicode while disabling ANSI color |
| `--debug`, `--debug-category NAME` | Enable all debug output or one of `hardware`, `scanner`, `llama_cpp`, `config` |
| `--force-mlock` | Force the non-mmap locking path when resources/OS permissions allow it (Expert GUI exposes all `--load-mode` choices) |
| `--performance-target {safe,balanced,throughput,low_vram}` | VRAM utilisation preset (`throughput` → Performance, `safe`/`balanced` → Balanced, `low_vram` → Capacity; see below) |
| `--moe-cache-auto` | Automatically size MoE GPU cache (`--moe-cache-mib`) and — when `--moe-cache-host-enable` is set in `low_vram` Capacity mode on NVMe/SSD with a PR #33248 binary — the SSD-backed host cache (`--moe-cache-host-mib`) |
| `--moe-cache-mib MIB` | GPU VRAM cache size in MiB for CPU-resident or disk-backed MoE experts (`b11538+`, `0` = off) |
| `--moe-cache-host-enable` | Opt in to experimental SSD-backed MoE host cache (PR #33248, `--moe-cache-host-mib`); gated on actual binary support |
| `--moe-cache-host-mib MIB` | Host RAM cache size in MiB for SSD-backed MoE experts (PR #33248; implies `--moe-cache-host-enable` and requires `--moe-cache-mib > 0`) |
| `--moe-cache-cpu-share FRAC` | Fraction (`0.0`–`1.0`) of MoE cache misses computed on CPU (`b12191+`) |
| `--experimental-q2-kv` | Opt in to experimental Q2_1 / Q2_0M KV-cache automatic fallback (PR #33243; CPU/Vulkan only, verified binary + 64-aligned heads required) |
| `--cache-type-k TYPE`, `--cache-type-v TYPE` | Override K/V cache quantization independently (e.g. `q8_0`, `q4_0`, `q2_1`) |
| `-- <args...>` | Anything after `--` is forwarded to `llama-server` |

### Performance targets (`--performance-target`)

A single switch that controls how aggressively the AutoTuner reserves
VRAM. It changes both the safety bands and the KV-cache budget that
gets reserved up front during MoE layer placement, so picking the right
tier can move several expert layers between GPU and CPU.

| Tier | KV reservation (MoE / dense) | VRAM safety | When to use |
|---|---|---|---|
| `safe` | 128 k / 64 k tokens | 0.30 GB | Long-context sessions (>64 k), maximum stability |
| `balanced` *(default)* | 64 k / 32 k tokens | 0.25 GB | General use — moderate optimisation that helps everyone |
| `throughput` | 32 k / 16 k tokens | 0.15 GB | Short-context inference (chat, reasoning ≤32 k); pushes more expert layers onto the GPU for higher tokens/s |
| `low_vram` | KV → system RAM | 0.15 GB | **Dedicated low-VRAM / high-RAM boxes** (e.g. 8 GB VRAM, 64 GB RAM). Emits `--no-kv-offload`; attention follows the KV to the CPU. On Apple/iGPU unified memory this changes compute placement but does not increase physical capacity. |

#### Why `low_vram` exists

On a GPU too small to hold both a MoE model's expert weights **and**
its KV cache, the leftover VRAM after expert placement throttles context
to a few thousand tokens — useless for agentic coding, which typically
needs 90–130 k. The other tiers keep the MoE KV cache in VRAM (the
Vulkan backend asserts when MoE KV spills to RAM mid-split), so they
cannot help here. `low_vram` sidesteps the whole problem by telling
llama.cpp to keep the **entire** KV cache in system RAM
(`--no-kv-offload`); the model's 64 GB of RAM becomes the context
budget instead of the ~1 GB of leftover VRAM. Experts still run on the
GPU where they fit (`--n-cpu-moe`), so only attention is paid for in
speed. Opt-in only — `safe`/`balanced`/`throughput` are completely
unaffected.

`low_vram` trades VRAM for **system RAM**; it cannot help a machine that is
short of both. When the estimated KV/compute budget cannot hold even the
2,048-token minimum, every tier now refuses the plan and says why (GUI
preview and launch dialog, control-API launch error, CLI exit code 2)
instead of presenting a 2k context that could not allocate.

#### Small Windows systems: adaptive low-memory Auto

On Windows with **one discrete Vulkan GPU of at most 12 GiB and at most
32 GiB RAM**, a single-file MoE model that does not fit the free VRAM gets a
bounded plan that was validated on a real RX Vega 8 GiB / 16 GiB RAM machine
([issue #6](https://github.com/DaWasteh/Auto-Tuner/issues/6)):

- `--n-cpu-moe` is chosen from the exact per-block expert sizes in the GGUF
  tensor table (the prefix llama.cpp really moves), input embeddings are
  counted in RAM, and a tied output embedding stays on the CPU
  (`-ngl <blocks>`) instead of loading a second copy on the GPU.
- 256/128 batches, `--load-mode none`, `--no-op-offload` and a 0.5 GiB host
  runtime reserve keep Vulkan staging from pushing RAM over the edge.
- Optional features are dropped in order — host prompt cache, then
  drafting, then vision — and the plan with the largest context wins (ties
  keep more features). Every dropped feature is named in the warning,
  preview and launch log; your saved options are not changed.

Everything else — multi-GPU, Linux, larger systems, split GGUFs, UMA — keeps
the existing planner. `scripts/inspect_context_capacity.py` prints a read-only
capacity estimate and `scripts/verify_auto_matrix.py` repeats the reporter's
sequential real-runtime check.

**Resolution priority** (highest wins): explicit CLI flag → GUI dropdown
→ `performance_target:` in the model's YAML profile → `balanced` default.
Unknown values are silently ignored, so a typo in a YAML never breaks
anything.

A profile can declare its preferred tier in YAML:

```yaml
# settings/qwen3_5-3_6.yaml
performance_target: throughput   # MoE — wants every spare GB on the GPU
```

The user choice (CLI / GUI) always wins over the profile recommendation.

### Model loading and memory locking (`--load-mode`)

The Expert panel exposes llama.cpp's complete model-loading strategy: `auto`
(upstream policy; b10364 avoids mmap on iGPUs), `none`, `mmap`, `mlock`,
`mmap+mlock`, and `dio`. Starting with
**b10151**, `mlock` means lock normally-read model memory **without mmap**, while
`mmap+mlock` explicitly combines mapping and locking. AutoTuner emits the
non-deprecated `--load-mode MODE` form and migrates old per-model
`mlock`/`no_mmap` checkbox snapshots automatically. **b10875 removed**
`--mmap`, `--no-mmap`, `--mlock`, `--direct-io`/`-dio` and
`--no-direct-io`/`-ndio` from the parser—not just their warning text.
Old free-form switches are migrated; an explicit dropdown choice remains
binding. Request locking through the dropdown or `--force-mlock`, not Extras:
free-form locking now fails visibly rather than bypassing RAM/OS safety checks.

Since **v5.6.1** a plan that keeps *all* weights on the GPU defaults to
`none` on Windows: with mmap the whole model file stayed in the server's
working set after the upload (16 GiB of RAM in use for a model that lives in
VRAM), while plain reads load slightly faster and leave only the real host
footprint. Hybrid plans, lazy row tables, Linux/macOS and any explicit
dropdown choice keep their previous mode. The memory estimate also lists
llama.cpp's compute buffers (`Compute GPU` / `Compute RAM`); see the
[measurement](docs/v5.6.1-validation.md#memory-estimate-audit).

For giant lazy row tables AutoTuner explicitly uses **`--lazy-mode on`**:
b10867's `auto` can disable lazy loading on devices without mmap support.
`on` preserves the active-row memory plan, potentially at an iGPU performance
cost; it is **not a hard resident-memory limit**. Older saved `auto` Extras
are migrated to this explicit contract. Ordinary model-load mode is separate.

The automatic tuner still enables locking only when available RAM/VRAM and OS
permissions make it safe. Old or unprobeable GPU builds retain the conservative
Vulkan host-buffer crash guard; versioned b10151+ builds allow the Expert
locking choices.

**Automatic behavior:**

| Scenario | Condition | Result |
|---|---|---|
| **GPU backend present** | Any detected GPU; automatic config has no resolved binary yet | Locking stays off conservatively; Expert mode permits it after verifying b10151+ |
| **CPU-only model** | `total_ram > 32 GB` AND `free_ram > model_ram_on_cpu + 8 GB` | non-mmap `mlock` selected when OS permissions allow it; on b10107–b10150 binaries non-mmap locking is unavailable and silently drops to mmap |
| **Insufficient memory** | Safety reserve not met | Locking disabled; runtime/device automatic load policy |

**Force memory locking:**

Use `--force-mlock` to override the automatic decision and always enable
memory locking when the OS permits it:

```bash
python auto_tuner.py --force-mlock
```

This is useful when you know your system has enough memory but the tuner's
conservative thresholds would otherwise skip it.

**Debug output:**

The tuner prints the mlock decision before every launch:

```
  [mlock] decision: model=Qwen3.6-35B-A3B-UD-Q6_K
         full_offload=True  vram=18.5GB  ram=0.0GB
         sys: total_vram=24.0GB  free_vram=5.2GB  total_ram=32.0GB  free_ram=12.1GB
         force_mlock=False  -> mlock=True  no_mmap=True
```

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `AUTOTUNER_MODELS` | `./models` | Where to scan for `*.gguf` files |
| `LLAMA_SERVER` | `llama-server` | Path or name of the server binary |
| `LLAMA_CPP_DIR` | (auto-detected) | Your llama.cpp checkout. If set, the auto-tuner will look for `build/bin/[Release/]llama-server[.exe]` inside it. |
| `AUTOTUNER_DATA_DIR` | `~/.autotuner` | Portable override of the user-data folder (settings, logs, caches). Each data folder also has its own single-instance lock. |
| `AUTOTUNER_ALLOW_MULTIPLE_INSTANCES` | unset | Set to `1` to allow several GUI instances for the same user and data folder (development only). |

### Server binary auto-discovery

The tuner automatically searches for binaries in common local layouts.
If you have a workspace like this, it "Just Works" without any flags:

```
L:\GitHub\
└── Auto Tuner\         ← clone of this repo
L:\LAB\
└── ai-local\
    ├── llama.cpp\      ← standard build
    ├── tq_llama.cpp\   ← Turbo-Quant build
    ├── ik_llama.cpp\   ← Gemma 4 external drafter (fork still needed)
    └── 2b_b10743_vulkan_llama.cpp\   ← PrismML prism fork (Ternary-Bonsai, Ternary-Bonsai 2)
I:\
└── models\             ← your models
```

It looks for `llama-server` inside these directories (including `build/bin/...` subpaths).

#### Quantization Modes

When you start the tuner, you can choose between:

1. **Standard-Quant**: Uses standard `llama.cpp` binaries.
2. **Turbo-Quant**: Uses the `tq_llama.cpp` binary for faster inference.

#### KV precision and TurboQuant options

Since v5.4.3 Auto reserves for symmetric **Q8_0** K/V: the intended balance
of long-context/tool-calling quality and memory, not a step toward F16/BF16.
Spare memory never triggers an unquantised upgrade. If Q8 cannot hold the
requested/native context in the usable **per-slot** budget, Auto falls back
to symmetric Q4 and explains why. Lowering the context or explicitly pinning
Q8 avoids that quality trade-off. A peer GPU may be used to preserve Q8 at the
target context; peers with no usable memory remain excluded.

Explicit K/V pins remain authoritative and their actual precision is included
in placement. Automatic pairs stay symmetric for default CUDA/MLA compatibility.
Flash Attention off (including Grok) and known head dimensions incompatible
with quantisation use F16 as a compatibility exception. Changing Flash Attention
now recomputes KV and memory rather than applying an unsafe late flag overlay.
DiffusionGemma retains its forced-F16 runner contract; mainline diffusion-cli
now receives the planned `-ctk`, `-ctv`, and `-fa` values. Existing manual profiles
are not rewritten. Older measured Q4/F16 winners remain historical evidence but
must be benchmarked again before automatic reuse with the new search policy.

The Expert K/V dropdowns expose the mainline types `f16`, `bf16`, `f8_e4m3`
(b12274+, HIP/CUDA; Vulkan currently lacks FP8 `SET_ROWS`), `q8_0`, `q5_0`,
`q5_1`, `q4_0`, `q4_1`, and `iq4_nl`, plus fork-only `turbo2`, `turbo3`, and
`turbo4`. Selecting a TurboQuant type shows a fork warning; mainline
llama.cpp rejects those types.

`kv_quant_factor()` also understands `tq3_0`, `turbo3_tcq`, and the normal to
Turbo mapping used by compatible terminal/fork flows:

| Label   | Turbo-Quant | Factor (vs F16) |
|---------|-------------|-----------------|
| `q8_0`  | `turbo4`    | ~3.8x           |
| `q5_0`  | `turbo3`    | ~4.3x           |
| `q4_0`  | `turbo3`    | ~4.3x           |

#### Specialized Binary Logic

The tuner intelligently selects the best binary based on your model and settings:

- **Gemma 4 (with or without draft)** $\rightarrow$ uses the selected `llama.cpp` build. Mainline runs the `gemma4-assistant` MTP head (`--spec-type draft-mtp`) and sibling drafters natively since b9190 (PR #23398); only a build too old to advertise `--spec-type` still falls back to a legacy `ik_llama.cpp` tree if one is installed.
- **Integrated MTP (e.g. Qwen3.6-27B-MTP)** $\rightarrow$ uses standard `llama.cpp` (native since b9190+; PR #22673 in mainline since 16 May 2026; no fork needed).
- **Ternary-Bonsai / Ternary-Bonsai 2 / 2.5** $\rightarrow$ mainline llama.cpp
  loads Hadamard-folded weights (`prism.hadamard.*`) since b11556 (PR #29600)
  for `Q1_0`/`Q2_0`/`F16`, adds `qwen4exp` Hadamard support in b13323 (PR
  #34647), and merges `PTQ1_0` ternary group-128 (`ggml_type 143`,
  `file_type 129`, CPU backend) in b13279 (PR #29672). The PrismML prism fork
  (`2b_bNNNN_{vulkan,hip}_llama.cpp`) remains required for `PQ2_0`
  (`ggml_type 142`) and GPU `PTQ1_0` kernels. AutoTuner checks both the
  `prism.hadamard` loader and the matching `PTQ1_0` / `PQ2_0` file-type names
  (and keeps layer split, `-sm layer`, as required by b12779+ PR #33080).
- **Agnes-3.0-Flash Preview, kingjones777 `MTP-ROCmFP4` / `ROCmFPX` GGUFs** $\rightarrow$
  need the ROCmFPX fork (`github.com/ROCmFPX/ROCmFPX`). Their weights use
  reserved ggml types 100–111 (`Q4_0_ROCMFP4` = 100, `Q8_0_ROCMFPX` = 103),
  which mainline llama.cpp (still b12811) rejects as
  `invalid ggml type 100. should be in [0, 44)`. AutoTuner refuses them before
  launch unless the selected runtime carries the `ROCmFP` loader. Standard
  quants of Agnes load on mainline.
- **EschaLabs W2 GGUFs (e.g. `Escha-Qwen3.8-27B-W2`, `-Q8E`)** $\rightarrow$ need the
  Escha fork (`github.com/Ajay9o9/llama.cpp-escha`, branch `escha-w2-dense` for
  27B, `escha-w2` for 35B-A3B). AutoTuner checks for the `escha_lut` loader and
  pairs the separate MTP head automatically.
- **KRAFTON Raon-1 Mini (`raon1`) vs Nano (`raon1nano`)** $\rightarrow$ Raon-1
  Mini runs on mainline llama.cpp since **b12758** (PR #32176, live-verified on
  b12811; its multi-stream DFlash drafter still requires `target_hidden_size`
  support and stays guarded). Raon-1 Nano (`raon1nano`, upstream PR #32200 open)
  has its own `raon-1-nano.yaml` profile gated on the `raon1nano` marker.
- **SenseTime SenseNova-Loop 9B (`sensenova_loop`)** $\rightarrow$ upstream PR
  #32588 is still open on b12811; `sensenova-loop.yaml` gates on the
  `sensenova_loop` runtime marker so mainline is refused pre-launch and a PR
  build or future mainline merge unlocks automatically.
- **Turbo-Quant Mode** $\rightarrow$ uses `tq_llama.cpp`.

Example — run Devstral, override context, and pass an extra flag
(`--metrics` is enabled by default, so this just shows pass-through):

```bash
python auto_tuner.py --model Devstral --ctx 131072 -y -- --verbose
```

## Adding profiles for new models

Drop a new YAML file into `settings/`. The filename doesn't matter;
the `patterns:` list does. The longest pattern that appears as a
substring of the model filename wins.

```yaml
# settings/my-model.yaml
display_name: "My Model"
patterns:
  - my-model
  - my-model-base

max_context: 131072
recommended_kv_quant: q8_0

sampling:
  temperature: 0.7
  top_k: 40
  top_p: 0.9
  min_p: 0.05
  repeat_penalty: 1.05

# Optional:
chat_template: chatml
extra_args:
  - --no-context-shift
notes: >
  Anything you want to remind yourself about this model.
```

`recommended_kv_quant` is retained for profile compatibility/documentation;
from v5.4.3 normal Auto mode deliberately prefers Q8_0. Manual Expert
K/V selections are the supported way to override that global default.

Profiles with empty `patterns:` become the fallback when nothing else
matches. See `settings/_default.yaml`.

**Profiles currently bundled** (arch string read from GGUF metadata):

| Profile file | Models | llama.cpp arch |
|--------------|--------|----------------|
| `gemma-3.yaml` / `gemma-3n.yaml` | Gemma 3 1B/4B/12B/27B and Gemma 3n E2B/E4B, with their separate 128k/32k limits | `gemma3` / `gemma3n` |
| `gemma-4.yaml` | Gemma 4 E2B/E4B/**12B**/26B-A4B/31B | `gemma4` |
| `llama-3.yaml` / `llama-4.yaml` | Llama 3.x plus Llama 4 Scout/Maverick with metadata-capped 10M/1M Instruct limits | `llama` / `llama4` |
| `mistral-small-3.yaml` | Mistral Small 3.1/3.2 24B text + vision, 128k | `mistral3` |
| `ornith-1_5.yaml` | Ornith 1.5 9B/35B-A3B agentic coding (filename-gated) | `qwen35` / `qwen35moe` |
| `paddleocr-vl.yaml` | PaddleOCR-VL 0.9B deterministic element recognition | `paddleocr` |
| `glm-ocr.yaml` | Z.ai GLM-OCR 0.9B, deterministic, no repetition penalty | filename only (`glm4`) |
| `dots-ocr.yaml` | rednote-hilab dots.ocr 1.7B, reference-parser sampling (temp 0.1), 32K | filename only (`qwen2`) |
| `qwen3_8.yaml` | Qwen3.8-27B VLM + Qwen3.8-2.4T-A95B text MoE | `qwen35` / `qwen35moe` |
| `nex-n2_5-mini.yaml` | Nex-AGI Nex-N2.5-mini, 256K, own sampling and Nex template | `qwen35moe` (filename-gated) |
| `maple.yaml` | DeepGrove Maple-Preview 20B-A1B ternary reasoning MoE (TQ1_0/TQ2_0), 131k, b10964+ | `maple` |
| `dfm-mimir.yaml` | DFM Mimir 1B Danish/English HRM-Text (two 16-layer stacks, 128 KV slots per token), 4k, b11003+ | `hrm_text` |
| `agnes-3_0-flash.yaml` | Agnes-3.0-Flash Preview 33B hybrid multimodal reasoning (folded `qwen35` GGUFs load on mainline; kingjones777's MTP-ROCmFP4 / ROCmFPX files need the ROCmFPX fork), 256k, in-file MTP | `qwen35` (filename-gated) |
| `qwen3_8_flash_next.yaml` | Qwen3.8 Flash Next, PLE + QSA hybrid MoE (b10737+ correctness gate) | `qwen4exp` |
| `nemotron-3_5.yaml` | NVIDIA Nemotron 3.5 Lightning 30B-A3B + MTP/DSpark | `nemotron_h` |
| `nemotron-3_5-super-vl.yaml` | NVIDIA Nemotron 3.5 Super VL 120B-A12B, image/video (`nemotron_omni` mmproj), separate MTP head, 1M context; b11668+ | `nemotron_h_moe` (filename) |
| `nemotron-3_5-bolt.yaml` | NVIDIA Nemotron 3.5 Bolt 74B-A9B (per-layer expert counts), image input, LiLiCorr drafter listed but not preselected (costs 90 % of the context on 48 GB); b11668+ | `nemotron_h_moe` (filename) |
| `nanbeige-4_2.yaml` | Nanbeige 4.2 3B, 256k agent/reasoning model | `nanbeige` |
| `nanbeige-4_3.yaml` | Nanbeige 4.3 3B looped (`num_loops=2`, 22 phys → 44 logical KV layers), 524k native context, temp 0.6 chat / 1.0 coding | `nanbeige` (filename-gated) |
| `mellum.yaml` | JetBrains Mellum 2 / 2.1-12B-A2.5B (Base/Instruct/Thinking + MTP b11695+), MoE | `mellum` |
| `exaone-4_5.yaml` | LG EXAONE 4.5 33B VLM (dense, non-commercial license) | `exaone4` |
| `step35.yaml` | StepFun Step 3.5 Flash + Step 3.7-Flash (MoE ~196–198B/11B, MTP-3) | `step35` |
| `granite-4_2.yaml` | IBM Granite 4.2 3B/8B/30B dense reasoning + tools | `granite` (filename-gated) |
| `granite-embedding-r2.yaml` | IBM Granite Embedding Multilingual R2 97m/311m (**embedding**, not chat) | `modern-bert` |
| `embeddinggemma-2.yaml` | Google EmbeddingGemma 2 (**embedding**, not chat; 8K, one physical batch), b11452+ | `gemma-embedding2` |
| `decision-systemone.yaml` | TypeSafe decision models OpenJev / lev / Laya / Julia-1 / Kev / Nimble / Perplexity pplx-decider / LiquidAI d1-3B, d1-2B, d1-omni-600M and d1-omni-2B / vLLM Decision 2 and D3 / H2O-Lightning-4B / MiniCPM-OCR-Jev (**`/v1/systemone` only**, b11364+; per-type floors b11447 … b11945 from `<arch>.decision.type`; no prompt cache) | `vllm-decision2`; otherwise filename; `<arch>.decision.type` drives batch/context and build floor |
| `clef.yaml` | Cloudflare Clef / Clef-Flash joint decision model (**`/v1/systemone` only**, b11371+; images b11418+ with a 2026-10-05+ GGUF) | `clef` |
| `llm-jp-4_1.yaml` | NII LLM-jp-4.1 thinking 8B / 33B / 32B-A3B (`llm-jp-harmony-v1` parser b11320+, 64K; 33B Q4_K_M live-verified on b13581) | filename only; generic `llama` |
| `edama-petit.yaml` | Third Intelligence Edama Petit 0.1 31B-A3B (Japanese/English hybrid Mamba-2/MoE/GQA, 64K recommended / 262K ceiling, `clean_spaces=false` b11814+, live-verified on b13581) | filename only (`nemotron_h_moe`) |
| `muse-glimmer.yaml` | Meta Muse Glimmer 30B + optional vision/DFlash; b11100+ recommended for tool calls, b11249+ for `json_schema` output | `muse-glimmer` |
| `mimo-v2_6.yaml` | MiMo-V2.6 Flash/Pro RL, 1M ceiling, official 1.0/0.95 sampling, b11102+; separate `--mtp` heads b11195+ | `mimo2` (filename-gated; no local weights tested) |
| `mimo-v2_6-distill.yaml` | Xiaomi MiMo-V2.6-Distill-Qwen-9B (Qwen3.5-9B SFT, not the MoE): official 0.6/20/0.95 sampling, 262k, thinking + Qwen3-Coder XML tools, vision via Qwen3.5 mmproj | `qwen35` (filename-gated; tested locally) |
| `fastcontext-1_0-4b.yaml` | Microsoft FastContext 1.0 4B SFT/RL repository explorer, 262k, GGUF sampling defaults | `qwen3` (filename-gated) |
| `xing-4_0.yaml` | Xing 4.0 29B-A4B (MLA + mHC MoE), embedded MTP head with one draft token and p-min 0 (measured +10–20 %); mainline b12156+ | `xing4_0` |
| `voxcpm2.yaml` | VoxCPM2 BaseLM: **Voice Lab TTS component, ordinary chat launch blocked** | `minicpm4` (filename-gated, not an architecture-wide block) |
| `minimax-m3.yaml` | MiniMax-M3 / M3.1 multimodal MSA MoE (M3.1 b12432+) | `minimax-m3` |
| `glm-5.yaml` | GLM-5/5.1 | `glm5` |
| `glm-5_2.yaml` | GLM-5.2 + GLM-5.3 (non-Flash), 1M + IndexShare/MTP | `glm-dsa` |
| `glm-5_3-cybersecurity.yaml` | dealignai GLM-5.3-CYBERSECURITY-FP8 GGUFs, distinct repetition/template defaults | `glm-dsa` (filename-gated) |
| `glm-5_3_flash.yaml` | GLM-5.3-Flash, 320B-A18B multimodal KDA/DSA hybrid | `glm5next` / `glm5-next` |
| `hy4-preview.yaml` | Tencent Hy4 Preview, older community GGUF (patch required) | `hyv4` |
| `hy4-mainline.yaml` | Tencent HY4 Preview, official mainline GGUF, b10813+ | `hy_v4` |
| `spark2_5.yaml` | Spark X2.5 1.7B / 4B, 1M native context, b10828+ | `spark2_5` |
| `minicpm5.yaml` / `minicpm5-2b.yaml` | MiniCPM5 1B / 2B (GGUF: 2.6B), distinct official sampling, 128K context | filename only; generic `llama` |
| `minicpm-v-4_7.yaml` | OpenBMB MiniCPM-V 4.7 1B / 35B-A3B, image and video; images need b11551+ (`minicpmv4_7` mmproj); DSpark drafter listed but not preselected | filename (`qwen35` / `qwen35moe`) |
| `k2-horizon.yaml` | IFM K2 Horizon dense 1B–32B and MoVA-36B-A4B, 512K; mainline b11454+ (PR #29535) or the IFM fork, checked by runtime marker | `k2-horizon` |
| `kolibri-1.yaml` | Aleph Alpha Kolibri 1 78B-A3.5B (German/English reasoning): mainline b11709+ (hob-patch GGUFs get `--override-kv` for pre-tokenizer/gating) or the hob-llama.cpp runtime, checked by runtime marker | `kolibri1` |
| `bonsai-2.yaml` | PrismML Ternary-Bonsai 2 2B / 4B / 9B Q2_0 + Hadamard fold: mainline b11556+ or the prism fork | filename (`qwen35`) |
| `laguna-xs-2_1.yaml` | Poolside Laguna XS 2.1 / XS.2 33B-A3B agentic coding; b11598+ (YaRN beta) | filename (`laguna`) |
| `granite-switch-4_1.yaml` | IBM Granite Switch 4.1 adapters | `graniteswitch` |
| `deepseek-v4.yaml` | DeepSeek-V4 Pro / Flash, 1M context | `deepseek4` |
| `deepseek-v4_1.yaml` | DeepSeek-V4.1-Flash 552B CED MoE, image input, 1M; mainline b11870+ (old conversion-only GGUFs refused; plan unmeasured) | `deepseek41` (authoritative over a V4 filename) |
| `shieldstral.yaml` | Shieldstral 1.0 3B safety classifier | Ministral 3-derived |
| `ling-3.yaml` | Ling 3.0 Flash/Tiny (loader b10460; corrected SSM state contract b10749+; dedicated Bailing V3 chat parser b11063+) | `bailingmoe3` |
| `ling-3_0-vl.yaml` | Ling-3.0-flash-VL image/video model (ling3vl projector + M-RoPE), b11156+; older builds refused by metadata gate | `bailingmoe3` with `rope.dimension_sections` (filename-gated; no local weights tested) |
| `kimi-linear.yaml` | Kimi Linear 48B-A3B, 1M hybrid KDA/MLA (corrected SSM state contract b10749+) | `kimi-linear` |
| `kimi-k3.yaml` | Kimi-K3 text path (loader b10448; corrected SSM state contract b10749+) | `kimi-k3` |
| `kimi-k3_1.yaml` | Kimi K3.1 (Pro) 2.8T-A104B (KDA + gated DSA, 1M); text b12180+, vision b12259+ | `kimi-k31` (authoritative) |
| `lfm3.yaml` | LiquidAI LFM3-1.7B / VL-2B / Audio-2B / Omni-2B, 256K; b11938+ (audio b11941+) | `lfm3` |
| `muse-spark-open.yaml` | Muse Spark Open 816B-A42B text/image/audio latent MoE, 1M; b11671+ | `muse-spark` |
| `mistral-large-4.yaml` | Mistral Large 4 1T-A52B, image input, 1M; b11998+ | `mistral-large4` |
| `clover.yaml` | DiffuSpace Clover-35B-A3B-Preview block-diffusion model in AR mode, 128K; b12060+ | `clover_moe` |
| `ripple.yaml` | Ricursive Ripple-65B Preview dense reasoning/agent model, 1M; b12158+ | `ricursive` |
| `limite.yaml` | paradigma Limite 1B Violetto math reasoning (fixed system prompt); b11988+ | `limite` |
| `flint.yaml` | Recursive Flint 40B-A2.5B coding-agent MoE, 256K; b11803+ | `flint` |
| `minicpm-ocr-1_0.yaml` | OpenBMB MiniCPM-OCR 1.0 document OCR, `--reasoning off`, greedy; b11826+ | filename (`qwen35`) |
| `nemotron-3_5-transcribe.yaml` | NVIDIA Nemotron 3.5 Transcribe 30B-A4B speech-to-text, `--reasoning off`, 64K; b12087+ | filename (`nemotron_h_moe`) |
| `nemotron-embed.yaml` | NVIDIA Nemotron-3 / 3.5-Embed 1B / 8B (**embedding**, not chat); b11833+ | filename |
| `inkling-2.yaml` | Thinking Machines Inkling 2 (b12406+) and looped Inkling 2 Mini (b12600+, 24 phys → 48 cache slots, DSpark b12720+ w/ auto `p_min=0` & `draft_max=3`, DFlash2 b12785+), 1M, vision + DSpark | `inkling2` / `inkling2_loop` (authoritative) |
| `domyn-edge.yaml` | Domyn Edge 4B dense agentic coding/reasoning, 256K recommended (1M native); b12568+ | `domynedge` (authoritative) |
| `zaya1.yaml` | Zyphra Zaya1 8B CCA hybrid MoE, 131K; b12519+ | `zaya1` (authoritative) |
| `minicpm5-moe.yaml` | OpenBMB MiniCPM5 MoE (gated-attention sparse MoE, 524K, DSpark `draft_max=7`, `draft_p_min=0.0`); b12847+ | `minicpm5_moe` (authoritative) |
| `apertus.yaml` | Swiss AI Apertus / Apertus v1.5 (8B/70B dense xIELU, up to 256K); v1.5 b12898+ | `apertus` |
| `raon-1.yaml` | KRAFTON Raon-1 Mini (`raon1`), 262K; mainline b12758+ / `krafton-ai/llama.cpp` (`auto_draft: false`) | `raon1` (authoritative) |
| `raon-1-nano.yaml` | KRAFTON Raon-1 Nano (`raon1nano`), 262K; gated on `raon1nano` marker (PR #32200 open) | `raon1nano` (authoritative) |
| `bonsai-2_5.yaml` | PrismML Ternary-Bonsai 2.5 (`Q2_0`, Hadamard + embedded MTP + vision), 262K; mainline b11556+ | filename (`qwen35`) |
| `sensenova-loop.yaml` | SenseTime SenseNova-Loop 9B looped hybrid VLM + MTP, 524K; gated on `sensenova_loop` marker (PR #32588 open) | `sensenova_loop` (authoritative) |
| `ergo.yaml` | Amazon Ergo 1.1T-A55B MoE (hybrid SWA-512 + NoPE global every 4th layer, 1M); b12938+ | `ergo` (authoritative) |
| `clef-omni.yaml` | Cloudflare Clef-Omni 30B-A3B MoE multimodal decision model (`/v1/systemone`, text + image + audio); b12920+ | `clef-omni` (authoritative) |
| `olala.yaml` | OVHaiLLM Olala v1.0 mini 7A1B Mamba-3 MIMO + TPA MoE, 32K (parser b12935+); gated on `attention.tpa_rank` (PR #33432 open) | `olala` (authoritative) |
| `qwen4.yaml` | Alibaba Qwen4 (`Qwen4-35B-A3B` 40-layer hybrid Gated DeltaNet + QSA MoE with ~20.5B PLE/engram table, embedded `draft-mtp` enabled, cross-quant shared `--ple` engram/n-gram table auto-pairing & GUI override selector, temporary ROCm/HIP `GGML_CUDA_DISABLE_GRAPHS=1` workaround, 1M native context, dense `n_expert=0` ready); b12969+ / v1.1.1 (PR #33626) | filename (`qwen4exp`, `tokenizer.ggml.pre=qwen4`) |
| `ling-3_2.yaml` | InclusionAI Ling 3.2 Flash (560B-A25B), Ling 3.2 Air (127B), Ling 3.1 Flash & LingSante 3.1 Flash (`bailingmoe3` multimodal KDA+MLA MoE, 256K native / 1M YaRN 4x, MTP); b11156+ (PR #29151) | filename (`bailingmoe3`) |
| `ernie-5_5.yaml` | Baidu ERNIE 5.5 Flash (280B-A14B hybrid HCA+MLA-DSA MoE, 1M, ECHO MTP/DSpark); gated on `ernie5_5` marker (PR #33875 open) | `ernie5_5` (authoritative) |
| `medgemma-2.yaml` | Google MedGemma 2 (E4B & 26B-A4B) and CellGemma (E4B) medical/bio Gemma 4 checkpoints (temp 1.0 across chat & coding, `--samplers temperature;top_p;top_k`) | filename (`gemma4`) |
| `bienenelfe.yaml` | Aleph Alpha Bienenelfe 1 / 1.1 (75B-A3.4B DE/EN reasoning MoE, `kolibri1`, 262K native / 1M extrapolated, temp 1.0 / top_p 0.99 / top_k 128); v1.0 b11709+, v1.1 auto-routed to `k11_b*` (PR #32891) with `--parallel 1` | filename (`kolibri1`) |
| `granite-vision-5.yaml` | IBM Granite Vision 5.0 4B & 4.0 3B Vision (SigLIP multimodal document/chart VLM, 128K); b9532+ (PR #23545) | filename (`granite`) |
| `mage-vl.yaml` | Microsoft Mage-VL & Mage-VL-Cowork GUI/video VLM (`magevl` projector, 32K active window); b12192+ (PR #31819 / #34077) | filename (`qwen2` / `magevl`) |
| `unlimited-svg.yaml` | Baidu Unlimited-SVG (3.3B-A0.5B image-to-SVG MoE on `DEEPSEEK2OCR`, F16 KV, FA off, 32K); b10287+ (PRs #33436/#33456) | filename (`deepseek2ocr`) |
| `gigachat-4.yaml` | Sber / ai-sage GigaChat 4 (37B-A4B & 708B-A41B 3:1 GDN+DSA MoE, 1M, recurrent MTP); gated on `gigachat4` marker (PR #32767 open) | `gigachat4` (authoritative) |
| `gigachat-3_5.yaml` | Sber / ai-sage GigaChat 3.5 Ultra/Omni (432B-A28B GDN+MLA MoE); gated on `gigachat35` marker (PR #25342 open) | `gigachat35` (authoritative) |
| `step-5.yaml` | StepFun Step 5 Preview (600B-A27B sparse MoE, 1M); gated on `step5` marker | `step5`, `step5_vl` (authoritative) |
| `granite-docling-v2.yaml` | IBM Granite Docling v2 (2B/500M SigLIP2 document-to-DocLang VLM, 128K, greedy temp 0.0); gated on `granite_docling` marker (#33596/#33607 open) | `granite_docling` (authoritative) |
| `grovemoe.yaml` | InclusionAI GroveMoE (48-layer 128-expert adjugate MoE, 40K); b13065+ (PR #33071) | `grovemoe` (authoritative) |

Per-release notes on individual profiles (why a profile exists, what was
measured, which build it needs) live in
[CHANGELOG.md](CHANGELOG.md#profile-notes).

## How the auto-tuning works

1. **Detect**: total / free RAM, every GPU's total / free VRAM, total
   CPU cores.
2. **Place the model**: full GPU offload if it fits, else partial
   offload using the GGUF's exact `n_layers`, else CPU only.
3. **Compute the KV budget**: use the actual KV placement pool after weights,
   runtime buffers and safety reserves. GPU-only KV cannot borrow host RAM;
   partial offload is bounded by both pools, unified memory is counted once.
4. **Pick KV quant + context**: reserve for Q8 (or the explicit/compatible
   pair), account for every parallel slot, and fall back to Q4 only if Q8
   cannot hold the target. Never auto-upgrade to F16/BF16 for quality alone.
   Explicit Expert pins can choose another K/V type. Round automatic context
   down to a bounded alignment.
5. **Threads / batch**: scale with placement (full GPU offload needs
   fewer CPU threads than CPU-only inference; long context wants
   smaller batches to keep prompt-prefill memory bounded).
6. **Multi-GPU**: a model that fits the largest card alone is pinned to
   it (other GPUs hidden via the visibility env vars, so they stay free
   for gaming/OBS); larger models spread across all GPUs with a
   **priority-weighted** `--tensor-split` (priority × free VRAM), and the
   highest-scoring card becomes `--main-gpu`.
7. **Hand authority to the AutoTuner**: `--fit off` is always emitted so
   llama.cpp's own auto-fit pass never silently re-tunes the values the
   AutoTuner computed and logged. An overcommit fails loudly (OOM) instead
   of being quietly downscaled.

## Project layout

```
auto_tuner/
├── auto_tuner.py        # main entry: terminal menu + glue
├── qt_launcher.py       # Qt GUI (model picker + sticky options + OCR dialog + live flag browser)
├── ocr_workflow.py      # shared GUI/TUI PDF/Office/image OCR pipeline
├── model_benchmark.py   # bounded real-server performance search + scoring
├── performance_report.py # diagram-first local/public HTML report renderer
├── hardware.py          # CPU + multi-vendor GPU + storage-hierarchy detection
├── scanner.py           # GGUF scanner: mmproj/draft pairing, capability detection
├── settings_loader.py   # YAML profile loader and matcher
├── tuner.py             # config calculation + llama-server command builder
├── launcher.py          # subprocess + Ctrl+C handling (Windows + Unix)
├── app_settings.py      # persistent GUI prefs (autotuner_settings.json)
├── startup_manager.py   # Windows/Linux/macOS login autostart integration
├── build_exe.py         # standalone PyInstaller build helper
├── assets/              # icons, themes, and 9 built-in language packs
├── benchmark-site/      # committed static GitHub Pages snapshot
├── building llama.cpp/  # Windows Vulkan/HIP/CUDA and Ubuntu llama.cpp build recipes
├── docs/                # audits, release notes, validation logs, images/, hardware-profiles/
├── formal/              # Lean 4 formal verification suite (82 theorems + differential oracle)
├── scan models/         # standalone GGUF metadata/model scanning scripts & inventories
├── scripts/             # maintenance/diagnostic CLI helpers (merge_mtp_head, publish_benchmarks, ...)
├── settings/            # 169 per-model YAML profiles (_default.yaml, nemochonk.yaml, muse-glimmer-1_5.yaml, qwen4.yaml, ...)
├── tests/               # full pytest + Hypothesis test suite
├── requirements.txt
└── README.md
```

## Building llama.cpp and forks

AutoTuner ships **launch logic**, not a bundled llama.cpp binary. Put your
`llama-server` / fork build in one of the configured build folders (GUI:
**llama Builds**, or `LLAMA_CPP_DIR`) and AutoTuner discovers it. The
repo keeps the build recipes in separate scripts so this README stays short:

| File | Purpose |
|------|---------|
| [`build_all_windows_llama.ps1`](building%20llama.cpp/build_all_windows_llama.ps1) | Freezes the newest stable/pre-release inputs once, then builds every Windows Vulkan/HIP pair below. It never deletes prior builds. |
| [`llama_stable_vulkan_build.ps1`](building%20llama.cpp/llama_stable_vulkan_build.ps1) / [`llama_stable_hip_build.ps1`](building%20llama.cpp/llama_stable_hip_build.ps1) | Stable `X.Y.Z` siblings: `X.Y.Z_vulkan_llama.cpp` and `X.Y.Z_hip_llama.cpp`. |
| [`llama_prerelease_vulkan_build.ps1`](building%20llama.cpp/llama_prerelease_vulkan_build.ps1) / [`llama_prerelease_hip_build.ps1`](building%20llama.cpp/llama_prerelease_hip_build.ps1) | Latest exact `bNNNN` siblings, or truthful `bNNNN_dev_COMMIT_{backend}_llama.cpp` folders with `-Tag master`. |
| [`turboquant_vulkan_llama_build.ps1`](building%20llama.cpp/turboquant_vulkan_llama_build.ps1) / [`turboquant_hip_llama_build.ps1`](building%20llama.cpp/turboquant_hip_llama_build.ps1) | Pinned TurboQuant KV-cache fork (`TheTom/llama-cpp-turboquant`, commit `f7c3638e8`, build `10943`, base `b10298`): `tq_b10943_{backend}_llama.cpp`. |
| [`ternary_bonsai_vulkan_llama_build.ps1`](building%20llama.cpp/ternary_bonsai_vulkan_llama_build.ps1) / [`ternary_bonsai_hip_llama_build.ps1`](building%20llama.cpp/ternary_bonsai_hip_llama_build.ps1) | Pinned PrismML Ternary/Bonsai fork, release tag `prism-b12303-ba8becb` (`ba8becbe8`; Bonsai 2 `PTQ1_0` + `PQ2_0` on Vulkan and HIP; `prism-b10687` remains the profile floor): `2b_b12303_{backend}_llama.cpp`. AutoTuner automatically selects a compatible fork sibling per launch without changing your global dropdown selection. |
| [`rocmfpx_vulkan_llama_build.ps1`](building%20llama.cpp/rocmfpx_vulkan_llama_build.ps1) / [`rocmfpx_hip_llama_build.ps1`](building%20llama.cpp/rocmfpx_hip_llama_build.ps1) | Pinned ROCmFPX fork (`ROCmFPX/ROCmFPX`, `main` commit `120141f1f`, fork build `12501`), the runtime for ROCmFP4 / ROCmFPX weights (ggml types 100–111, e.g. `Agnes-3.0-Flash-Preview` `MTP-ROCmFP4` GGUFs) on Vulkan and RDNA3/4 HIP (`gfx1201`): `fpx_b12501_{backend}_llama.cpp`. Zero downstream patches required (PR `#58` RDNA4 MMQ fallback and PR `#31` Windows prefetch fix are merged upstream). |
| [`diffusion_vulkan_llama_build.ps1`](building%20llama.cpp/diffusion_vulkan_llama_build.ps1) / [`diffusion_hip_llama_build.ps1`](building%20llama.cpp/diffusion_hip_llama_build.ps1) | Pinned DiffusionGemma PR #24427 pair (`dd0cf0445`, `d_b9781_{backend}_llama.cpp`); builds `llama-diffusion-gemma-server`. HIP avoids Vulkan's ~1 GiB single-allocation limit and supports GPU device sampling. |
| [`sensenova_loop_vulkan_llama_build.ps1`](building%20llama.cpp/sensenova_loop_vulkan_llama_build.ps1) / [`sensenova_loop_hip_llama_build.ps1`](building%20llama.cpp/sensenova_loop_hip_llama_build.ps1) | Pinned SenseNova-Loop PR #32588 pair (`b7146929e`, `sn_b12949_{backend}_llama.cpp`) for `sensenova_loop` v2 GGUFs (`hyper_connection.*` canonical keys, incl. embedded `draft-mtp` and vision projector). |
| [`raon1nano_vulkan_llama_build.ps1`](building%20llama.cpp/raon1nano_vulkan_llama_build.ps1) / [`raon1nano_hip_llama_build.ps1`](building%20llama.cpp/raon1nano_hip_llama_build.ps1) | Pinned official KRAFTON fork (`krafton-ai/llama.cpp`, `raon-1-nano` branch, `b66263588`, `rn_b11729_{backend}_llama.cpp`) with full `raon1nano` + embedded MTP (`blk.24`, 520 tensors) and multi-stream DFlash `target_hidden_size` support for `Raon-1 Mini`. HIP applies `patches/krafton-raon1nano-hip-compat.patch` for ROCm 7.2 (`cudaStreamCaptureStatus` aliases + `__ldcg(const float *)`). |
| [`kolibri11_vulkan_llama_build.ps1`](building%20llama.cpp/kolibri11_vulkan_llama_build.ps1) / [`kolibri11_hip_llama_build.ps1`](building%20llama.cpp/kolibri11_hip_llama_build.ps1) | Pinned Kolibri-1.1 / Bienenelfe 1.1 PR #32891 fork (`hirschsn/llama.cpp`, `sh/kolibri-1.1` branch, commit `37cd00f7c`, `k11_b12933_{backend}_llama.cpp`) with `leading_dense_block_count`, lightning indexer, and native `GGML_OP_ROUND_NVFP4`. AutoTuner routes `Bienenelfe 1.1` here automatically and clamps `--parallel 1`. |
| [`diffusion_vulkan_llama_build_ubuntu.sh`](building%20llama.cpp/diffusion_vulkan_llama_build_ubuntu.sh) | Ubuntu DiffusionGemma Vulkan recipe with an explicit `_ubuntu_vulkan_` output. |
| [`windows_llama_build_common.ps1`](building%20llama.cpp/windows_llama_build_common.ps1) | Shared validated Windows implementation; not a standalone recipe. |
| [`setup_llamacpp_cuda.ps1`](building%20llama.cpp/setup_llamacpp_cuda.ps1) | Windows NVIDIA/CUDA one-shot setup helper. |
| [`setup_llamacpp_turboquant_cuda.ps1`](building%20llama.cpp/setup_llamacpp_turboquant_cuda.ps1) | Windows NVIDIA/CUDA TurboQuant setup helper. |

Run a recipe with `pwsh -File <recipe>.ps1`.

Key recipe details (Windows):
- **HIP (ROCm 7.2, `gfx1201`):** uses Ninja + ROCm `clang`/`clang++`
  (`-RocmPath` defaults to `C:\Program Files\AMD\ROCm\7.2`).
  `Select-HipMsvcToolset` automatically probes installed Visual Studio MSVC
  toolsets newest-first so VS 2026 (`14.52+`/`14.53+`, which fails with
  `STL1000` under ROCm 7.2's Clang 21) falls back cleanly to the newest
  compatible STL (e.g. `14.50.x`), and `Get-HipCompatibilityResourceDir`
  applies the workspace-local LLVM PR #201563 `<cmath>` include-order fix.
  OpenSSL-Win64 (`C:\Program Files\OpenSSL-Win64` or `OPENSSL_ROOT_DIR`) is
  passed explicitly so HIP builds include HTTPS support (`-hf`, https MCP).
  `GGML_CUDA_NO_PEER_COPY=ON` prevents silent PCIe multi-GPU token corruption,
  ROCm 7 runtime DLLs and `rocblas`/`hipblaslt` kernel junctions are placed
  beside `llama-server.exe`, and post-build verification runs a two-GPU layer
  split that must decode `HIP MULTI GPU OK` (default oracle
  `I:\models\Microsoft\fastcontext-1.0-4b-rl-q8_0.gguf`, overridable via
  `AUTOTUNER_HIP_VERIFY_MODEL`).
- **Vulkan:** uses Visual Studio x64 + `SPIRV-Headers` + `glslc`. Both
  backends enable AVX2, AVX-VNNI, and BMI2 with AVX-512 off.
- **Llama Chat UI:** recipes detect `ui/apps/chat` + `scripts/ui-assets.cmake`
  (`b12451+`, letting CMake build Llama Chat from source with
  `LLAMA_USE_PREBUILT_UI=OFF`) as well as legacy `tools/ui` and
  `tools/server/webui` layouts.
- **Safety:** mainline clones keep full history for truthful build numbers;
  existing known-good outputs are never overwritten (incomplete trees resume in
  place). Latest stable resolves automatically (currently `v1.1.1` = `b12977`).
  `SPIRV-Headers` caches its installed commit via `.autotuner-spirv-commit`, and
  HIP builds respect `-DLLAMA_OPENSSL=OFF` cleanly.

Ubuntu/Linux users can build upstream llama.cpp directly and point
`LLAMA_CPP_DIR` at the checkout containing `build/bin/llama-server`.

## Server features (audited through llama.cpp b13145)

The **b13145** (`efa8709c5`, `1.1.1-dev`; stable **v1.1.1** = `b12977`)
[audit](docs/llama-b13145-audit.md) covers 68 upstream commits after `b13077`
(**430 option names**, byte-identical `--help` across `b13075`–`b13145`,
verified live on local `b13145` Vulkan & HIP alongside the `k11_b12933`
Kolibri-1.1 PR #32891 fork):

- **CLI changes:** 0 added, 0 removed vs. `b13075` (`b13145` Vulkan & HIP `--help`
  SHA-256 `df01800cd8d1a99e672938ad0570cecf607167fe5f2affebf95a3f6a9e9251e7`).
- **Kolibri-1.1 / Bienenelfe 1.1 custom-fork routing (`v5.7.7`):** `is_kolibri11_model()`
  detects `leading_dense_block_count` / `attention.kv_source_map` /
  `attention.indexer.types`, auto-routes to `k11_b*` builds (PR `#32891`), and
  clamps `--parallel 1` (preventing `GGML_ASSERT(k->ne[3] == 1)`), while keeping
  `Kolibri-1` v1.0 on mainline `b13145`.
- **Nanbeige 4.3 looped KV-cache expansion (`v5.7.7`):** `scanner.metadata_loop_params()`
  expands `nanbeige.num_loops >= 2` (`22 → 44` logical KV layers on `Nanbeige4.3-3B`),
  fixing 2× KV underestimation at 524k context and enabling safe multi-GPU placement.
- **External PLE / engram / n-gram shared table reuse (`v5.7.6`–`v5.7.8`):** `scanner.py`
  detects standalone `per_layer_token_embd.weight` GGUFs (`*-engram-Q8_0.gguf`,
  `*-engram-BF16.gguf`, `*-engram-IQ4_NL.gguf`, `*-ngram-*.gguf`, prefix
  `engram-*.gguf`, or orphan `*-00002-of-00002.gguf` — flat, inside `engram/` /
  `ngram/` / `ple/` subfolders, or in the parent family directory), validates
  exact tensor dimensions (including converter row padding, supporting MTP/non-MTP
  and 3+-part BF16 splits), hides them from the standalone model list, folds their
  exact size into `read_lazy_size_bytes`, and emits `--ple <path>` automatically
  (`llama.cpp b12233+`, PR `#31185`) across all quants of the same model family
  without duplicating the ~21 GB table. A contextual GUI `engram:` dropdown also
  lets users optionally override a lower-precision embedded table (e.g. upgrading
  `Qwen4-35B-A3B-Cyber-IQ4_XS` from `IQ4_NL` to shared `Q8_0`/`BF16`), with
  per-model persistence (live-verified on `b13075`–`b13171` Vulkan & HIP).
- **Temporary Qwen4 ROCm/HIP stability workaround (`v5.7.6`–`v5.8.8`):** automatically sets
  `GGML_CUDA_DISABLE_GRAPHS=1` for official `Qwen4` (`qwen4exp`) launches on ROCm/HIP
  GPU builds (verified through `b13710` to eliminate random `amdhip64_7.dll+0x11897f`
  HIP-graph crashes across `Qwen4-35B-A3B-UD-Q6_K_XL` and `Qwen4-35B-A3B-Cyber-IQ4_XS`;
  not set on Vulkan, CUDA, or CPU).
- **`llama.cpp b13710` audit, heavyweight VRAM/RAM optimization, primary-first Multi-GPU waterfall, Auto `--no-mmproj-offload`, GLM-5.4 & Dory 2.0 profiles (`v5.8.8`):**
  - Audited 106 upstream commits (`b13604` → `b13710`, commit `5090ef288`, `437` CLI flags
    byte-identical across Vulkan and HIP; `+1` `--prompt-hints`, `0` removed), confirmed
    Vulkan FP8 (`f8_e4m3`) KV Flash Attention (`b13636`, PR `#35377`) live, and added
    `settings/glm-5_4.yaml` (`glm-loop`, `b13688+`), `settings/dory-2.yaml` (`dory2`,
    `required_runtime_markers: [dory2]`), and updated `settings/nemochonk.yaml` across all
    9 language packs (**`174` profiles total**).
  - Scanned all multi-shard GGUF headers in `scanner.py` (Schema `10`) for exact per-layer
    MoE/shared byte counts, upgraded multi-GPU spread to a **sequential primary-first
    waterfall** (`32 GB` filled first → `16 GB` → DDR5 RAM), enabled `--moe-cache-fit` +
    `--no-repack` + Windows HIP `GGML_CUDA_REGISTER_HOST=1` host-RAM pinning for Direct-I/O
    Huge-MoEs (plus Windows AMD Vulkan 2-bank `4352 MiB` + static trailing layer hybrid for
    `NemoChonk-Flash-422B` and Windows Vulkan `--load-mode none` for RAM-fitting partial
    MoEs), and generalized Auto `--no-mmproj-offload` whenever VRAM is tight.
  - Live-verified **18 / 18 heavyweight launches** (`9` models `>= 36 GiB` × HIP & Vulkan on
    dual-RDNA4, `0` OOMs, `0` crashes): `DeepSeek-V4.1-Flash` (`279.8G`) **`4.92 tok/s`** HIP
    (`31.7G + 14.8G` VRAM) / **`2.97 tok/s`** Vulkan (`+118%`), `NemoChonk-Flash-422B`
    (`178.9G`) **`2.94 tok/s`** HIP / **`1.67 tok/s`** Vulkan (`19.3 s` boot), `GLM-5.4`
    (`172.3G`) **`1.09 tok/s`** HIP / **`1.13 tok/s`** Vulkan (`+28%`), `NemoChonk-Nano-95B`
    **`79.49 tok/s`** HIP (`+45.0%`, Full GPU + `mmproj` in RAM), and `Nemotron-3.5-Bolt-74B`
    **`50.39 tok/s`** HIP (`30.5G` R9700 + `11.5G` 9070 XT waterfall).
  - See [v5.8.8 audit](docs/llama-b13710-audit.md),
    [v5.8.8 validation](docs/v5.8.8-validation.md), and
    [v5.8.8 release notes](docs/v5.8.8-release-notes.md).
- **`llama.cpp b13604` audit, validated Auto-context capping, Expert snapshot replay fix, full 70-model startup audit & drafter pairing fixes (`v5.8.7`):**
  - Audited 23 upstream commits (`b13581` → `b13604`, commit `eab7ba7ff`, `436` CLI flags
    byte-identical across Vulkan, HIP, and `b13581`), re-verified all open blockers through
    `b13604`, and booted **69 / 69 runnable local models on both HIP and Vulkan (`138 / 138`
    launches, `0` crashes, `0` OOMs)**.
  - Added opt-in `cap_auto_context: true` (`edama-petit.yaml`, `mage-vl.yaml`,
    `nemotron-3-nano-omni.yaml`, `dots-ocr.yaml`, `glm-ocr.yaml`) so Auto mode honors
    validated context limits while allowing manual overrides, fixed Expert Auto snapshot
    replay (`_snapshot_edited_noncascading`) so unedited single-GPU/offload defaults never
    overwrite freshly auto-computed full-GPU batch/thread values, eliminated AutoTuner-triggered
    `llama-server` startup warnings (`--no-cache-idle-slots`, smart `--cache-reuse` gating,
    non-generative spec suppression, `Kev-4B` `batch == ubatch`), and fixed `dflash2` and
    `MiniCPM5-2B ↔ 2.6B` external drafter pairing.
  - Live-verified on `b13604` dual-RDNA4: `edama-petit` (`65k`) **`129.6–130.4 tok/s`**
    Vulkan / **`105.9–106.5 tok/s`** HIP; `Bienenelfe-Mini` **`316.9–319.5 tok/s`** Vulkan /
    **`155.1–155.9 tok/s`** HIP; `Muse-Glimmer-1.5` (`1M` + `DFlash-2` + `mmproj`)
    **`30.7–43.6 tok/s`** Vulkan / **`39.0–40.0 tok/s`** HIP; `Qwen4-35B-A3B`
    **`114.3 tok/s`** Vulkan / **`115.6 tok/s`** HIP (`DFlash2 attn_input`).
  - See [v5.8.7 audit](docs/llama-b13604-audit.md),
    [v5.8.7 validation](docs/v5.8.7-validation.md), and
    [v5.8.7 release notes](docs/v5.8.7-release-notes.md).
- **Japanese LLM settings (`Edama Petit 0.1` & `LLM-jp-4.1`) & refreshed models metadata (`v5.8.6`):**
  - Added **`settings/edama-petit.yaml`** (`Edama Petit 0.1 31B-A3B (Third Intelligence)`,
    `nemotron_h_moe` filename-gated, `b11814+` PR `#30940` `clean_spaces=false`, `65,536`
    recommended context, `throughput` target, official `temp=1.0 / top_k=20 / top_p=0.95`
    sampling & `--jinja`) across all 9 built-in languages (**`172` profiles total**), and
    hardened `settings/llm-jp-4_1.yaml` with underscore/compact `4.1` filename patterns while
    preserving `LLM-jp-4.0` exclusion.
  - Regenerated `scan models/models_metadata.md` (**`169` GGUF headers**) and
    `scan models/modelstree.md` including `edama-petit-0.1-31b-a3b-Q8_0.gguf` and
    `llm-jp-4.1-33b-thinking-Q4_K_M.gguf`.
  - Live-verified both Japanese models on `llama.cpp b13581` dual-RDNA4 (`65,536` ctx, `q8_0` KV):
    `edama-petit-0.1-31b-a3b-Q8_0` **`30.1 tok/s`** HIP / **`15.1 tok/s`** Vulkan (`<think>`
    separation); `llm-jp-4.1-33b-thinking-Q4_K_M` **`26.8 tok/s`** HIP (`439.0 tok/s` prefill) /
    **`25.2 tok/s`** Vulkan (`351.3 tok/s` prefill, `llm-jp-harmony-v1` separation).
  - See [v5.8.6 validation](docs/v5.8.6-validation.md) and
    [v5.8.6 release notes](docs/v5.8.6-release-notes.md).
- **`llama.cpp b13581` compatibility, Quark & Relic-Y2K profiles, GUI Refresh `llama-server` reload & blocker audit (`v5.8.5`):**
  - Verified against local `b13581` (`1.2.0-dev`, commit `50283ac0e`) Vulkan (`MSVC 19.52`) &
    HIP (`ROCm 7.2`, `Clang 21.0.0`, `gfx1201`) binaries (`436` CLI flags, byte-identical
    `--help` across Vulkan and HIP; `+1` added: `--kv-offload-dir` PR `#34174`, `0` removed).
  - Registered `--kv-offload-dir` in `_ARG_FLAGS_WITH_VALUES` and
    `RuntimeCapabilities.supports_kv_offload_dir`, added `settings/quark.yaml` (`b13559+`
    PR `#34041`, exact hybrid SWA-256 + shortconv math) and `settings/relic-y2k.yaml`
    (sharing `aion` `b13433+`, converter `b13553+` PR `#35159`) across all 9 built-in
    languages (`171` profiles total), and re-verified open upstream blockers through `b13581`.
  - Extended the GUI `🔄 Refresh` button to also reload `llama-server` builds (clearing all
    cached capability/version/marker probes, re-discovering builds across configured folders /
    containers / auto-discovery, updating the `Fork:` dropdown, Expert Panel, Control API
    `/api/v1/runtimes`, hardware detection, and live running server status).
  - Live-verified `b13581` Vulkan & HIP on dual-RDNA4: `Bienenelfe-Mini` **`291.0–315.5 tok/s`**
    Vulkan / **`151.8–153.5 tok/s`** HIP, `Muse-Glimmer-1.5` (`1M` ctx + `mmproj` + `DFlash-2`)
    **`39.3–47.9 tok/s`** HIP / **`11.1–13.5 tok/s`** Vulkan, and `Qwen4-35B-A3B` (`131k` +
    `--ple` + `mmproj` + `draft-mtp`) **`95.4–96.0 tok/s`** HIP / **`92.3 tok/s`** Vulkan.
  - See [v5.8.5 audit](docs/llama-b13581-audit.md) and
    [v5.8.5 validation](docs/v5.8.5-validation.md).
- **`llama.cpp b13525` compatibility, Vulkan command-buffer replay & fused MoE verification, NemoChonk `rs_replay` & blocker audit (`v5.8.4`):**
  - Verified against local `b13525` (`1.2.0-dev`, commit `a902b6a89`) Vulkan (`MSVC 19.52`,
    embedded Shaderc) & HIP (`ROCm 7.2`, `Clang 21.0.0`, `gfx1201`) binaries (`435` CLI flags,
    byte-identical `--help` across Vulkan, HIP, and `b13505`; `0` added, `0` removed).
  - Enabled `rs_replay` recurrent-state budgeting for `nemochonk` on `b13518+` (PR `#35206`,
    saving `162.6 MiB`/slot at `draft_max=3`) and re-verified open upstream blockers
    (`graph.cuh`, `ggml-backend.cpp`, `dflash.cpp`, Vulkan FP8 KV `issue #32315`) through `b13525`.
  - Live-verified Vulkan `b13525` command-buffer reuse (`#34011`), fused MoE kernels (`#33745`),
    BF16 activations/dst + `SET_ROWS` (`#34878`), and AMD RDNA scalar FlashAttention (`#34153`):
    `Bienenelfe-Mini` **`304.1–315.1 tok/s`** Vulkan (`+22.3%` vs `b13505`), `NemoChonk-Nano + MTP`
    **`44.9–47.7 tok/s`** HIP (`+55%`) / **`34.95 tok/s`** Vulkan, `Muse-Glimmer-1.5` (`1M` ctx)
    **`25.4–26.4 tok/s`** Vulkan, and `Qwen4-35B-A3B` (`--ple` + `mmproj` + `draft-mtp`)
    **`109.8 tok/s`** Vulkan (`93.1%` MTP acc).
  - See [v5.8.4 audit](docs/llama-b13525-audit.md) and
    [v5.8.4 validation](docs/v5.8.4-validation.md).
- **`llama.cpp b13505` compatibility, NemoChonk, Muse Glimmer 1.5, Bienenelfe-Mini, Matilda Quokka 1 & Fallow remediation (`v5.8.3`):**
  - Verified against local `b13505` (`1.2.0-dev`, commit `918ce9594`) Vulkan & HIP
    binaries (`435` CLI flags, `+2` `--kv-unified-preempt` / `--no-kv-unified-preempt`
    from PR `#33562`, `0` removals), added `RuntimeCapabilities.supports_kv_unified_preempt`,
    and gated `nemochonk` (`b13444+` PR `#35028`; built-in MTP `b13448+` PR `#35052`)
    and `muse-glimmer-1.5` vision/video projector (`b13489+` PR `#35153`).
  - Added `settings/nemochonk.yaml`, `settings/muse-glimmer-1_5.yaml`,
    `settings/bienenelfe-mini.yaml`, and `settings/matilda-quokka.yaml` (fork-marker
    gated), updated `settings/kimi-k3_1.yaml` (`--reasoning-preserve` + `Matilda-K3.1-Pro`),
    reaching `169` profiles across all 9 built-in language packs, with exact NemoChonk
    GDP recurrent-state (`54.19 MiB`/slot) + DSA indexer KV accounting and
    `--spec-draft-n-ubatch 64` for external same-architecture MTP sidecars.
  - Live-verified `Bienenelfe-Mini`, `Muse-Glimmer-1.5` (`1M` ctx + `mmproj` + `DFlash-2`),
    and `NemoChonk-Nano` (`95B-A7B` + Pixtral `mmproj` + external `mtp-Q8_0`) on both
    `b13505` HIP and Vulkan; remediated all Fallow findings in
    `integrations/pi/autotuner.ts` (`80 B` → `90 A`, `0` above threshold).
  - See [v5.8.3 audit](docs/llama-b13505-audit.md) and
    [v5.8.3 validation](docs/v5.8.3-validation.md).
- **`llama.cpp b13435` compatibility, exact DeepSeek-V4.1 CSA2/HCA KV & Direct-I/O Huge-MoE auto-tuning (`v5.8.2`):**
  - Verified against local `b13435` (`1.2.0-dev`, commit `0c93da0d7`) Vulkan & HIP
    binaries (`433` CLI flags, `+1` `--moe-cache-fit` from PR `#34318`, `0` removals),
    added `RuntimeCapabilities.supports_moe_cache_fit`, and added `aion` (`b13433+`,
    PR `#34205`, `settings/aion.yaml`, `165` profiles total across all 9 language packs).
  - Live-verified on real `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS` (`280 GiB` + `mmproj` +
    `dspark`) on 48 GB RAM + dual RDNA4: exact `deepseek41` CSA2/HCA+SWA KV sizing
    (`~0.30 GiB` at `131k`, `~2.41 GiB` at `1M` in `Q8_0`), automatic Direct-I/O
    all-host-expert GPU MoE cache promotion (`--n-cpu-moe <all>` + balanced
    `--moe-cache-mib`, `ctx × ubatch` compute-buffer scaling up to `1M` ctx, Windows
    AMD Vulkan `2 GiB` single-buffer guard), `--spec-draft-n-ubatch 64` for DSpark
    (`5,978 MiB` → `93 MiB`), and split-shard `__ggml_types__` merging for metadata-only
    shard-1 GGUFs.
  - See [v5.8.2 audit](docs/llama-b13435-audit.md) and
    [v5.8.2 validation](docs/v5.8.2-validation.md).
- **`llama.cpp b13414` compatibility, interactive Auto context & auto PLE lazy-load (`v5.8.1`):**
  - Verified against local `b13414` (`1.2.0-dev`, commit `ce8635e3e`) Vulkan & HIP
    binaries (`432` CLI flags, +4 persistent disk prompt-cache flags `-cdisk` /
    `--cache-disk*` from PR `#32303`, 0 removals), live-verified Vulkan runtime
    epilogue codegen (embedded Shaderc, PR `#33412`), unlocked mainline `PTQ1_0`
    (`b13279+` PR `#29672`), gated `qwen4exp` Hadamard (`b13323+`) and `Qwen4`
    DFlash2 `attn_input` (`b13382+`), and added 20 missing model profiles
    (`164` total across all 9 language packs).
  - Auto mode now adapts interactively and monotonically when raising the Context
    slider (trying Q4 KV above 128k before spilling minimum MoE layers to CPU,
    without yanking the slider mid-drag) and automatically switches giant
    PLE/n-gram tables (`per_layer_token_embd`) from resident RAM (`--lazy-mode off`)
    back to on-demand lazy-load (`--lazy-mode on`) whenever RAM or VRAM gets tight.
  - See [v5.8.1 audit](docs/llama-b13414-audit.md),
    [v5.8.1 validation](docs/v5.8.1-validation.md),
    [v5.8.0 validation](docs/v5.8.0-validation.md),
- **Notable upstream backend improvements (`b13077` → `b13145`):** CUDA/HIP
  `loop_ctrl` fusion fix for `Inkling-2-Mini` (`#34098`), BF16 `hc_pre`/`hc_post`
  and CUDA `REPEAT` (`#34062`), DeepSeek-V4.1 prompt processing (`#33578`),
  per-split host weight copy (`#33256`), hyper-connection pre/post fusion (`#34052`),
  `rms_norm_mul_rope` reuse guard (`#34163`), Inkling-2 relative-position bias fusion
  (`#33726`), Vulkan `qwen4exp` `hc_post` fusion (`#33710`) & `topk_moe` (`#33170`),
  HIP GDN prolog fusion (`#34076`), and Jinja `int` filter string parsing (`#33880`).
- **Automatic per-launch fork routing & MTP/DFlash guards (`v5.7.5`–`v5.7.7`):**
  - `_find_compatible_model_server()` automatically picks a compatible sibling
    fork per launch (active backend first, mainline before forks, newest first)
    without mutating the global dropdown — covering `Kolibri-1.1` (`k11_`),
    `ROCmFPX` (`fpx_`), `PrismML` (`2b_`), `SenseNova-Loop` (`sn_`),
    `Raon-1 Nano` (`rn_`), and `DiffusionGemma` (`d_`).
  - `embedded_mtp_draft_unusable()` suppresses `--spec-type draft-mtp` on all 5
    skip-only NextN architectures (`bailingmoe2`, `dots3note`, `exaone-moe`,
    `exaone4`, `glm4` / `GLM-OCR`), preventing `invalid unordered_map<K, T> key`
    startup crashes.
  - `check_draft_model_build()` blocks DFlash/DSpark/EAGLE-3 drafts with
    out-of-range `target_layers` (e.g. sentinel `1000` in
    `SenseNova-Loop-9B-DFlash2-Q8_0.gguf`) and unlocks multi-stream
    `dflash.target_hidden_size` automatically when the binary carries the
    `krafton-ai/llama.cpp` marker.
  - Legacy `SenseNova-Loop` v1 GGUFs (`sensenova_loop.mhc.*`) and pre-MTP PR
    `#32200` `raon1nano` builds on `*_MTP.gguf` are caught cleanly pre-launch.
  - See [v5.7.8 validation](docs/v5.7.8-validation.md),
    [v5.7.7 validation](docs/v5.7.7-validation.md),
    [b13145 audit](docs/llama-b13145-audit.md), and
    [CHANGELOG.md](CHANGELOG.md) for earlier audits.

| Flag | Support |
|------|---------|
| `-fa [on\|off\|auto]` | ✅ Emits `-fa on` **or** `-fa off` explicitly; model profiles such as Unlimited-OCR can require the reference non-FA path |
| `-ctk/-ctv f16/bf16/f8_e4m3/q8_0/q5_0/q5_1/q4_0/q4_1/iq4_nl` | ✅ All in the Expert dropdown (`f8_e4m3` b12274+ HIP/CUDA; Auto defaults to `q8_0`) |
| `--fit off` | ✅ Always emitted so llama.cpp's own auto-fit pass doesn't override AutoTuner's plan |
| `--lazy-mode on` / `-lzm` | ✅ Explicit for giant architecture-marked row tables (`qwen4exp`/Gemma 4); translates to `--tensor-read-lazy` on legacy builds |
| `--ple` / `--shard` | ✅ b12233+: cross-quant auto-pairing & GUI `engram:` selector for shared standalone engram/n-gram/PLE table shards (e.g. `Qwen4-35B-A3B-engram-Q8_0.gguf`), plus repeatable Extra CLI aliases |
| `--perf` | ✅ Explicitly enabled for throughput timings; append `--no-perf` to silence |
| `--metrics` | ✅ Prometheus endpoint `GET /metrics`, including speculative draft/accept counters |
| `--slots` / `--no-slots` | ✅ Emitted explicitly so the Expert toggle remains authoritative |
| `--cache-ram` / `-cram` | ✅ Host-memory prompt caching, auto-on with 2048 MiB cap (vision on b10045+; off for decision models) |
| `--reasoning on/off/auto` / `--reasoning-budget N` / `--reasoning-preserve` | ✅ Exposed in the Expert reasoning panel |
| `--chat-template-kwargs` / `--jinja` | ✅ Managed from profile and GUI controls |
| `-lm, --load-mode {none,mmap,mlock,mmap+mlock,dio}` | ✅ Complete Expert dropdown; full GPU offloads on Windows default to `none` |
| `-md` / `--spec-type` (`draft-mtp`, `draft-eagle3`, `draft-dflash`, `draft-dspark`, `ngram-*`) | ✅ Metadata-driven speculative decoding with `--spec-draft-device`, `--spec-draft-ngl 99`, `--spec-draft-n-max`, `--spec-draft-p-min`, and `--spec-draft-n-ubatch 64` for DFlash/MTP heads |
| `--n-cpu-moe` / `--override-tensor` / `--moe-cache-mib` / `--moe-cache-cpu-share` | ✅ `--n-cpu-moe` active; MoE cache options recognized as value flags for Extra CLI flags (opt-in) |
| `--tensor-split` / `--main-gpu` | ✅ Priority-weighted for dense, capacity-fill for MoE, single-GPU pinning and `--gpu NAME` override |
| `-mmdev, --mmproj-device DEVICE` | ✅ b10541+: pins multimodal projector to the planned `main_gpu` |
| `--tts-lang` / `--tts-voice` | ✅ b12440+: recognized as value flags for Extra CLI flags (pruned on older builds) |
| `--rope-scaling yarn` / `--numa` / `--no-context-shift` / `--tools-runtime` | ✅ Supported and cleanly deduplicated/pruned across build versions |

### Speculative decoding (MTP + n-gram)

The AutoTuner combines up to three speculative paths into **one**
`--spec-type` list:

- **Path A — external sibling drafter** (`-md`): a small `*-draft-*` /
  `*-assistant-*` sibling model. Skipped when vision (`--mmproj`) is
  active (three large graphs in VRAM at once is too risky on 16-GB cards).
- **Path B — integrated MTP** (`--spec-type draft-mtp`): the trained MTP
  head lives inside the main GGUF (Qwen3.6-MTP etc.). Coexists with vision
  since b9180.
- **Path C — draftless n-gram** (`--spec-type <ngram_method>`): needs no
  draft model. Method selectable per profile via `ngram_method`.

Since b9334 the draftless family has grown: `ngram-mod` (default),
`ngram-map-k`, `ngram-map-k4v`, `ngram-simple`, `ngram-cache`.

**MTP + n-gram together.** Only `ngram-mod` conflicts with `draft-mtp`
(`draft-mtp,ngram-mod` → random mid-generation crashes, llama.cpp #23154,
still open as of b9442). That's why the tuner suppresses `ngram-mod` next
to MTP. The `ngram-map-*` methods were built by ggerganov's MTP cleanup
(PR #23269) specifically to coexist with `draft-mtp` — `ngram-map-k4v` is
even in its `--spec-default`. So to enable "MTP + n-gram" on an MTP model,
one profile entry is enough:

```yaml
# settings/qwen3_5-3_6.yaml  (Qwen3.6-MTP)
ngram_method: ngram-map-k4v     # runs next to draft-mtp instead of being suppressed
# optionally fine-tune (defaults from PR #23269):
ngram_k4v_size_n: 16
ngram_k4v_size_m: 24
ngram_k4v_min_hits: 1
```

For an MTP model with `ngram_method: ngram-map-k4v` this yields:

```
--spec-type draft-mtp,ngram-map-k4v
--spec-draft-n-max 2 --spec-draft-ngl 99 --spec-draft-p-min 0.75
--spec-ngram-map-k4v-size-n 16 --spec-ngram-map-k4v-size-m 24 --spec-ngram-map-k4v-min-hits 1
```

An unknown `ngram_method` value in the YAML falls back to `ngram-mod` with
a warning at load time (instead of crashing only at server start).

> ⚠️ **Reality check:** on bandwidth-limited MoE-A3B models, speculative
> decoding can fail to beat baseline (expert saturation). n-gram is now
> default-on, but remains user-toggleable; use the Performance test's separate
> prompt-processing and n_decode results to decide whether to disable it.

### Several models at once + GPU load-balancing

The GUI can run multiple `llama-server` instances in parallel:

- **Automatic port assignment.** The *base port* entry (default `1234`)
  applies to the **first** server. Each additional server gets the next
  free port: 0 running → `1234`, 1 → `1235`, 2 → `1236`, … Ports are
  checked before assignment (socket bind) so there's no collision with
  other processes.
- **Counter reset on exit.** When a server is stopped **or** crashes, the
  launcher frees its port again — the next launch reuses the freed port.
  The counter is always `base + number of running servers`.
- **Load-balancing before the 2nd/3rd model.** Before an *additional*
  model starts, the AutoTuner re-reads the **current** VRAM usage (i.e.
  including what already-loaded models hold) and steers the new model onto
  the **emptier card** — exactly that GPU is made visible via
  `HIP_VISIBLE_DEVICES` / `GGML_VK_VISIBLE_DEVICES`.
- **Clear refusal instead of overcommit.** If the model no longer fits on
  **any** card (e.g. the R9700 already at 31/32 GB), the launcher aborts
  with a clear message and shows the VRAM usage of all cards, instead of
  overloading an already-full device. The *first* model still uses the
  normal automatic multi-GPU split (`--tensor-split`); the per-card check
  is only a warning, not a hard refusal, when a single model is meant to
  be split across both cards.

### Host-RAM prompt caching (`--cache-ram`)

Since PR #16391 `llama-server` caches computed prompt prefixes in regular
system RAM and swaps them back into the `llama_context` when a new request
shares a long prefix (system prompt, RAG scaffold, Roo-Code preamble). This
massively lowers time-to-first-token on repeated prompts.

- **Auto-on** with a bounded default cap of **2048 MiB**. The GUI spinbox
  and CLI `--cache-ram-mib` accept a positive limit, `-1` (unlimited), or
  `0` (disabled); the planned amount is subtracted from the RAM/KV budget.
- **Switchable off** via the *Prompt caching* checkbox in the Launch
  options or with CLI `--no-prompt-cache` (emits `--cache-ram 0`).
- **Vision support on b10045+.** Current builds deep-copy multimodal prompt
  state and reuse repeated image prompts. Older or unprobeable builds retain
  the conservative `--cache-ram 0` fallback. The per-model choice is
  remembered like vision/draft/thinking; the MiB limit is global.

### Choosing among several mmproj precisions

If a model ships projectors side by side (`…-bf16`, `…-f16`, `…-f32`),
the scanner keeps all same-folder candidates. The always-visible **mmproj**
dropdown lists each projector with its file size (just like external drafters),
marks incompatible experiments, and remembers the choice per model in
`autotuner_settings.json` (`mmproj_selection`). The automatic pre-pick prefers
the **highest** precision (f32 > f16 > bf16) instead of taking bf16 purely
alphabetically.

### Intel CPU, SYCL, and OpenVINO

AutoTuner selects capabilities from the **exact llama-server binary**, not from
an OS-vendor guess. This matters on Intel laptops and mixed workstations:

1. An x64 CPU build always remains the safe baseline. On a ThinkPad, thread
   count and RAM/KV sizing are derived normally even when the iGPU is too old
   or too small.
2. The b10441 **SYCL** backend supports Intel GPU families from 11th-generation
   Core onward, including Iris Xe, built-in Arc, and discrete Arc. Official
   b10441 Windows x64 and Ubuntu FP16/FP32 packages exist. AutoTuner retains
   `SYCL0`, uses `ONEAPI_DEVICE_SELECTOR`, and counts confirmed iGPU memory as
   shared system RAM. A 10th-generation or older iGPU is not promised; use CPU
   or a separately validated OpenCL path there.
3. The b10441 **OpenVINO** backend is available officially on Windows and
   Ubuntu and can target Intel CPU, GPU, or NPU. It is a whole-graph backend,
   represented as one host/unified-memory accelerator. Set the upstream
   environment variable before starting AutoTuner when a target is required:
   `GGML_OPENVINO_DEVICE=CPU`, `GPU`, `GPU.0`, or `NPU`. Model, quantization,
   stateful-execution, and NPU coverage remain experimental upstream.
4. OpenVINO cannot be mixed with a Vulkan/ROCm pool in one process. On a
   workstation with strong discrete cards, use a separate server process for
   an Intel iGPU/NPU background model. When the selected binary is SYCL or
   OpenVINO, unrelated OS-visible AMD/NVIDIA devices are excluded from that
   process's tuning calculation.

Discrete Intel Arc cards are no longer blanket-filtered when AMD/NVIDIA peers
exist; only confirmed integrated/shared-memory Intel devices are treated as
auxiliary in a mixed generic GPU pool.

### Apple Silicon / M5 unified memory

The macOS release is built natively on GitHub's Apple-Silicon arm64 runner and
published as `AutoTuner-macOS-arm64.zip`. Metal is enabled by default in the
official llama.cpp macOS arm64 package. M1 through M5-family names require no
hard-coded chip table.

RAM and VRAM are **not separate on Apple Silicon**. AutoTuner uses live
available memory, caps it by the selected Metal runtime report, subtracts model,
KV, projector/draft, prompt-cache, and workspace allocations once, and displays
one unified total. `low_vram` may move KV compute to the CPU, but it cannot
create extra physical memory on a unified-memory Mac.

### Monitoring (`/health` + `/metrics` + optional `/slots`)

The Expert settings include diagnostics toggles for `--metrics` and `--slots`.
Metrics stay enabled by default. AutoTuner emits `--slots` when monitoring is
requested and `--no-slots` otherwise, because current mainline defaults the
endpoint on while older builds differ. All endpoints use the same `host:port`
as the inference API (there is **no** separate metrics port):

- **`GET /health`** — `503` while loading, `200` when the model is ready.
  The Qt GUI polls this endpoint and switches the status from *Loading
  model* to *Ready* (see above).
- **`GET /slots`** — when `--slots` is enabled, the Qt GUI polls this endpoint
  and shows a compact `busy/total` slot summary in the server dropdown.
- **`GET /metrics`** — Prometheus text format. The most important metrics
  (single-model mode, prefix `llamacpp:`):

  | Metric | Type | Meaning |
  |---|---|---|
  | `llamacpp:predicted_tokens_seconds` | gauge | Generation throughput (tok/s) |
  | `llamacpp:prompt_tokens_seconds` | gauge | Prompt/prefill throughput (tok/s) |
  | `llamacpp:kv_cache_usage_ratio` | gauge | KV-cache fill level (1.0 = 100%) |
  | `llamacpp:kv_cache_tokens` | gauge | Tokens in the KV cache |
  | `llamacpp:requests_processing` | gauge | Active requests |
  | `llamacpp:tokens_predicted_total` | counter | Generated tokens, cumulative |
  | `llamacpp:prompt_tokens_total` | counter | Prompt tokens, cumulative |

  Scraping without a Prometheus client (e.g. for the System Tricorder):

  ```python
  import urllib.request


  def llama_metrics(base_url: str) -> dict[str, float]:
      out = {}
      with urllib.request.urlopen(f"{base_url}/metrics", timeout=0.5) as r:
          for line in r.read().decode().splitlines():
              if line and not line.startswith("#"):
                  name, _, val = line.partition(" ")
                  try:
                      out[name] = float(val)
                  except ValueError:
                      pass
      return out


  # llama_metrics("http://127.0.0.1:1234")["llamacpp:predicted_tokens_seconds"]
  ```

- **`scan models/get_metadata.py`** — standalone counterpart to the confirmed GUI action.
  Run `python "scan models/get_metadata.py" /path/to/models output.md`; it uses AutoTuner's
  dependency-free bounded header reader, parallel scan, and metadata cache (no
  separate `gguf` package and no tensor-payload reads). CLI users can also use
  `python auto_tuner.py --diagnose [name-substring]`; bare `--diagnose` reports
  all scanned runnable models.

## Changelog

Release history, per-release profile notes and the llama.cpp review notes
are in [CHANGELOG.md](CHANGELOG.md).

## License

MIT.
