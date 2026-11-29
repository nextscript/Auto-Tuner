"""Hardware detection: CPU, RAM, and GPU(s) across vendors.

Supports NVIDIA (nvidia-smi), AMD (rocm-smi), Intel (lspci/WMI),
Apple Silicon (sysctl), and Windows Registry-based VRAM detection.
Multi-GPU aware. Uses subprocess, winreg, and vendor SDKs for accurate
free VRAM reporting on all platforms.
"""

from __future__ import annotations

import json
import platform
import re
import shutil
import subprocess
import threading
import psutil
import os

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Windows Registry-Helper f\u00fcr 64-bit VRAM
# ---------------------------------------------------------------------------


def _get_vram_from_registry() -> Dict[str, int]:
    """Lese DedicatedVRAM aus der Windows Registry (64-bit sicher).

    Liest HardwareInformation.qwMemorySize aus dem Registry-Key
    des GPU-Drivers. Vermeidet den 32-Bit-Overflow von
    Win32_VideoController.AdapterRAM.
    """
    result: Dict[str, int] = {}
    try:
        import winreg
    except ImportError:
        return result

    reg_path_base = (
        r"SYSTEM\CurrentControlSet\Control\Class"
        r"\{4d36e968-e325-11ce-bfc1-08002be10318}"
    )

    try:
        base_key = winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            reg_path_base,
            0,
            winreg.KEY_READ,
        )
    except OSError:
        return result

    try:
        subkeys: List[str] = []
        i = 0
        while True:
            try:
                key_name = winreg.EnumKey(base_key, i)
            except OSError:
                break
            i += 1
            if re.fullmatch(r"\d{4}", key_name):
                subkeys.append(key_name)
    finally:
        try:
            winreg.CloseKey(base_key)
        except Exception:
            pass

    for key_name in subkeys:
        try:
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                reg_path_base + "\\" + key_name,
                0,
                winreg.KEY_READ,
            )
        except OSError:
            continue

        driver_desc = ""
        vram_qw = 0
        try:
            driver_desc, _ = winreg.QueryValueEx(key, "DriverDesc")
            qw_mem, _ = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")
            vram_qw = int(qw_mem)
        except (FileNotFoundError, OSError, ValueError):
            pass
        finally:
            try:
                winreg.CloseKey(key)
            except Exception:
                pass

        if not driver_desc or vram_qw <= 0:
            continue

        desc_lower = driver_desc.lower()
        if any(
            skip in desc_lower
            for skip in (
                "basic render",
                "remote display",
                "hyper-v",
                "rdp",
                "microsoft",
                "mirror",
            )
        ):
            continue

        # Keep identical adapters instead of collapsing them by DriverDesc.
        # The first keeps the clean display name; later duplicates carry the
        # registry subkey as a stable disambiguator and still fuzzy-match the
        # runtime's shorter --list-devices name.
        unique_name = driver_desc
        if unique_name in result:
            unique_name = f"{driver_desc} [{key_name}]"
        result[unique_name] = vram_qw

    return result


def _get_gpu_vram_used_via_wmi() -> Dict[str, float]:
    """Echte VRAM-Nutzung (DedicatedUsage) über WMI win32com auslesen.

    Returns mapping of GPU name (lowercased) -> used VRAM in MB.
    Uses Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory
    which reports DedicatedUsage in bytes.

    Die Verbindung zwischen LUID-Counter und GPU-Namen wird über das
    VideoProcessor-Feld im Win32_VideoController hergestellt, welches die
    DeviceId als Hex-Wert enthält (z.B. "AMD Radeon Graphics Processor (0x7550)").

    Returns empty dict if WMI is unavailable or GPU performance counters
    are not registered (common on AMD RX 9000 series under Windows).
    """
    result: Dict[str, float] = {}
    try:
        import pythoncom
        import win32com.client
    except ImportError:
        return result

    try:
        pythoncom.CoInitialize()
        wmi = win32com.client.GetObject("winmgmts:\\\\root\\\\cimv2")

        # Schritt 1: DeviceId (hex) -> GPU-Name Mapping über Win32_VideoController
        # VideoProcessor enthält z.B. "AMD Radeon Graphics Processor (0x7550)"
        devid_to_name: Dict[str, str] = {}
        try:
            for vc in wmi.ExecQuery(
                "SELECT Name, VideoProcessor FROM Win32_VideoController"
            ):
                name = (vc.Name or "").strip()
                processor = (vc.VideoProcessor or "").strip()
                if not name or not processor:
                    continue
                # Filter out virtual/auxiliary adapters
                lower = name.lower()
                if any(
                    skip in lower
                    for skip in (
                        "basic render",
                        "remote display",
                        "hyper-v",
                        "rdp",
                        "microsoft",
                        "mirror",
                    )
                ):
                    continue
                # Extrahiere DeviceId aus Klammern, z.B. "(0x7550)" -> "7550"
                import re

                m = re.search(r"\(0x([0-9a-fA-F]+)\)", processor)
                if m:
                    dev_id = m.group(1).lower()
                    devid_to_name[dev_id] = name
        except Exception:
            pass

        # Schritt 2: VRAM-Nutzung auslesen und mit GPU-Namen verknüpfen
        for obj in wmi.ExecQuery(
            "SELECT Name, DedicatedUsage "
            "FROM Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory"
        ):
            counter_name = str(obj.Name or "").split("_phys")[0].strip()
            if not counter_name:
                continue

            # LUID extrahieren (z.B. "luid_0x00000000_0x00015915" -> "00015915")
            luid_parts = counter_name.split("_")
            luid_dev = ""
            for part in luid_parts:
                if part.startswith("0x"):
                    luid_dev = part[2:].lower()  # "0x" entfernen, lowercase
                    break

            used_bytes = float(obj.DedicatedUsage or 0)
            used_mb = used_bytes / (1024 * 1024)

            if not luid_dev:
                continue

            # Versuche, über DeviceId den GPU-Namen zu finden
            gpu_name = None

            # Methode 1: Direkter Match (LUID == DeviceId)
            if luid_dev in devid_to_name:
                gpu_name = devid_to_name[luid_dev]
            else:
                # Methode 2: Vergleiche hex-Werte (LUID und DEV können unterschiedlich formatiert sein)
                # z.B. LUID "15915" vs DeviceId "7550" – beide als int vergleichen
                try:
                    luid_int = int(luid_dev, 16)
                    for known_dev_id, known_name in devid_to_name.items():
                        dev_int = int(known_dev_id, 16)
                        if luid_int == dev_int:
                            gpu_name = known_name
                            break
                except ValueError:
                    pass

            if gpu_name:
                result[gpu_name.lower()] = used_mb
            else:
                # Fallback: Verwende Counter-Name als Key (für Debugging)
                result[counter_name.lower()] = used_mb

    except Exception:
        # WMI nicht verfügbar, RPC-Server fehlerhaft, oder keine GPU-Counter
        pass
    finally:
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass

    return result


def _get_gpu_vram_free_via_wmi() -> Dict[str, float]:
    """Echten freien VRAM (AvailableVideoMemory) über WMI auslesen.

    Returns mapping of GPU name (lowercased) -> free VRAM in MB.
    Uses Win32_VideoController.AvailableVideoMemory — this attribute reports
    the amount of video memory available to applications, in bytes.

    This is a fallback for GPUs where DedicatedUsage counters are not
    registered (common on AMD RX 9000 series / RDNA 5 under Windows).
    """
    result: Dict[str, float] = {}
    try:
        import pythoncom
        import win32com.client
    except ImportError:
        return result

    try:
        pythoncom.CoInitialize()
        wmi = win32com.client.GetObject("winmgmts:\\\\root\\\\cimv2")
        for obj in wmi.ExecQuery(
            "SELECT Name, AvailableVideoMemory FROM Win32_VideoController"
        ):
            name = str(obj.Name or "").strip()
            if not name:
                continue
            # Filter out virtual/auxiliary adapters
            lower = name.lower()
            if any(
                skip in lower
                for skip in (
                    "basic render",
                    "remote display",
                    "hyper-v",
                    "rdp",
                    "microsoft",
                    "mirror",
                )
            ):
                continue
            free_bytes = int(obj.AvailableVideoMemory or 0)
            if free_bytes < 0:
                free_bytes = 0
            free_mb = free_bytes / (1024 * 1024)
            result[name.lower()] = free_mb
    except Exception:
        pass
    finally:
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass

    return result


def _get_gpu_vram_via_dxgi_powershell() -> Dict[str, float]:
    """PowerShell-Fallback für VRAM-Usage-Erkennung (AMD RX 9000 Series).

    Returns mapping of GPU name (lowercased) -> used_vram_mb.

    Bei AMD RX 9000 Series (RDNA 5) sind DedicatedVideoMemory und
    AvailableVideoMemory in Win32_VideoController leer. Daher wird eine
    kombinierte PowerShell-Abfrage verwendet die:

    1. Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory
       für DedicatedUsage (VRAM-Nutzung) ausliest
    2. Über Win32_VideoController.VideoProcessor die DeviceId mit dem
       GPU-Namen verknüpft
    3. Bei fehlendem LUID-Match: GPU mit der höchsten VRAM-Nutzung als
       diskrete GPU verwendet (Fallback für AMD RX 9000)

    WICHTIG: Diese Funktion gibt NUR die genutzte VRAM-Menge zurück.
    Total VRAM muss über _get_vram_from_registry() bezogen werden!

    Returns empty dict if PowerShell is unavailable or fails.
    """
    result: Dict[str, float] = {}

    # Registry-VRAM für DeviceId-Mapping holen
    registry_vram = _get_vram_from_registry()

    ps_script = r"""
$ErrorActionPreference = 'SilentlyContinue'

# Schritt 1: GPU-Namen und DeviceId aus Win32_VideoController sammeln
# VideoProcessor enthält z.B. "AMD Radeon Graphics Processor (0x7550)"
$devidToName = @{}
$controllers = Get-CimInstance Win32_VideoController |
    Where-Object {
        $_.PNPDeviceID -like 'PCI*' -and
        $_.Name -notmatch 'Basic Render|Remote Display|Hyper-V|RDP|Mirror'
    }
foreach ($ctrl in $controllers) {
    $name = $ctrl.Name.Trim()
    $processor = $ctrl.VideoProcessor
    if (-not $processor) { $processor = "" }
    $processor = $processor.Trim()
    if (-not $name -or -not $processor) { continue }
    
    # Extrahiere DeviceId aus Klammern, z.B. "(0x7550)" -> "7550"
    if ($processor -match '\(0x([0-9a-fA-F]+)\)') {
        $devId = $matches[1].ToLower()
        $devidToName[$devId] = $name
    }
}

# Schritt 2: GPU-Performance-Counter auslesen
$counters = Get-CimInstance -Namespace root\cimv2 `
    -Query "SELECT Name, DedicatedUsage FROM Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory"

# Schritt 3: Usage über LUID-to-DeviceId matching mit Fallback
$results = @()
foreach ($cnt in $counters) {
    $counterName = ($cnt.Name -split '_phys')[0].Trim()
    $luidParts = $counterName -split '_'
    if ($luidParts.Count -lt 3) { continue }
    
    # LUID extrahieren – WICHTIG: den LETZTEN 0x-Teil nehmen!
    # Format: luid_0xXXXXXXXX_0xYYYYYYYY -> wir brauchen 0xYYYYYYYY
    $luidDev = ""
    for ($i = $luidParts.Count - 1; $i -ge 0; $i--) {
        $part = $luidParts[$i]
        if ($part -match '^0x([0-9a-fA-F]+)$') {
            $luidDev = $matches[1]
            break
        }
    }
    
    if (-not $luidDev) { continue }
    $luidDevLower = $luidDev.ToLower()
    
    # Versuche, GPU-Namen zu finden
    $ctrlName = $null
    
    # Methode 1: Direkter Match mit DeviceId
    if ($devidToName.ContainsKey($luidDevLower)) {
        $ctrlName = $devidToName[$luidDevLower]
    } else {
        # Methode 2: Vergleiche hex-Werte (LUID und DEV können unterschiedlich sein)
        try {
            $luidInt = [Convert]::ToInt64($luidDev, 16)
            foreach ($mapKey in $devidToName.Keys) {
                $devInt = [Convert]::ToInt64($mapKey, 16)
                if ($luidInt -eq $devInt) {
                    $ctrlName = $devidToName[$mapKey]
                    break
                }
            }
        } catch {}
    }
    
    # Fallback: Wenn kein LUID-Match, aber GPU mit hoher Usage vorhanden -> nimm sie
    if (-not $ctrlName) {
        $usageBytes = [int64]($cnt.DedicatedUsage -as [int64])
        if ($usageBytes -lt 0) { $usageBytes = 0 }
        $usedMB = $usageBytes / (1024 * 1024)
        # Wenn Usage > 100 MB, handelt es sich wahrscheinlich um die diskrete GPU
        if ($usedMB -gt 100) {
            foreach ($name in $devidToName.Values) {
                if ($name -like "*Radeon*" -or $name -like "*GeForce*" -or $name -like "*RTX*" -or $name -like "*GTX*") {
                    $ctrlName = $name
                    break
                }
            }
            # Wenn keine diskrete GPU im Match, nimm die erste nicht-virtuelle GPU
            if (-not $ctrlName -and $devidToName.Count -eq 1) {
                $ctrlName = $devidToName.Values[0]
            }
        }
    }
    
    if (-not $ctrlName) { continue }
    
    $usageBytes = [int64]($cnt.DedicatedUsage -as [int64])
    if ($usageBytes -lt 0) { $usageBytes = 0 }
    $usedMB = $usageBytes / (1024 * 1024)
    
    $results += [PSCustomObject]@{
        Name     = $ctrlName
        UsedMB   = [int64]$usedMB
    }
}

if ($results) {
    $results | ConvertTo-Json -Compress -Depth 3
} else {
    Write-Output "[]"
}
"""

    try:
        out = _run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                ps_script,
            ],
            timeout=15,
        )
        if not out:
            return result

        data = json.loads(out)
        if isinstance(data, dict):
            data = [data]

        # Mapping: controller_name_lower -> used_mb
        wmi_used_map: Dict[str, float] = {}
        for d in data:
            name = (d.get("Name") or "").strip()
            if not name:
                continue
            lower = name.lower()
            if any(
                skip in lower
                for skip in (
                    "basic render",
                    "remote display",
                    "hyper-v",
                    "rdp",
                    "microsoft",
                    "mirror",
                )
            ):
                continue
            try:
                used_mb = float(d.get("UsedMB") or 0)
                wmi_used_map[lower] = used_mb
            except (TypeError, ValueError):
                continue

        # Jetzt mit Registry-VRAM free_mb berechnen
        for reg_name, vram_bytes in registry_vram.items():
            reg_lower = reg_name.lower()
            if any(
                skip in reg_lower
                for skip in (
                    "basic render",
                    "remote display",
                    "hyper-v",
                    "rdp",
                    "microsoft",
                    "mirror",
                )
            ):
                continue
            total_mb = vram_bytes / (1024 * 1024)
            used_mb = wmi_used_map.get(reg_lower, 0)
            if total_mb > 0:
                result[reg_lower] = used_mb
    except Exception:
        pass

    return result


@dataclass
class GPUInfo:
    index: int
    name: str
    vendor: str  # "nvidia" | "amd" | "intel" | "apple" | "unknown"
    total_vram_mb: int
    free_vram_mb: int
    gpu_util_percent: float = 0.0  # GPU-Auslastung in %
    # Device index reported by the selected llama.cpp runtime. The historical
    # field name is retained for settings/tests, but this may be a Vulkan,
    # HIP, CUDA, SYCL, Metal, or OpenVINO index. None means unresolved.
    hip_index: Optional[int] = None
    # PCI device ID (e.g. 0x7550 for RX 9070 XT, 0x7551 for R9700). This is
    # the *stable physical identity* of the card — it appears identically in
    # the Windows PNPDeviceID (``...&DEV_7550&...``) / Win32_VideoController
    # VideoProcessor field ("(0x7550)") AND in vulkaninfo's per-device
    # ``deviceID``. It is therefore the authoritative "Rosetta Stone" used to
    # map a Windows-enumerated GPU onto its llama.cpp/Vulkan device index,
    # independent of the (differing) registry vs Vulkan ordering.
    pci_device_id: Optional[int] = None
    # Backend/device identity from the exact binary's --list-devices output,
    # e.g. runtime_backend="CUDA", runtime_device="CUDA1".
    runtime_backend: Optional[str] = None
    runtime_device: Optional[str] = None
    # True when CPU and accelerator draw from the same physical memory pool
    # (Apple Silicon and confirmed integrated GPUs). Capacity planning must
    # count this pool once, never independently as RAM plus VRAM.
    unified_memory: bool = False
    # None = unknown, True = integrated/shared-memory, False = discrete.
    is_integrated: Optional[bool] = None

    @property
    def total_vram_gb(self) -> float:
        return self.total_vram_mb / 1024

    @property
    def free_vram_gb(self) -> float:
        return self.free_vram_mb / 1024


@dataclass
class SystemInfo:
    os_name: str
    cpu_name: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    total_ram_gb: float
    free_ram_gb: float
    gpus: List[GPUInfo] = field(default_factory=list)
    # GPUs that were detected but considered too small/auxiliary to use for
    # inference (typically integrated GPUs alongside a discrete card). Kept
    # for transparency in the menu header.
    ignored_gpus: List[GPUInfo] = field(default_factory=list)

    @property
    def total_vram_gb(self) -> float:
        return sum(g.total_vram_gb for g in self.gpus)

    @property
    def free_vram_gb(self) -> float:
        return sum(g.free_vram_gb for g in self.gpus)

    @property
    def primary_vendor(self) -> str:
        if not self.gpus:
            return "cpu"
        return max(self.gpus, key=lambda g: g.total_vram_mb).vendor

    @property
    def is_multi_gpu(self) -> bool:
        return len(self.gpus) > 1

    @property
    def has_unified_memory(self) -> bool:
        """Whether inference devices share the host's physical RAM pool."""
        return bool(self.gpus) and all(g.unified_memory for g in self.gpus)

    @property
    def runtime_backends(self) -> Tuple[str, ...]:
        """Distinct selected-runtime backends represented by usable GPUs."""
        return tuple(
            dict.fromkeys(
                g.runtime_backend
                for g in self.gpus
                if isinstance(g.runtime_backend, str) and g.runtime_backend
            )
        )


# ---------------------------------------------------------------------------
# Helpers


def _run(
    cmd: List[str],
    timeout: float = 5,
    env: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Run a command and return stdout, or None on any failure.

    On Windows, CREATE_NO_WINDOW suppresses the brief console-window flash
    that would otherwise appear for every powershell / wmic call.
    """
    try:
        kwargs: dict = {}
        if env is not None:
            kwargs["env"] = env
        if os.name == "nt":
            # Prevent subprocess from creating a visible console window.
            # Without this flag, every powershell call briefly flashes a
            # black terminal on screen.
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            errors="ignore",
            **kwargs,
        )
        if result.returncode == 0:
            return result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return None


# ---------------------------------------------------------------------------
# GPU detection per vendor


def _read_int_file(path: Path) -> Optional[int]:
    """Read a decimal or 0x-prefixed integer from *path* (best effort)."""
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        return int(raw, 0)
    except ValueError:
        return None


def _clean_lspci_label(label: str) -> str:
    """Drop numeric PCI-id suffixes from lspci -nn labels, keep marketing names."""
    label = re.sub(r"\s*\[[0-9a-fA-F]{4,}\]\s*$", "", label).strip()
    label = re.sub(r"\s+", " ", label)
    return label


def _shorten_gpu_display_name(name: str, pci_device_id: Optional[int] = None) -> str:
    """Make verbose Linux PCI vendor names fit into the GUI/terminal columns."""
    # lspci is still ambiguous for very new RDNA cards; use the PCI id for the
    # user's known cards so the visible label stays short and exact.
    if pci_device_id == 0x7550:
        return "Radeon RX 9070 XT"
    if pci_device_id == 0x7551:
        return "Radeon AI PRO R9700"

    # For AMD cards prefer only the marketing name inside the Radeon bracket:
    # "Advanced Micro Devices, Inc. [AMD/ATI] Navi 48 [Radeon ...]" is too
    # long for the status widgets; "Radeon ..." remains readable.
    radeon = re.search(r"\[(Radeon[^\]]+)\]", name, flags=re.IGNORECASE)
    if radeon:
        return re.sub(r"\s+", " ", radeon.group(1)).strip()

    # Intel lspci names are similarly verbose:
    # "Intel Corporation Arrow Lake-S [Intel Graphics]" → "Intel Graphics".
    if re.search(r"\bIntel Corporation\b", name, flags=re.IGNORECASE):
        bracket = re.search(r"\[([^\]]+)\]", name)
        if bracket:
            label = re.sub(r"\s+", " ", bracket.group(1)).strip()
            if label.lower().startswith("intel"):
                return label
            return f"Intel {label}"
        return re.sub(
            r"\bIntel Corporation\b",
            "Intel",
            re.sub(r"\s+", " ", name),
            flags=re.IGNORECASE,
        ).strip()

    name = re.sub(
        r"\bAdvanced Micro Devices,\s*Inc\.\s*\[AMD/ATI\]",
        "AMD",
        name,
        flags=re.IGNORECASE,
    )
    name = re.sub(
        r"\bAdvanced Micro Devices,\s*Inc\.\b",
        "AMD",
        name,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", name).strip()


def _parse_lspci_mm_line(line: str) -> Optional[Tuple[str, str, str, Optional[int]]]:
    """Parse one lspci -mm/-nnmm line.

    Returns ``(slot, class, vendor+device label, pci_device_id)``.
    """
    m_slot = re.match(r"^(\S+)\s+", line)
    if not m_slot:
        return None
    quoted = [p.strip('"') for p in re.findall(r'"[^"]*"', line)]
    if len(quoted) < 3:
        return None
    cls = _clean_lspci_label(quoted[0])
    vendor = _clean_lspci_label(quoted[1])
    device_raw = quoted[2]
    dev_id: Optional[int] = None
    m_dev = re.search(r"\[([0-9a-fA-F]{4,})\]\s*$", device_raw)
    if m_dev:
        try:
            dev_id = int(m_dev.group(1), 16)
        except ValueError:
            dev_id = None
    device = _clean_lspci_label(device_raw)
    name = _shorten_gpu_display_name(f"{vendor} {device}".strip(), dev_id)
    return m_slot.group(1), cls, name, dev_id


def _linux_lspci_gpu_map() -> Dict[str, Tuple[str, Optional[int]]]:
    """Return ``{pci_slot: (display_name, device_id)}`` for Linux GPUs."""
    if platform.system() != "Linux" or not shutil.which("lspci"):
        return {}
    out = _run(["lspci", "-D", "-nnmm"])
    if not out:
        out = _run(["lspci", "-nnmm"])
    if not out:
        out = _run(["lspci", "-mm"])
    result: Dict[str, Tuple[str, Optional[int]]] = {}
    if not out:
        return result
    for line in out.splitlines():
        parsed = _parse_lspci_mm_line(line)
        if not parsed:
            continue
        slot, cls, name, dev_id = parsed
        if not re.search(r"^(VGA|3D|Display)", cls, re.IGNORECASE):
            continue
        result[slot] = (name, dev_id)
        # lspci without -D may omit the 0000: domain while sysfs includes it.
        if slot.startswith("0000:"):
            result[slot[5:]] = (name, dev_id)
        elif re.match(r"^[0-9a-fA-F]{2}:", slot):
            result[f"0000:{slot}"] = (name, dev_id)
    return result


def _detect_linux_drm_gpus(skip_names: Optional[set] = None) -> List[GPUInfo]:
    """Linux GPU detection via DRM/amdgpu sysfs.

    This is the path nvtop-style tools use for modern AMD cards. It does not
    depend on ROCm support, so very new RDNA cards (where rocm-smi and Ubuntu's
    system monitor may still report nothing useful) still expose VRAM totals,
    live VRAM usage and GPU busy percent through /sys/class/drm/card*/device.
    """
    if platform.system() != "Linux":
        return []
    drm_root = Path("/sys/class/drm")
    if not drm_root.exists():
        return []

    skip = {n.lower() for n in (skip_names or set())}
    lspci = _linux_lspci_gpu_map()
    gpus: List[GPUInfo] = []
    seen_slots: set = set()

    for card in sorted(drm_root.glob("card[0-9]*"), key=lambda p: p.name):
        dev = card / "device"
        if not dev.exists():
            continue
        vendor_id = _read_int_file(dev / "vendor")
        device_id = _read_int_file(dev / "device")
        if vendor_id is None:
            continue

        slot = ""
        try:
            slot = dev.resolve().name
        except OSError:
            slot = ""
        try:
            for line in (
                (dev / "uevent")
                .read_text(encoding="utf-8", errors="ignore")
                .splitlines()
            ):
                if line.startswith("PCI_SLOT_NAME="):
                    slot = line.split("=", 1)[1].strip()
                    break
        except OSError:
            pass
        if slot and slot in seen_slots:
            continue
        if slot:
            seen_slots.add(slot)

        mapped = lspci.get(slot) if slot else None
        name = mapped[0] if mapped else ""
        if not name:
            vendor_label = {
                0x1002: "AMD",
                0x10DE: "NVIDIA",
                0x8086: "Intel",
            }.get(vendor_id, "Unknown")
            dev_label = f"0x{device_id:04x}" if device_id is not None else card.name
            name = f"{vendor_label} GPU {dev_label}"
        if name.lower() in skip:
            continue

        total_b = _read_int_file(dev / "mem_info_vram_total") or 0
        used_b = _read_int_file(dev / "mem_info_vram_used") or 0
        free_b = max(0, total_b - used_b)
        busy = _read_int_file(dev / "gpu_busy_percent")
        pci_id = device_id if device_id is not None else (mapped[1] if mapped else None)
        gpus.append(
            GPUInfo(
                index=len(gpus),
                name=name,
                vendor=_vendor_from_name(name),
                total_vram_mb=total_b // (1024 * 1024),
                free_vram_mb=free_b // (1024 * 1024),
                gpu_util_percent=float(busy if busy is not None else 0.0),
                pci_device_id=pci_id,
                is_integrated=_infer_integrated_gpu(
                    name,
                    _vendor_from_name(name),
                    total_b // (1024 * 1024),
                    slot,
                ),
                unified_memory=(
                    _infer_integrated_gpu(
                        name,
                        _vendor_from_name(name),
                        total_b // (1024 * 1024),
                        slot,
                    )
                    is True
                ),
            )
        )
    return gpus


def _detect_nvidia() -> List[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return []
    gpus: List[GPUInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            try:
                gpu_util = float(parts[4].replace("%", "").strip())
            except (ValueError, IndexError):
                gpu_util = 0.0
            try:
                gpus.append(
                    GPUInfo(
                        index=int(parts[0]),
                        name=parts[1],
                        vendor="nvidia",
                        total_vram_mb=int(parts[2]),
                        free_vram_mb=int(parts[3]),
                        gpu_util_percent=gpu_util,
                        is_integrated=False,
                    )
                )
            except ValueError:
                continue
    return gpus


def _get_nvidia_gpu_utilization() -> Dict[str, float]:
    """Ermittle GPU-Auslastung über nvidia-smi.

    Returns mapping of GPU name (lowercased) -> utilization %.
    """
    result: Dict[str, float] = {}
    if not shutil.which("nvidia-smi"):
        return result
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return result
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                gpu_name = parts[1]
                gpu_util = float(parts[2].replace("%", "").strip())
                result[gpu_name.lower()] = gpu_util
            except (ValueError, IndexError):
                continue
    return result


def _detect_amd_rocm() -> List[GPUInfo]:
    if not shutil.which("rocm-smi"):
        return []

    # Try JSON first - more reliable across rocm-smi versions
    out = _run(["rocm-smi", "--showmeminfo", "vram", "--showproductname", "--json"])
    if out:
        try:
            data = json.loads(out)
            gpus: List[GPUInfo] = []
            for key, info in data.items():
                m = re.match(r"card(\d+)", key, re.IGNORECASE)
                if not m:
                    continue
                idx = int(m.group(1))
                total_b = 0
                used_b = 0
                gpu_pct = 0.0
                name = (
                    info.get("Card Series")
                    or info.get("Card model")
                    or info.get("Card SKU")
                    or f"AMD GPU {idx}"
                )
                for k, v in info.items():
                    if "VRAM Total Memory" in k or k == "Total Memory (B)":
                        try:
                            total_b = int(str(v).strip().split()[0])
                        except (ValueError, IndexError):
                            pass
                    elif "VRAM Total Used" in k or k == "Used Memory (B)":
                        try:
                            used_b = int(str(v).strip().split()[0])
                        except (ValueError, IndexError):
                            pass
                    # GPU-Utilization aus verschiedenen möglichen Feldnamen
                    elif (
                        "GPU Item" in k
                        or "System Total" in k
                        or "gpu utilization" in k.lower()
                    ):
                        try:
                            val_str = str(v).strip().replace("%", "")
                            gpu_pct = float(val_str)
                        except (ValueError, IndexError):
                            pass
                total_mb = total_b // (1024 * 1024)
                used_mb = used_b // (1024 * 1024)
                gpus.append(
                    GPUInfo(
                        index=idx,
                        name=name,
                        vendor="amd",
                        total_vram_mb=total_mb,
                        free_vram_mb=max(0, total_mb - used_mb),
                        gpu_util_percent=gpu_pct,
                    )
                )
            if gpus:
                return gpus
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    # Text fallback
    out = _run(["rocm-smi", "--showmeminfo", "vram"])
    if not out:
        return []
    by_idx: dict = {}
    for line in out.splitlines():
        total = re.match(
            r"GPU\[(\d+)\].*?VRAM\s+Total\s+Memory.*?(\d+)\s*$",
            line,
            re.IGNORECASE,
        )
        used = re.match(
            r"GPU\[(\d+)\].*?VRAM\s+Total\s+Used\s+Memory.*?(\d+)\s*$",
            line,
            re.IGNORECASE,
        )
        if total:
            by_idx.setdefault(int(total.group(1)), {})["total"] = int(total.group(2))
        if used:
            by_idx.setdefault(int(used.group(1)), {})["used"] = int(used.group(2))
    return [
        GPUInfo(
            index=i,
            name=f"AMD GPU {i}",
            vendor="amd",
            total_vram_mb=info.get("total", 0) // (1024 * 1024),
            # Unknown usage is not equivalent to empty VRAM. Report zero free
            # conservatively so a second server is never overcommitted.
            free_vram_mb=(
                max(0, info.get("total", 0) - info["used"]) // (1024 * 1024)
                if "used" in info
                else 0
            ),
            gpu_util_percent=0.0,
        )
        for i, info in by_idx.items()
        if info.get("total", 0) > 0
    ]


def _vendor_from_name(name: str) -> str:
    """Best-effort vendor inference from a GPU's display name."""
    n = name.lower()
    if any(s in n for s in ("nvidia", "geforce", "rtx", "gtx", "quadro", "tesla")):
        return "nvidia"
    if any(s in n for s in ("amd", "radeon", "rx ", "rdna")):
        return "amd"
    if "intel" in n or "arc" in n:
        return "intel"
    if "qualcomm" in n or "adreno" in n:
        return "qualcomm"
    return "unknown"


def _infer_integrated_gpu(
    name: str,
    vendor: str,
    total_vram_mb: int = 0,
    pci_slot: str = "",
) -> Optional[bool]:
    """Best-effort integrated/discrete classification.

    The distinction matters because integrated GPUs report shared system RAM
    as device memory. A blanket ``vendor == 'intel'`` test incorrectly drops
    discrete Arc cards, while trusting the runtime total lets an iGPU look
    larger than a real dGPU. Prefer strong PCI/name/dedicated-memory signals
    and return ``None`` when the evidence is ambiguous.
    """
    n = name.lower()
    if vendor == "apple":
        return True
    if vendor == "qualcomm" or "adreno" in n or "tegra" in n:
        return True

    slot = pci_slot.lower()
    if vendor == "amd":
        # Strong discrete product families first.
        if re.search(
            r"\b(?:radeon\s+)?(?:rx\s+\d{3,4}|pro\s+w\d+|ai\s+pro|instinct)\b",
            n,
        ):
            return False
        # AMD APUs normally expose one of these stable marketing forms while
        # drawing all accelerator memory from host RAM.
        if (
            "radeon(tm) graphics" in n
            or re.search(r"\bradeon(?:\(tm\))?\s+(?:\d{3,4}[ms]|80[56]0s)\b", n)
            or re.search(r"\bradeon\s+(?:rx\s+)?vega\s+\d+\b", n)
            or n.strip() in {"amd radeon graphics", "radeon graphics"}
        ):
            return True
        return None

    if vendor != "intel":
        return None
    if re.search(r"(?:^|:)00:02\.0$", slot):
        return True
    if re.search(r"\barc(?:\(tm\))?\s+(?:pro\s+)?[ab]\d{2,4}m?\b", n):
        return False
    if "arc" in n and "graphics" in n and not re.search(r"\b[ab]\d{2,4}m?\b", n):
        return True
    if any(
        token in n
        for token in (
            "uhd graphics",
            "hd graphics",
            "iris",
            "integrated",
            "built-in",
            "intel(r) graphics",
            "intel graphics",
        )
    ):
        return True
    if total_vram_mb >= 2048:
        return False
    if 0 < total_vram_mb <= 1024:
        return True
    return None


# PowerShell snippet: enumerates every PCI video adapter, reads VRAM from the
# 64-bit registry value (HardwareInformation.qwMemorySize) so 16 GB+ cards
# are reported correctly. Win32_VideoController.AdapterRAM is signed 32-bit
# and overflows at 4 GB, so it's only used as a last-resort fallback.
#
# VRAM free detection: Uses DedicatedUsage from GPUAdapterMemory to calculate
# free = total - used (more reliable than AvailableVideoMemory on AMD RX 9000).
# Matching über VideoProcessor.DeviceId statt Win32_PnPEntity.
_WIN_GPU_PS = r"""
$ErrorActionPreference = 'SilentlyContinue'

# Schritt 1: GPU-Namen aus Win32_VideoController sammeln
$adapters = Get-CimInstance Win32_VideoController |
    Where-Object {
        $_.PNPDeviceID -like 'PCI*' -and
        $_.Name -notmatch 'Basic Render|Remote Display|Hyper-V|RDP|Mirror'
    }

# Schritt 2: Registry VRAM holen (64-bit sicher)
$regBase = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
$regKeys = Get-ChildItem $regBase -ErrorAction SilentlyContinue
$regVram = @{}  # DriverDesc -> VRAM bytes
foreach ($k in $regKeys) {
    $p = Get-ItemProperty $k.PSPath -ErrorAction SilentlyContinue
    if ($null -ne $p -and $null -ne $p.DriverDesc -and $null -ne $p.'HardwareInformation.qwMemorySize') {
        $regVram[$p.DriverDesc] = [int64]$p.'HardwareInformation.qwMemorySize'
    }
}

# Schritt 3: DeviceId -> GPU-Namen Mapping über VideoProcessor erstellen
# VideoProcessor enthält z.B. "AMD Radeon Graphics Processor (0x7550)"
$devidToName = @{}
foreach ($a in $adapters) {
    $processor = "$($a.VideoProcessor)".Trim()  # safe null→"" coercion; 'or' is not a PS operator
    if ($processor -match '\(0x([0-9a-fA-F]+)\)') {
        $devId = $matches[1].ToLower()
        $devidToName[$devId] = $a.Name.Trim()
    }
}

# Schritt 4: DedicatedUsage aus GPUAdapterPerformanceCounters holen mit Fallback
$counters = Get-CimInstance -Namespace root\cimv2 `
    -Query "SELECT Name, DedicatedUsage FROM Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory"

$results = @()
foreach ($cnt in $counters) {
    $counterName = ($cnt.Name -split '_phys')[0].Trim()
    $luidParts = $counterName -split '_'
    if ($luidParts.Count -lt 3) { continue }
    
    # LUID extrahieren – WICHTIG: den LETZTEN 0x-Teil nehmen!
    # Format: luid_0xXXXXXXXX_0xYYYYYYYY -> wir brauchen 0xYYYYYYYY
    $luidDev = ""
    for ($i = $luidParts.Count - 1; $i -ge 0; $i--) {
        $part = $luidParts[$i]
        if ($part -match '^0x([0-9a-fA-F]+)$') {
            $luidDev = $matches[1]
            break
        }
    }
    
    if (-not $luidDev) { continue }
    $luidDevLower = $luidDev.ToLower()
    
    # Versuche, GPU-Namen über LUID/DeviceId zu finden
    $ctrlName = $null
    
    # Methode 1: Direkter Match mit DeviceId
    if ($devidToName.ContainsKey($luidDevLower)) {
        $ctrlName = $devidToName[$luidDevLower]
    } else {
        # Methode 2: Vergleiche hex-Werte (LUID und DEV können unterschiedlich sein)
        try {
            $luidInt = [Convert]::ToInt64($luidDev, 16)
            foreach ($mapKey in $devidToName.Keys) {
                $devInt = [Convert]::ToInt64($mapKey, 16)
                if ($luidInt -eq $devInt) {
                    $ctrlName = $devidToName[$mapKey]
                    break
                }
            }
        } catch {}
    }
    
    # Fallback: Wenn kein LUID-Match, aber GPU mit hoher Usage vorhanden -> nimm sie
    if (-not $ctrlName) {
        $usageBytes = [int64]($cnt.DedicatedUsage -as [int64])
        if ($usageBytes -lt 0) { $usageBytes = 0 }
        $usedMB = $usageBytes / (1024 * 1024)
        # Wenn Usage > 100 MB, handelt es sich wahrscheinlich um die diskrete GPU
        if ($usedMB -gt 100) {
            foreach ($name in $devidToName.Values) {
                if ($name -like "*Radeon*" -or $name -like "*GeForce*" -or $name -like "*RTX*" -or $name -like "*GTX*") {
                    $ctrlName = $name
                    break
                }
            }
            # Wenn keine diskrete GPU im Match, nimm die erste nicht-virtuelle GPU
            if (-not $ctrlName -and $devidToName.Count -eq 1) {
                $ctrlName = $devidToName.Values[0]
            }
        }
    }
    
    if (-not $ctrlName) { continue }
    
    # Total VRAM aus Registry
    $vram = [int64]0
    if ($regVram.ContainsKey($ctrlName)) {
        $vram = $regVram[$ctrlName]
    }
    
    $usageBytes = [int64]($cnt.DedicatedUsage -as [int64])
    if ($usageBytes -lt 0) { $usageBytes = 0 }
    $totalMb = $vram / (1024 * 1024)
    $usedMb = $usageBytes / (1024 * 1024)
    $freeMb = [math]::Max(0, $totalMb - $usedMb)
    
    $results += [PSCustomObject]@{
        Name     = $ctrlName
        VRAM     = $vram
        FreeMB   = [int64]$freeMb
        UsedMB   = [int64]$usedMb
        PNP      = ""
    }
}

if ($results) {
    $results | ConvertTo-Json -Compress -Depth 3
} else {
    Write-Output "[]"
}
"""


def _detect_windows_gpus(skip_names: Optional[set] = None) -> List[GPUInfo]:
    """Enumerate every PCI video adapter on Windows via WMI + registry.

    Key fix vs the old code: reads ``HardwareInformation.qwMemorySize`` from
    the registry, which is 64-bit.  WMI's ``AdapterRAM`` is signed 32-bit and
    wraps on cards with > 4 GB of VRAM, so a 16 GB Radeon shows as 0 or
    garbage.

    Uses the native ``winreg``-based ``_get_vram_from_registry()`` helper when
    available (faster, no PowerShell overhead) and falls back to the PowerShell
    snippet for compatibility.

    VRAM free detection priority (updated for AMD RX 9000 / RDNA 5 compatibility):
      1. DedicatedUsage (WMI GPUAdapterMemory) → free = total - used
      2. DXGI/PowerShell (AMD RX 9000 Series fallback) → free = total - used
      3. AvailableVideoMemory (WMI VideoController) → direct free value
         (NOT used for AMD RX 9000 as it reports incorrectly ~4GB)
      4. Both unavailable → free_mb = 0 (unknown)

    ``skip_names`` is for de-duplicating against vendor-specific detectors
    (e.g. an RTX card already found via nvidia-smi shouldn't be re-added).
    """
    if platform.system() != "Windows":
        return []
    skip = {n.lower() for n in (skip_names or set())}

    # Echten belegten VRAM über WMI win32com auslesen (DedicatedUsage)
    vram_used_map: Dict[str, float] = _get_gpu_vram_used_via_wmi()
    # DXGI/PowerShell-Fallback für AMD RX 9000 Series (return: used_mb) und
    # freier VRAM über WMI (AvailableVideoMemory, bei AMD RX 9000 ungenau):
    # beide nur bei Bedarf abfragen. detect_system() läuft alle 6 s im GUI,
    # und der PowerShell-Start kostet 1-2 s, wenn WMI bereits alle Karten
    # abdeckt.
    _fallback_maps: Dict[str, Dict[str, float]] = {}

    def dxgi_used_map() -> Dict[str, float]:
        if "dxgi" not in _fallback_maps:
            _fallback_maps["dxgi"] = _get_gpu_vram_via_dxgi_powershell()
        return _fallback_maps["dxgi"]

    def vram_free_map() -> Dict[str, float]:
        if "free" not in _fallback_maps:
            _fallback_maps["free"] = _get_gpu_vram_free_via_wmi()
        return _fallback_maps["free"]

    # GPU-Auslastung (nur NVIDIA über nvidia-smi, schnell)
    # WMI-basierte Utilization-Erkennung kann langsam sein und wird übersprungen
    gpu_util_map: Dict[str, float] = _get_nvidia_gpu_utilization()

    # Try native winreg helper first (faster, no PowerShell overhead)
    registry_vram = _get_vram_from_registry()
    gpus: List[GPUInfo] = []

    if registry_vram:
        for name, vram_bytes in registry_vram.items():
            if name.lower() in skip:
                continue
            total_mb = vram_bytes // (1024 * 1024)
            # VRAM-Berechnung mit Priorität (angepasst für AMD RX 9000):
            # 1. DedicatedUsage (WMI GPUAdapterMemory) → free = total - used
            # 2. DXGI/PowerShell-Fallback (AMD RX 9000 Series) → free = total - used
            # 3. AvailableVideoMemory (WMI VideoController) → direkte freie Menge
            # 4. Beides nicht verfügbar → free_mb = 0 (unbekannt)
            if name.lower() in vram_used_map:
                used_mb = vram_used_map[name.lower()]
                free_mb = max(0, total_mb - int(used_mb))
            elif name.lower() in dxgi_used_map():
                # DXGI/PowerShell-Fallback (AMD RX 9000 Series)
                used_mb = dxgi_used_map()[name.lower()]
                free_mb = max(0, total_mb - int(used_mb))
            elif name.lower() in vram_free_map():
                # AvailableVideoMemory als letzte Option
                free_mb = int(min(vram_free_map()[name.lower()], total_mb))
            else:
                free_mb = 0
            # GPU-Auslastung holen
            gpu_util = gpu_util_map.get(name.lower(), 0.0)
            gpus.append(
                GPUInfo(
                    index=len(gpus),
                    name=name,
                    vendor=_vendor_from_name(name),
                    total_vram_mb=total_mb,
                    free_vram_mb=free_mb,
                    gpu_util_percent=gpu_util,
                    is_integrated=_infer_integrated_gpu(
                        name, _vendor_from_name(name), total_mb
                    ),
                    unified_memory=(
                        _infer_integrated_gpu(name, _vendor_from_name(name), total_mb)
                        is True
                    ),
                )
            )
        return gpus

    # Fallback: PowerShell-WMI-Ansatz
    out = _run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            _WIN_GPU_PS,
        ],
        timeout=12,
    )
    if not out:
        return []

    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict):
        data = [data]

    for d in data:
        name = (d.get("Name") or "").strip()
        if not name or name.lower() in skip:
            continue
        try:
            vram = int(d.get("VRAM") or 0)
        except (TypeError, ValueError):
            vram = 0
        if vram < 0:  # paranoia: 32-bit overflow
            vram = 0
        total_mb = vram // (1024 * 1024)

        # Verwende FreeMB aus PowerShell (berechnet als total - used) direkt,
        # da der PowerShell-Skript bereits DedicatedUsage korrekt verwendet
        ps_free = d.get("FreeMB")
        if ps_free is not None:
            try:
                free_mb = min(int(ps_free), total_mb)
            except (TypeError, ValueError):
                free_mb = 0
        # VRAM-Berechnung mit Priorität (wie oben)
        elif name.lower() in vram_used_map:
            used_mb = vram_used_map[name.lower()]
            free_mb = max(0, total_mb - int(used_mb))
        elif name.lower() in dxgi_used_map():
            used_mb = dxgi_used_map()[name.lower()]
            free_mb = max(0, total_mb - int(used_mb))
        elif name.lower() in vram_free_map():
            free_mb = int(min(vram_free_map()[name.lower()], total_mb))
        else:
            free_mb = 0
        gpus.append(
            GPUInfo(
                index=len(gpus),
                name=name,
                vendor=_vendor_from_name(name),
                total_vram_mb=total_mb,
                free_vram_mb=free_mb,
                gpu_util_percent=0.0,
                is_integrated=_infer_integrated_gpu(
                    name, _vendor_from_name(name), total_mb
                ),
                unified_memory=(
                    _infer_integrated_gpu(name, _vendor_from_name(name), total_mb)
                    is True
                ),
            )
        )
    return gpus


def _detect_linux_other_gpus(skip_names: Optional[set] = None) -> List[GPUInfo]:
    """Linux: catch GPUs that vendor/sysfs probes missed.

    Uses lspci for naming and PCI ids. VRAM stays 0 here; when a llama-server
    binary is available, detect_system() later fills total/free VRAM from its
    authoritative --list-devices output using fuzzy name matching.
    """
    if platform.system() != "Linux":
        return []
    skip = {n.lower() for n in (skip_names or set())}
    gpus: List[GPUInfo] = []
    seen_names: set = set()
    for slot, (name, dev_id) in _linux_lspci_gpu_map().items():
        lname = name.lower()
        if lname in skip or lname in seen_names:
            continue
        seen_names.add(lname)
        gpus.append(
            GPUInfo(
                index=len(gpus),
                name=name,
                vendor=_vendor_from_name(name),
                total_vram_mb=0,
                free_vram_mb=0,
                gpu_util_percent=0.0,
                pci_device_id=dev_id,
                is_integrated=_infer_integrated_gpu(
                    name, _vendor_from_name(name), 0, slot
                ),
                unified_memory=(
                    _infer_integrated_gpu(name, _vendor_from_name(name), 0, slot)
                    is True
                ),
            )
        )
    return gpus


def _detect_apple() -> List[GPUInfo]:
    if platform.system() != "Darwin":
        return []
    # Intel Macs also report hw.memsize, but do not have Apple-Silicon Metal
    # unified memory. Avoid fabricating an Apple GPU under Rosetta/Intel.
    machine = platform.machine().strip().lower()
    if machine not in {"arm64", "aarch64"}:
        return []

    out = _run(["sysctl", "-n", "hw.memsize"])
    if not out:
        return []
    try:
        mem_b = int(out.strip())
    except ValueError:
        return []

    # The CPU and Metal GPU share one physical pool. Total addressable memory
    # is hw.memsize, but free capacity is the live OS-available amount — never
    # the full installed memory. The exact Metal runtime report may tighten
    # this further later in detect_system().
    try:
        available_b = int(psutil.virtual_memory().available)
    except Exception:
        available_b = 0
    mem_mb = mem_b // (1024 * 1024)
    free_mb = max(0, min(mem_mb, available_b // (1024 * 1024)))
    name_out = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or ""
    label = f"Apple Silicon ({name_out.strip()})" if name_out else "Apple Silicon"
    return [
        GPUInfo(
            index=0,
            name=label,
            vendor="apple",
            total_vram_mb=mem_mb,
            free_vram_mb=free_mb,
            gpu_util_percent=0.0,
            unified_memory=True,
            is_integrated=True,
        )
    ]


def _detect_cpu_name() -> str:
    """Detect CPU name — best-effort, never raises."""
    try:
        if platform.system() == "Linux":
            try:
                with open("/proc/cpuinfo") as f:
                    for line in f:
                        if line.startswith("model name"):
                            return line.split(":", 1)[1].strip()
            except OSError:
                pass
        elif platform.system() == "Darwin":
            out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
            if out:
                return out.strip()
        elif platform.system() == "Windows":
            # Fallback: zuerst environment variable prüfen (schnell, kein subprocess)
            env_cpu = os.environ.get("AUTOTUNER_CPU_NAME", "")
            if env_cpu:
                return env_cpu
            # PowerShell-Command mit Timeout-Schutz
            try:
                out = _run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "(Get-CimInstance Win32_Processor).Name",
                    ],
                    timeout=5,
                )
                if out:
                    return out.strip()
            except Exception:
                pass
    except Exception:
        pass
    return platform.processor() or "Unknown CPU"


# ---------------------------------------------------------------------------
# Public API


def _filter_inference_gpus(
    gpus: List[GPUInfo],
) -> Tuple[List[GPUInfo], List[GPUInfo]]:
    """Split detected GPUs into (used for inference, ignored).

    Two-stage filter:

    Stage 1 — integrated-device gate:
      Confirmed shared-memory iGPUs/APUs are moved to ignored whenever at
      least one discrete peer exists. Integrated devices can report large
      shared-RAM totals, but discrete Intel Arc/AMD cards remain eligible;
      vendor alone is never used as the integrated-device test.

    Stage 2 — VRAM-ratio gate:
      Among the remaining (non-Intel) GPUs drop any that have less than
      one-third the VRAM of the largest card. This still catches tiny
      integrated or MXM GPUs (e.g. 2 GB) while correctly keeping a 16 GB
      card alongside a 32 GB card (16 × 3 = 48 ≥ 32 ✓).
      The old ½ threshold was too aggressive: 15.9 GB × 2 = 31.8 GB which
      is just below 32 GB, so the 9070 XT was incorrectly ignored.

    Also drops GPUs with 0 reported VRAM when at least one GPU has measured
    VRAM (those are usually iGPUs whose memory we couldn't read).
    """
    if len(gpus) < 2:
        return gpus, []

    measured = [g for g in gpus if g.total_vram_mb > 0]
    unmeasured = [g for g in gpus if g.total_vram_mb <= 0]

    # If we have at least one measured GPU, drop the unmeasured ones —
    # almost always iGPUs without registry VRAM info.
    if measured and unmeasured:
        kept_pool = measured
        ignored = list(unmeasured)
    else:
        kept_pool = list(gpus)
        ignored = []

    # Stage 1: ignore only CONFIRMED shared-memory integrated devices when a
    # discrete peer exists. The previous blanket Intel gate discarded Arc;
    # limiting this to Intel would still double-count AMD APU memory.
    discrete_peers = [g for g in kept_pool if g.is_integrated is not True]
    integrated_devices = [g for g in kept_pool if g.is_integrated is True]
    if discrete_peers and integrated_devices:
        ignored.extend(integrated_devices)
        kept_pool = [g for g in kept_pool if g not in integrated_devices]

    if len(kept_pool) < 2:
        return kept_pool, ignored

    # Stage 2: drop GPUs with less than 1/3 of the largest card's VRAM.
    sorted_g = sorted(kept_pool, key=lambda g: g.total_vram_mb, reverse=True)
    largest = sorted_g[0]
    used: List[GPUInfo] = [largest]
    for g in sorted_g[1:]:
        # Keep as a peer if it's at least one-third of the largest's VRAM.
        # Example: 9070 XT ~16 GB next to R9700 32 GB → 16×3=48 ≥ 32 ✓
        if g.total_vram_mb * 3 >= largest.total_vram_mb:
            used.append(g)
        else:
            ignored.append(g)
    return used, ignored


def _resolve_llama_binary(explicit: Optional[str]) -> Optional[str]:
    """Best-effort resolution of a runnable llama-server binary path.

    Used only to query the device order via ``--list-devices``. When
    *explicit* is given it is returned verbatim; otherwise we ask
    app_settings for the configured fork path and reuse auto_tuner's
    resolver. Every step is guarded — detection must never fail because
    the binary could not be located (we simply fall back to vulkaninfo).
    """
    if explicit:
        return explicit
    try:
        import app_settings  # lazy: avoids import cycle with auto_tuner
        from auto_tuner import _resolve_server_binary

        fork = app_settings.get_fork_path()
        if fork:
            cand = _resolve_server_binary(str(Path(fork) / "llama-server"))
            if cand and Path(cand).is_file():
                return cand
        cand = _resolve_server_binary("llama-server")
        if cand and Path(cand).is_file():
            return cand
    except Exception:
        return None
    return None


def _detect_llama_device_order(binary: Optional[str]) -> List[str]:
    """Return GPU names in llama.cpp's backend enumeration order (lowercased).

    Runs ``<binary> --list-devices`` and parses the device table. This is
    the AUTHORITATIVE order that llama.cpp's GGML backend uses for
    ``--main-gpu``, ``--tensor-split`` and the ``GGML_VK_VISIBLE_DEVICES`` /
    ``HIP_VISIBLE_DEVICES`` env vars — far more reliable than vulkaninfo,
    because it is the exact binary that will run inference (so the index a
    name maps to here is the index llama-server will honour).

    Expected output (Vulkan build), names appear after "BackendN:":

        Available devices:
          Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15416 MiB free)
          Vulkan1: AMD Radeon AI PRO R9700 (32624 MiB, 31704 MiB free)
          Vulkan2: Intel(R) Graphics (...)

    Returns an empty list when the binary is missing, errors, or its
    output can't be parsed.

    Thin ordered-names view over :func:`_detect_llama_devices` (which is
    the full table including per-device VRAM).
    """
    _authoritative, records = _probe_llama_devices(binary)
    return [record.name for record in records]


@dataclass(frozen=True)
class _LlamaDeviceRecord:
    """One backend-qualified row from ``llama-server --list-devices``."""

    backend: str
    index: int
    name: str
    total_mb: int = 0
    free_mb: int = 0

    @property
    def identifier(self) -> str:
        return f"{self.backend}{self.index}"

    def legacy_tuple(self) -> Tuple[int, str, int, int]:
        return (self.index, self.name, self.total_mb, self.free_mb)


def _probe_llama_devices(
    binary: Optional[str],
) -> Tuple[bool, List[_LlamaDeviceRecord]]:
    """Probe backend-qualified devices from the exact inference binary.

    The boolean is true only when the output is authoritative: at least one
    device row parsed, or the binary explicitly printed an empty ``Available
    devices`` table (the normal CPU-only result). Rows without a memory suffix
    are retained so Metal/SYCL/OpenVINO backend identity is not discarded.
    """
    if not binary:
        return False, []
    out = _run([binary, "--list-devices"], timeout=15)
    if out is None:
        return False, []

    line_pat = re.compile(
        r"^\s*([A-Za-z][A-Za-z0-9]*?)(\d+):\s*(.+?)\s*$",
        re.MULTILINE,
    )
    mem_pat = re.compile(
        r"\s*\(\s*(\d+)\s*(MiB|MB|GiB|GB)\s*,\s*"
        r"(\d+)\s*(MiB|MB|GiB|GB)\s*free\s*\)\s*$"
    )

    def _to_mb(value: int, unit: str) -> int:
        return value * 1024 if unit in ("GiB", "GB") else value

    records: List[_LlamaDeviceRecord] = []
    for match in line_pat.finditer(out):
        backend = match.group(1)
        try:
            idx = int(match.group(2))
        except ValueError:
            continue
        raw_name = match.group(3).strip()
        total_mb = 0
        free_mb = 0
        mem = mem_pat.search(raw_name)
        if mem:
            raw_name = raw_name[: mem.start()].strip()
            total_mb = _to_mb(int(mem.group(1)), mem.group(2))
            free_mb = min(total_mb, _to_mb(int(mem.group(3)), mem.group(4)))
        name = raw_name.lower()
        if name:
            records.append(
                _LlamaDeviceRecord(
                    backend=backend,
                    index=idx,
                    name=name,
                    total_mb=total_mb,
                    free_mb=free_mb,
                )
            )

    authoritative = bool(records) or "available devices" in out.lower()
    return authoritative, records


def _detect_llama_devices(
    binary: Optional[str],
) -> List[Tuple[int, str, int, int]]:
    """Return the legacy memory-bearing device table from ``--list-devices``.

    Backend-qualified parsing lives in :func:`_probe_llama_devices`; this view
    remains tuple-compatible for existing callers and diagnostics.
    """
    _authoritative, records = _probe_llama_devices(binary)
    devices = [r.legacy_tuple() for r in records if r.total_mb > 0]
    devices.sort(key=lambda t: t[0])
    return devices


def _map_gpus_to_llama_devices(
    gpus: List["GPUInfo"], devices: List[Tuple[int, str, int, int]]
) -> Dict[int, Tuple[int, str, int, int]]:
    """Map each GPU (by ``id()``) onto exactly one ``--list-devices`` entry.

    Matching order, per GPU:
      1. **Name match** via :func:`_best_gpu_name_match` — handles Windows
         driver strings, Linux lspci marketing names and Mesa's
         "… (RADV NAVI48)" suffixes.
      2. **Total-VRAM match** — when the name can't be matched (Mesa
         reporting a generic "AMD Radeon Graphics" for a card it doesn't
         know yet), the physical VRAM size is the next-best physical
         identity. Only applied when it is UNAMBIGUOUS: exactly one
         unclaimed device within a ±6 % / ±512 MB tolerance of the GPU's
         detected total.
      3. **Elimination** — if after passes 1+2 exactly one GPU is still
         unmapped and exactly one device is unclaimed, pair them.

    Every device is claimed at most once (two identically-NAMED RADV cards
    can no longer both resolve to device 0). Returns ``{id(gpu): device}``
    for every GPU that could be mapped; unmapped GPUs are absent.
    """
    mapping: Dict[int, Tuple[int, str, int, int]] = {}
    if not gpus or not devices:
        return mapping

    claimed: set = set()
    dev_names = [d[1] for d in devices]

    # Pass 1: name match (skip devices already claimed by an earlier GPU —
    # prevents duplicate names from double-assigning the same index).
    unmatched: List[GPUInfo] = []
    for gpu in gpus:
        idx = _best_gpu_name_match(gpu.name, dev_names)
        if idx is not None and devices[idx][0] not in claimed:
            mapping[id(gpu)] = devices[idx]
            claimed.add(devices[idx][0])
        else:
            unmatched.append(gpu)

    # Pass 2: unambiguous total-VRAM match for the leftovers.
    still_unmatched: List[GPUInfo] = []
    for gpu in unmatched:
        if gpu.total_vram_mb <= 0:
            still_unmatched.append(gpu)
            continue
        tol = max(512, int(gpu.total_vram_mb * 0.06))
        cands = [
            d
            for d in devices
            if d[0] not in claimed and abs(d[2] - gpu.total_vram_mb) <= tol
        ]
        if len(cands) == 1:
            mapping[id(gpu)] = cands[0]
            claimed.add(cands[0][0])
        else:
            still_unmatched.append(gpu)

    # Pass 3: elimination — one GPU left, one device left.
    if len(still_unmatched) == 1:
        leftover = [d for d in devices if d[0] not in claimed]
        if len(leftover) == 1:
            mapping[id(still_unmatched[0])] = leftover[0]
    return mapping


def _detect_llama_device_vram(
    binary: Optional[str],
) -> Dict[str, Tuple[int, int]]:
    """Return ``{gpu_name_lower: (total_mb, free_mb)}`` from ``--list-devices``.

    Thin name-keyed view over :func:`_detect_llama_devices`, kept for
    callers that only need per-name VRAM. NOTE: two devices with identical
    names collapse to one key here — order-sensitive callers must use
    :func:`_detect_llama_devices` / :func:`_map_gpus_to_llama_devices`.
    """
    result: Dict[str, Tuple[int, int]] = {}
    for _idx, name, total_mb, free_mb in _detect_llama_devices(binary):
        result[name] = (total_mb, free_mb)
    return result


def _detect_vulkan_device_order() -> List[str]:
    """Return GPU display names in Vulkan / HIP enumeration order (lowercased).

    On AMD Windows, the order in which Vulkan enumerates physical devices
    matches the HIP device indices used by llama.cpp.  The Windows device
    manager / registry order often differs, which is why `system.gpus`
    positions cannot be used directly as `--main-gpu` or `--tensor-split`
    indices on multi-AMD-GPU Windows systems.

    Uses ``vulkaninfo`` (shipped with the Vulkan SDK).
    Returns an empty list when the tool is unavailable or fails.
    """
    # JSON form (Vulkan SDK ≥ 1.3 — clean, stable). On Linux, retry with
    # DISPLAY/WAYLAND_DISPLAY cleared when launched from a service/root shell
    # that has stale GUI auth; vulkaninfo can still enumerate devices headless.
    out = _run(["vulkaninfo", "--json"], timeout=10)
    if not out and platform.system() == "Linux":
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        out = _run(["vulkaninfo", "--json"], timeout=10, env=env)
    if out:
        try:
            start = out.find("{")
            if start >= 0:
                data = json.loads(out[start:])
                names: List[str] = []
                for dev in data.get("ArrayOfVkPhysicalDeviceProperties", []):
                    props = (
                        dev.get("VkPhysicalDeviceProperties")
                        or dev.get("properties")
                        or {}
                    )
                    name = props.get("deviceName", "").strip()
                    if name:
                        names.append(name.lower())
                if names:
                    return names
        except Exception:
            pass

    # Plain-text fallback (older vulkaninfo versions)
    out = _run(["vulkaninfo"], timeout=12)
    if not out and platform.system() == "Linux":
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        out = _run(["vulkaninfo"], timeout=12, env=env)
    if not out:
        return []
    names = []
    seen: set = set()
    for line in out.splitlines():
        stripped = line.strip()
        # Lines like: "deviceName     = AMD Radeon RX 9070 XT"
        if "deviceName" in stripped and "=" in stripped:
            name = stripped.split("=", 1)[1].strip()
            lname = name.lower()
            if name and lname not in seen:
                seen.add(lname)
                names.append(lname)
    return names


_GPU_GENERIC_TOKENS = {
    "advanced",
    "amd",
    "ati",
    "compatible",
    "controller",
    "corporation",
    "devices",
    "geforce",
    "graphics",
    "gpu",
    "inc",
    "intel",
    "micro",
    "navi",
    "nvidia",
    "processor",
    "radeon",
    "series",
    "the",
}


def _gpu_match_tokens(name: str) -> set:
    tokens = set(re.findall(r"[a-z0-9]+", name.lower()))
    # Drop short family tokens like RDNA generation "48". They are useful for
    # marketing, but not unique enough to distinguish RX 9070 XT from R9700.
    return {t for t in tokens if t not in _GPU_GENERIC_TOKENS and len(t) > 2}


def _best_gpu_name_match(gpu_name: str, candidate_names: List[str]) -> Optional[int]:
    """Return the best candidate index for a GPU display name.

    Handles Linux lspci marketing strings such as
    ``Navi 48 [Radeon RX 9070/9070 XT/9070 GRE]`` matching llama.cpp's shorter
    ``AMD Radeon RX 9070 XT`` output, without requiring every lspci token to
    appear in the runtime name.
    """
    gpu_lower = gpu_name.lower()
    for i, cand in enumerate(candidate_names):
        cand_lower = cand.lower()
        if gpu_lower in cand_lower or cand_lower in gpu_lower:
            return i

    gpu_tokens = _gpu_match_tokens(gpu_name)
    if not gpu_tokens:
        return None
    gpu_digit_tokens = {t for t in gpu_tokens if any(ch.isdigit() for ch in t)}

    best_idx: Optional[int] = None
    best_score = 0
    for i, cand in enumerate(candidate_names):
        cand_tokens = _gpu_match_tokens(cand)
        overlap = gpu_tokens & cand_tokens
        if not overlap:
            continue
        cand_digit_tokens = {t for t in cand_tokens if any(ch.isdigit() for ch in t)}
        if (
            gpu_digit_tokens
            and cand_digit_tokens
            and not (gpu_digit_tokens & cand_digit_tokens)
        ):
            continue
        score = len(overlap) * 2 + len(gpu_digit_tokens & cand_digit_tokens)
        if score > best_score:
            best_score = score
            best_idx = i
    return best_idx if best_score > 0 else None


def _match_gpu_to_vulkan(gpu_name: str, vulkan_names: List[str]) -> Optional[int]:
    """Return the Vulkan device index that best matches *gpu_name*, or None."""
    return _best_gpu_name_match(gpu_name, vulkan_names)


def _get_pci_device_ids() -> Dict[str, int]:
    """Return mapping of GPU name (lowercased) → PCI device ID (int).

    The PCI device ID is the stable physical identity of a card and is the
    one value that is identical across OS-side enumeration and Vulkan's
    per-device ``deviceID``.  We use it to map detected GPUs onto the
    llama.cpp/Vulkan device index without depending on enumeration order.

    Windows source: ``Win32_VideoController.VideoProcessor`` / PNPDeviceID.
    Linux source: ``lspci -nnmm`` or DRM sysfs ``device`` files.
    """
    result: Dict[str, int] = {}
    if platform.system() == "Linux":
        for lname, ldev_id in _linux_lspci_gpu_map().values():
            if ldev_id is not None:
                result[lname.lower()] = ldev_id
        return result
    if platform.system() != "Windows":
        return result
    try:
        import pythoncom
        import win32com.client
    except ImportError:
        return result
    try:
        pythoncom.CoInitialize()
        wmi = win32com.client.GetObject("winmgmts:\\\\root\\\\cimv2")
        for vc in wmi.ExecQuery(
            "SELECT Name, VideoProcessor, PNPDeviceID FROM Win32_VideoController"
        ):
            name = (getattr(vc, "Name", "") or "").strip()
            if not name:
                continue
            dev_id: Optional[int] = None
            # Primary: PCI device ID from the VideoProcessor "(0x7550)" suffix.
            processor = (getattr(vc, "VideoProcessor", "") or "").strip()
            m = re.search(r"\(0x([0-9a-fA-F]+)\)", processor)
            if m:
                try:
                    dev_id = int(m.group(1), 16)
                except ValueError:
                    dev_id = None
            # Fallback: parse DEV_7550 out of the PNPDeviceID.
            if dev_id is None:
                pnp = getattr(vc, "PNPDeviceID", "") or ""
                m = re.search(r"DEV_([0-9A-Fa-f]{4})", pnp)
                if m:
                    try:
                        dev_id = int(m.group(1), 16)
                    except ValueError:
                        dev_id = None
            if dev_id is not None:
                result[name.lower()] = dev_id
    except Exception:
        pass
    finally:
        try:
            pythoncom.CoUninitialize()
        except Exception:
            pass
    return result


def _detect_vulkan_summary() -> List[Tuple[int, str, Optional[int]]]:
    """Parse ``vulkaninfo --summary`` → list of (vulkan_index, name, device_id).

    This is the modern, stable vulkaninfo output (Vulkan SDK ≥ 1.3) and the
    format actually produced on this system. Each GPU appears as a ``GPUn:``
    block with ``deviceName`` and ``deviceID`` lines, in Vulkan enumeration
    order — which is identical to the order llama.cpp's Vulkan backend uses.

    Crucially this gives us the per-index ``deviceID`` (e.g. 0x7550), letting
    us match Vulkan devices to Windows GPUs by *physical PCI id* rather than
    by name or by (mismatched) registry position.

    Returns an empty list when vulkaninfo is unavailable or unparsable.
    """
    out = _run(["vulkaninfo", "--summary"], timeout=12)
    if not out and platform.system() == "Linux":
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        out = _run(["vulkaninfo", "--summary"], timeout=12, env=env)
    if not out:
        return []
    devices: List[Tuple[int, str, Optional[int]]] = []
    cur_idx: Optional[int] = None
    cur_name: str = ""
    cur_devid: Optional[int] = None

    def _flush() -> None:
        nonlocal cur_idx, cur_name, cur_devid
        if cur_idx is not None and cur_name:
            devices.append((cur_idx, cur_name.lower(), cur_devid))
        cur_idx, cur_name, cur_devid = None, "", None

    # "GPU0:" / "GPU1:" headers start a new device block. Inside a block we
    # collect deviceName + deviceID. (The instance/extension sections above
    # the Devices list contain neither, so they're naturally skipped.)
    re_gpu = re.compile(r"^\s*GPU(\d+)\s*:", re.IGNORECASE)
    re_name = re.compile(r"deviceName\s*=\s*(.+?)\s*$")
    re_devid = re.compile(r"deviceID\s*=\s*0x([0-9a-fA-F]+)")
    for line in out.splitlines():
        gm = re_gpu.match(line)
        if gm:
            _flush()
            try:
                cur_idx = int(gm.group(1))
            except ValueError:
                cur_idx = None
            continue
        if cur_idx is None:
            continue
        nm = re_name.search(line)
        if nm and not cur_name:
            cur_name = nm.group(1).strip()
            continue
        dm = re_devid.search(line)
        if dm and cur_devid is None:
            try:
                cur_devid = int(dm.group(1), 16)
            except ValueError:
                cur_devid = None
    _flush()
    devices.sort(key=lambda t: t[0])
    return devices


def _assign_hip_indices(gpus: List[GPUInfo], llama_binary: Optional[str]) -> None:
    """Resolve selected-runtime device identities (mutates ``gpus``).

    ``hip_index`` is a legacy field name; the authoritative source is now the
    exact binary's backend-qualified ``--list-devices`` table. Vulkan PCI/name
    probing is used only when that runtime probe is unavailable, never ahead
    of CUDA/HIP/SYCL/Metal/OpenVINO enumeration.
    """
    if not gpus:
        return

    authoritative, records = _probe_llama_devices(llama_binary)
    if records:
        devices = [record.legacy_tuple() for record in records]
        mapped = _map_gpus_to_llama_devices(gpus, devices)
        by_key = {(record.index, record.name): record for record in records}
        for gpu in gpus:
            dev = mapped.get(id(gpu))
            if dev is None:
                continue
            record = by_key.get((dev[0], dev[1]))
            gpu.hip_index = dev[0]
            if record is not None:
                gpu.runtime_backend = record.backend
                gpu.runtime_device = record.identifier
        # A successful exact-runtime table is authoritative even when it lists
        # only a subset of OS-visible accelerators. Do not assign unrelated
        # Vulkan indices to devices this binary cannot use.
        if authoritative:
            return
    elif authoritative:
        # Explicitly empty table = CPU-only runtime.
        return

    # Fallback for old/unprobeable Vulkan/HIP builds. PCI device ID is the
    # strongest physical identity; name order is the final resort. Backend is
    # intentionally left unknown so tuner.py emits conservative selectors for
    # every plausible vendor backend rather than assuming Vulkan.
    vk_summary = _detect_vulkan_summary()
    devid_to_idx: Dict[int, int] = {
        devid: idx for (idx, _name, devid) in vk_summary if devid is not None
    }
    summary_names: List[str] = [name for (_idx, name, _d) in vk_summary]

    for gpu in gpus:
        if gpu.hip_index is not None:
            continue
        if gpu.pci_device_id is not None and gpu.pci_device_id in devid_to_idx:
            gpu.hip_index = devid_to_idx[gpu.pci_device_id]

    legacy_names = summary_names or _detect_vulkan_device_order()
    taken = {g.hip_index for g in gpus if g.hip_index is not None}
    for gpu in gpus:
        if gpu.hip_index is not None:
            continue
        idx = _match_gpu_to_vulkan(gpu.name, legacy_names)
        if idx is not None and idx not in taken:
            gpu.hip_index = idx
            taken.add(idx)


_DETECT_LOCK = threading.Lock()


def detect_system(llama_binary: Optional[str] = None) -> SystemInfo:
    """Detect everything in one call. Best-effort; never raises.

    Serialized: the GUI probes from a background timer and again on Launch,
    and two simultaneous WMI/COM sessions on Windows have crashed the
    process. The second caller waits for the first probe instead.
    """
    with _DETECT_LOCK:
        return _detect_system_locked(llama_binary)


def _detect_system_locked(llama_binary: Optional[str] = None) -> SystemInfo:
    """Detect everything in one call. Best-effort; never raises.

    Every sub-detection step is wrapped in try/except so that a failure
    in one component (e.g. nvidia-smi timeout) does not break the entire
    detection pipeline.

    *llama_binary* optionally points at a llama-server/llama-cli binary
    used to query the authoritative GPU enumeration order via
    ``--list-devices`` (Windows multi-GPU). When omitted it is resolved
    automatically from the configured fork path.
    """
    try:
        vm = psutil.virtual_memory()
    except Exception:
        vm = None  # will be handled below

    # --- GPU detection (each vendor independently protected) ---
    raw: List[GPUInfo] = []
    # Detector of origin per entry (by object id). One detector never reports
    # the same physical card twice, so the duplicate merge below only pairs
    # entries from DIFFERENT detectors (e.g. rocm-smi + DRM sysfs).
    origins: Dict[int, int] = {}
    for origin, detector in enumerate(
        (_detect_nvidia, _detect_amd_rocm, _detect_apple)
    ):
        try:
            found = list(detector())
        except Exception:
            continue
        for g in found:
            origins[id(g)] = origin
        raw.extend(found)

    # OS-specific catch-all detectors fill in whatever the vendor-specific
    # ones missed (Windows: AMD without ROCm, Intel Arc; Linux: DRM/sysfs for
    # new AMD cards plus lspci names for devices without measurable VRAM).
    found_names = {g.name.lower() for g in raw}
    for origin, detector in enumerate(
        (
            _detect_windows_gpus,
            _detect_linux_drm_gpus,
            _detect_linux_other_gpus,
        ),
        start=3,
    ):
        try:
            found = list(detector(skip_names=found_names))
        except Exception:
            continue
        for g in found:
            origins[id(g)] = origin
        raw.extend(found)
        found_names = {g.name.lower() for g in raw}

    # Merge duplicate detections (e.g. rocm-smi + DRM sysfs for the same Linux
    # card). Prefer entries that have measured VRAM/utilization and keep any
    # PCI id found by the catch-all detector.
    merged: List[GPUInfo] = []
    merged_origins: List[int] = []
    for g in raw:
        origin = origins.get(id(g), -1)
        match_idx: Optional[int] = None
        # Only entries from another detector can describe the same card. Two
        # cards from ONE detector (RTX 3060 + RTX 3060 Ti, RX 9070 + RX 9070
        # XT) must never collapse into one entry via the substring match, and
        # two different PCI device ids are never the same card.
        candidates = [
            i
            for i, old in enumerate(merged)
            if merged_origins[i] != origin
            and not (
                old.pci_device_id is not None
                and g.pci_device_id is not None
                and old.pci_device_id != g.pci_device_id
            )
        ]
        if g.pci_device_id is not None:
            for i in candidates:
                if merged[i].pci_device_id == g.pci_device_id:
                    match_idx = i
                    break
        if match_idx is None and candidates:
            found = _best_gpu_name_match(g.name, [merged[i].name for i in candidates])
            if found is not None:
                match_idx = candidates[found]
        if match_idx is None:
            merged.append(g)
            merged_origins.append(origin)
            continue
        old = merged[match_idx]
        if old.total_vram_mb <= 0 and g.total_vram_mb > 0:
            old.total_vram_mb = g.total_vram_mb
            old.free_vram_mb = g.free_vram_mb
        elif g.free_vram_mb > old.free_vram_mb and g.total_vram_mb >= old.total_vram_mb:
            old.total_vram_mb = g.total_vram_mb
            old.free_vram_mb = g.free_vram_mb
        if old.gpu_util_percent <= 0 and g.gpu_util_percent > 0:
            old.gpu_util_percent = g.gpu_util_percent
        if old.pci_device_id is None:
            old.pci_device_id = g.pci_device_id
        if old.vendor == "unknown" and g.vendor != "unknown":
            old.vendor = g.vendor
        if old.is_integrated is None:
            old.is_integrated = g.is_integrated
        old.unified_memory = old.unified_memory or g.unified_memory
    raw = merged

    # Re-index in detection order for stable display. NOTE: g.index is the
    # Windows registry / detection order and is used ONLY for display and for
    # the WMI/LUID VRAM lookups (which are keyed by name, not by this index).
    # It MUST NOT be used as a llama.cpp device index — see hip_index below.
    for i, g in enumerate(raw):
        g.index = i

    # Attach the stable PCI device ID to each GPU (Windows). This is the
    # Rosetta Stone for the hip_index resolution below — it lets us map a
    # Windows-enumerated card onto its Vulkan index by *physical identity*
    # rather than by the (differing) registry vs Vulkan ordering.
    try:
        pci_ids = _get_pci_device_ids()
        if pci_ids:
            for g in raw:
                if g.pci_device_id is None:
                    g.pci_device_id = pci_ids.get(g.name.lower())
    except Exception:
        pass

    # --- Exact selected-runtime device table -------------------------------
    # Preserve backend identity and use the binary's own enumeration BEFORE
    # any Vulkan fallback. This makes CUDA/HIP/SYCL/Metal indices authoritative
    # and intersects OS-visible GPUs with what the chosen executable can use.
    llama_bin = _resolve_llama_binary(llama_binary)
    runtime_authoritative = False
    runtime_mapped_ids: set[int] = set()
    try:
        runtime_authoritative, records = _probe_llama_devices(llama_bin)
        if records:
            devices = [record.legacy_tuple() for record in records]
            mapped = _map_gpus_to_llama_devices(raw, devices)
            by_key = {(record.index, record.name): record for record in records}
            shared_available_mb = (
                int(vm.available // (1024 * 1024)) if vm is not None else 0
            )
            mapped_record_keys: set[Tuple[int, str]] = set()
            for g in raw:
                dev = mapped.get(id(g))
                if dev is None:
                    continue
                runtime_mapped_ids.add(id(g))
                mapped_record_keys.add((dev[0], dev[1]))
                record = by_key.get((dev[0], dev[1]))
                g.hip_index = dev[0]
                if record is not None:
                    g.runtime_backend = record.backend
                    g.runtime_device = record.identifier
                if dev[2] > 0:
                    g.total_vram_mb = dev[2]
                    g.free_vram_mb = dev[3]
                if g.unified_memory and shared_available_mb > 0:
                    # Runtime "free" can be a Metal recommended working-set
                    # limit rather than live host availability. The shared
                    # pool cannot exceed what the OS currently has available.
                    g.free_vram_mb = min(g.free_vram_mb, shared_available_mb)

            # Some whole-graph backends do not expose a physical adapter name.
            # b10441 OpenVINO, for example, reports "OPENVINO0: OpenVINO
            # Runtime" with host-memory capacity. Preserve such authoritative
            # accelerator records as synthetic unified-memory devices instead
            # of intersecting them away and forcing -ngl 0 (which would disable
            # the backend AutoTuner is meant to launch).
            for record in records:
                key = (record.index, record.name)
                if key in mapped_record_keys or record.total_mb <= 0:
                    continue
                backend_l = record.backend.lower()
                if backend_l.startswith(("cpu", "rpc")):
                    continue
                vendor = _vendor_from_name(record.name)
                if vendor == "unknown":
                    if backend_l.startswith("cuda"):
                        vendor = "nvidia"
                    elif backend_l.startswith(("sycl", "openvino")):
                        vendor = "intel"
                integrated = _infer_integrated_gpu(record.name, vendor, record.total_mb)
                unified = (
                    backend_l.startswith(("metal", "openvino")) or integrated is True
                )
                free_mb = record.free_mb
                if unified and shared_available_mb > 0:
                    free_mb = min(free_mb, shared_available_mb)
                synthetic_name = (
                    "OpenVINO Runtime"
                    if backend_l.startswith("openvino")
                    else record.name
                )
                synthetic = GPUInfo(
                    index=record.index,
                    name=synthetic_name,
                    vendor=vendor,
                    total_vram_mb=record.total_mb,
                    free_vram_mb=free_mb,
                    hip_index=record.index,
                    runtime_backend=record.backend,
                    runtime_device=record.identifier,
                    unified_memory=unified,
                    is_integrated=integrated,
                )
                raw.append(synthetic)
                runtime_mapped_ids.add(id(synthetic))
    except Exception:
        runtime_authoritative = False
        runtime_mapped_ids.clear()

    if runtime_authoritative:
        supported = [g for g in raw if id(g) in runtime_mapped_ids]
        unsupported = [g for g in raw if id(g) not in runtime_mapped_ids]
        used, ignored = _filter_inference_gpus(supported)
        ignored.extend(unsupported)
    else:
        used, ignored = _filter_inference_gpus(raw)
        try:
            if (len(used) + len(ignored)) > 1:
                _assign_hip_indices(list(used) + list(ignored), llama_bin)
        except Exception:
            pass  # non-fatal — index remains unknown, tuner stays conservative
    os_name = f"{platform.system()} {platform.release()}"

    try:
        cpu_name = _detect_cpu_name()
    except Exception:
        cpu_name = "Unknown CPU"

    try:
        cpu_cores_physical = psutil.cpu_count(logical=False) or 1
    except Exception:
        cpu_cores_physical = 1

    try:
        cpu_cores_logical = psutil.cpu_count(logical=True) or 1
    except Exception:
        cpu_cores_logical = 1

    if vm is not None:
        total_ram_gb = vm.total / (1024**3)
        free_ram_gb = vm.available / (1024**3)
    else:
        total_ram_gb = 0.0
        free_ram_gb = 0.0

    return SystemInfo(
        os_name=os_name,
        cpu_name=cpu_name,
        cpu_cores_physical=cpu_cores_physical,
        cpu_cores_logical=cpu_cores_logical,
        total_ram_gb=total_ram_gb,
        free_ram_gb=free_ram_gb,
        gpus=used,
        ignored_gpus=ignored,
    )


def format_system(info: SystemInfo) -> str:
    """Human-readable summary, used for the menu header."""
    lines = [
        f"OS:   {info.os_name}",
        f"CPU:  {info.cpu_name} ({info.cpu_cores_physical}C/{info.cpu_cores_logical}T)",
    ]
    if info.has_unified_memory:
        shared_free_gb = min(info.free_ram_gb, info.free_vram_gb)
        lines.append(
            f"MEM:  {info.total_ram_gb:.1f} GB unified, "
            f"{shared_free_gb:.1f} GB accelerator-addressable/available "
            "(CPU + GPU shared)"
        )
    else:
        lines.append(
            f"RAM:  {info.total_ram_gb:.1f} GB total, {info.free_ram_gb:.1f} GB free"
        )
    if info.gpus:
        for g in info.gpus:
            tag = f"[{g.vendor}]"
            if g.total_vram_mb > 0:
                backend = f", {g.runtime_backend}" if g.runtime_backend else ""
                if g.unified_memory:
                    lines.append(
                        f"GPU{g.index}: {tag} {g.name} (unified/shared memory{backend})"
                    )
                else:
                    lines.append(
                        f"GPU{g.index}: {tag} {g.name} "
                        f"({g.total_vram_gb:.1f} GB total, "
                        f"{g.free_vram_gb:.1f} GB free{backend})"
                    )
            else:
                lines.append(f"GPU{g.index}: {tag} {g.name} (VRAM unknown)")
    else:
        lines.append("GPU:  none detected (CPU-only inference)")

    for g in info.ignored_gpus:
        size = f"{g.total_vram_gb:.1f} GB" if g.total_vram_mb > 0 else "VRAM unknown"
        lines.append(
            f"      (not used by selected runtime: [{g.vendor}] {g.name}, {size})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Storage hierarchy detection for GGUF model paths
# (GPU VRAM -> System RAM -> NVMe/SSD -> Archive HDD / Network / Removable)
# ---------------------------------------------------------------------------

_NETWORK_FS_TYPES = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb",
        "smb3",
        "smbfs",
        "afpfs",
        "fuse.sshfs",
        "fuse.rclone",
        "fuse.s3fs",
        "davfs",
        "9p",
        "ceph",
        "glusterfs",
    }
)


@dataclass(frozen=True)
class StorageInfo:
    """Storage tier and capacity metadata for a GGUF model's backing volume."""

    mount_point: str = ""
    tier: str = (
        "unknown"  # "nvme" | "ssd" | "hdd" | "network" | "removable" | "unknown"
    )
    free_gb: float = 0.0
    total_gb: float = 0.0
    is_system_drive: bool = False
    device_name: str = ""

    @property
    def suitable_for_moe_host_cache(self) -> bool:
        """Only fast local NVMe/SSD volumes qualify for automatic disk-backed MoE cache."""
        return self.tier in {"nvme", "ssd"}


_STORAGE_CACHE_LOCK = threading.Lock()
_WINDOWS_DRIVE_STORAGE_CACHE: Optional[Dict[str, Tuple[str, str]]] = None
_POSIX_MOUNT_STORAGE_CACHE: Dict[str, Tuple[str, str]] = {}


def clear_storage_detection_cache() -> None:
    """Reset cached drive-tier probes (used by unit tests and hardware refresh)."""
    global _WINDOWS_DRIVE_STORAGE_CACHE
    with _STORAGE_CACHE_LOCK:
        _WINDOWS_DRIVE_STORAGE_CACHE = None
        _POSIX_MOUNT_STORAGE_CACHE.clear()


def _probe_windows_drive_tiers() -> Dict[str, Tuple[str, str]]:
    """Return ``{drive_letter_upper: (tier, friendly_name)}`` via Windows Storage CIM."""
    global _WINDOWS_DRIVE_STORAGE_CACHE
    with _STORAGE_CACHE_LOCK:
        if _WINDOWS_DRIVE_STORAGE_CACHE is not None:
            return dict(_WINDOWS_DRIVE_STORAGE_CACHE)
    result: Dict[str, Tuple[str, str]] = {}
    if platform.system() != "Windows":
        return result
    ps_script = (
        "$disks = @{}; "
        "Get-PhysicalDisk -ErrorAction SilentlyContinue | ForEach-Object { "
        "  $disks[[string]$_.DeviceId] = $_ "
        "}; "
        "$out = @(); "
        "Get-Partition -ErrorAction SilentlyContinue | Where-Object { $_.DriveLetter } | ForEach-Object { "
        "  $d = $disks[[string]$_.DiskNumber]; "
        "  $out += [PSCustomObject]@{ "
        "    letter = [string]$_.DriveLetter; "
        "    media = if ($d) { [string]$d.MediaType } else { '' }; "
        "    bus = if ($d) { [string]$d.BusType } else { '' }; "
        "    name = if ($d) { [string]$d.FriendlyName } else { '' } "
        "  } "
        "}; "
        "$out | ConvertTo-Json -Compress"
    )
    try:
        kwargs: Dict[str, object] = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        cp = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
            **kwargs,  # type: ignore[arg-type]
        )
        raw = (cp.stdout or "").strip()
        if cp.returncode == 0 and raw:
            parsed = json.loads(raw)
            rows = parsed if isinstance(parsed, list) else [parsed]
            for row in rows:
                if not isinstance(row, dict):
                    continue
                letter = str(row.get("letter") or "").strip().upper()[:1]
                if not letter:
                    continue
                media = str(row.get("media") or "").strip().lower()
                bus = str(row.get("bus") or "").strip().lower()
                name = str(row.get("name") or "").strip()
                if bus == "nvme" or "nvme" in name.lower():
                    tier = "nvme"
                elif bus in {"usb", "sd", "mmc"}:
                    tier = "removable"
                elif media == "ssd" or "ssd" in name.lower():
                    tier = "ssd"
                elif media == "hdd":
                    tier = "hdd"
                else:
                    tier = "unknown"
                result[letter] = (tier, name)
    except Exception:
        pass
    with _STORAGE_CACHE_LOCK:
        _WINDOWS_DRIVE_STORAGE_CACHE = dict(result)
    return result


def _linux_base_block_device(dev_name: str) -> str:
    """Strip partition suffixes from a Linux ``/dev/...`` leaf device name."""
    leaf = dev_name.strip().split("/")[-1]
    if re.match(r"^(nvme\d+n\d+|mmcblk\d+|loop\d+)p\d+$", leaf):
        return re.sub(r"p\d+$", "", leaf)
    if re.match(r"^(sd|hd|vd|xvd)[a-z]+\d+$", leaf):
        return re.sub(r"\d+$", "", leaf)
    return leaf


def _linux_tier_for_block_device(dev_leaf: str, depth: int = 0) -> str:
    """Classify a Linux block device via ``/sys/block`` (following dm/md slaves)."""
    if not dev_leaf or depth > 3:
        return "unknown"
    base = _linux_base_block_device(dev_leaf)
    sys_dir = Path("/sys/block") / base
    if not sys_dir.exists():
        return "unknown"
    try:
        slaves_dir = sys_dir / "slaves"
        if slaves_dir.is_dir():
            slave_tiers = [
                _linux_tier_for_block_device(child.name, depth + 1)
                for child in slaves_dir.iterdir()
            ]
            slave_tiers = [t for t in slave_tiers if t != "unknown"]
            if slave_tiers:
                # Conservative: if any backing member is HDD/removable, do not promise NVMe.
                for worst in ("hdd", "removable", "ssd", "nvme"):
                    if worst in slave_tiers:
                        return worst
    except OSError:
        pass
    if base.startswith("nvme"):
        return "nvme"
    try:
        removable = (sys_dir / "removable").read_text(encoding="utf-8").strip()
        if removable == "1":
            return "removable"
    except OSError:
        pass
    try:
        rotational = (
            (sys_dir / "queue" / "rotational").read_text(encoding="utf-8").strip()
        )
        if rotational == "0":
            return "ssd"
        if rotational == "1":
            return "hdd"
    except OSError:
        pass
    return "unknown"


def _probe_linux_mount_tier(probe_path: Path) -> Tuple[str, str, str]:
    """Return ``(mount_point, tier, device_name)`` on Linux from ``/proc/mounts``."""
    target = str(probe_path.resolve())
    best_mount = "/"
    best_dev = ""
    best_fs = ""
    try:
        for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            dev, mnt, fstype = (
                parts[0],
                parts[1].replace("\\040", " "),
                parts[2].lower(),
            )
            if target == mnt or target.startswith(mnt.rstrip("/") + "/") or mnt == "/":
                if len(mnt) >= len(best_mount):
                    best_mount, best_dev, best_fs = mnt, dev, fstype
    except OSError:
        return "", "unknown", ""

    with _STORAGE_CACHE_LOCK:
        cached = _POSIX_MOUNT_STORAGE_CACHE.get(best_mount)
    if cached is not None:
        return best_mount, cached[0], cached[1]

    if best_fs in _NETWORK_FS_TYPES or best_dev.startswith("//") or ":" in best_dev:
        tier = "network"
    elif best_dev.startswith("/dev/"):
        resolved_dev = best_dev
        try:
            resolved_dev = str(Path(best_dev).resolve())
        except OSError:
            pass
        tier = _linux_tier_for_block_device(Path(resolved_dev).name)
    else:
        tier = "unknown"

    with _STORAGE_CACHE_LOCK:
        _POSIX_MOUNT_STORAGE_CACHE[best_mount] = (tier, best_dev)
    return best_mount, tier, best_dev


def _probe_macos_mount_tier(probe_path: Path) -> Tuple[str, str, str]:
    """Return ``(mount_point, tier, device_name)`` on macOS via ``diskutil info``."""
    cur = probe_path.resolve()
    while cur != cur.parent and not os.path.ismount(cur):
        cur = cur.parent
    mount = str(cur)
    with _STORAGE_CACHE_LOCK:
        cached = _POSIX_MOUNT_STORAGE_CACHE.get(mount)
    if cached is not None:
        return mount, cached[0], cached[1]
    tier = "unknown"
    name = ""
    try:
        cp = subprocess.run(
            ["diskutil", "info", mount],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=4,
        )
        out = cp.stdout or ""
        if cp.returncode == 0 and out:
            low = out.lower()
            for line in out.splitlines():
                if line.strip().lower().startswith("device / media name:"):
                    name = line.split(":", 1)[1].strip()
                    break
            if "protocol:" in low and ("smb" in low or "nfs" in low or "afp" in low):
                tier = "network"
            elif (
                "removable media:" in low
                and "removable" in low.split("removable media:", 1)[1].splitlines()[0]
            ):
                tier = "removable"
            elif (
                "solid state:" in low
                and "yes" in low.split("solid state:", 1)[1].splitlines()[0]
            ):
                if "apple fabric" in low or "nvme" in low or "pci-express" in low:
                    tier = "nvme"
                else:
                    tier = "ssd"
            elif (
                "solid state:" in low
                and "no" in low.split("solid state:", 1)[1].splitlines()[0]
            ):
                tier = "hdd"
    except Exception:
        pass
    with _STORAGE_CACHE_LOCK:
        _POSIX_MOUNT_STORAGE_CACHE[mount] = (tier, name)
    return mount, tier, name


def detect_model_storage(model_path: Optional[Path]) -> StorageInfo:
    """Detect backing storage tier, free space, and system-drive status for *model_path*.

    Best-effort and never raises. Returns ``tier="unknown"`` (not eligible for
    automatic SSD-backed MoE host caching) whenever the backing volume cannot
    be verified.
    """
    if model_path is None:
        return StorageInfo()
    try:
        raw_str = str(model_path)
    except Exception:
        return StorageInfo()
    if not raw_str:
        return StorageInfo()

    # UNC network paths on Windows (\\server\share\model.gguf)
    if raw_str.startswith("\\\\") or raw_str.startswith("//"):
        return StorageInfo(
            mount_point=raw_str.split("\\")[2]
            if raw_str.startswith("\\\\") and len(raw_str.split("\\")) > 2
            else raw_str,
            tier="network",
            is_system_drive=False,
        )

    probe = Path(model_path)
    try:
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
    except OSError:
        pass

    free_gb = 0.0
    total_gb = 0.0
    try:
        if probe.exists():
            usage = shutil.disk_usage(probe)
            free_gb = usage.free / (1024.0**3)
            total_gb = usage.total / (1024.0**3)
    except OSError:
        pass

    sys_name = platform.system()
    if sys_name == "Windows":
        drive = probe.drive or Path(raw_str).drive
        letter = drive.rstrip(":").upper()[:1]
        mount = f"{letter}:\\" if letter else ""
        sys_drive = (os.environ.get("SystemDrive") or "C:").rstrip(":").upper()[:1]
        is_sys = bool(letter and letter == sys_drive)
        tier = "unknown"
        dev_name = ""
        if mount:
            try:
                import ctypes

                dtype = int(ctypes.windll.kernel32.GetDriveTypeW(mount))
                if dtype == 4:  # DRIVE_REMOTE
                    tier = "network"
                elif dtype in (2, 5):  # DRIVE_REMOVABLE / DRIVE_CDROM
                    tier = "removable"
                elif dtype == 3:  # DRIVE_FIXED
                    tiers = _probe_windows_drive_tiers()
                    tier, dev_name = tiers.get(letter, ("unknown", ""))
            except Exception:
                pass
        return StorageInfo(
            mount_point=mount,
            tier=tier,
            free_gb=round(free_gb, 2),
            total_gb=round(total_gb, 2),
            is_system_drive=is_sys,
            device_name=dev_name,
        )

    if sys_name == "Linux" and probe.exists():
        mount, tier, dev_name = _probe_linux_mount_tier(probe)
        return StorageInfo(
            mount_point=mount,
            tier=tier,
            free_gb=round(free_gb, 2),
            total_gb=round(total_gb, 2),
            is_system_drive=(mount == "/"),
            device_name=dev_name,
        )

    if sys_name == "Darwin" and probe.exists():
        mount, tier, dev_name = _probe_macos_mount_tier(probe)
        return StorageInfo(
            mount_point=mount,
            tier=tier,
            free_gb=round(free_gb, 2),
            total_gb=round(total_gb, 2),
            is_system_drive=(mount == "/"),
            device_name=dev_name,
        )

    return StorageInfo(
        mount_point=str(probe.anchor) if probe.anchor else "",
        tier="unknown",
        free_gb=round(free_gb, 2),
        total_gb=round(total_gb, 2),
        is_system_drive=False,
    )
