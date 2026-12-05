from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

ProgressCallback = Callable[[int, int, str], None]

GGUF_SCALAR_TYPES = {
    0: ("B", 1),  # UINT8
    1: ("b", 1),  # INT8
    2: ("H", 2),  # UINT16
    3: ("h", 2),  # INT16
    4: ("I", 4),  # UINT32
    5: ("i", 4),  # INT32
    6: ("f", 4),  # FLOAT32
    7: ("?", 1),  # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}

# Standard- und bekannte Custom-Quantisierungstypen (unbekannte werden als UNKNOWN_<id> angezeigt)
GGML_QUANT_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
    43: "F8_E4M3",
}

LARGE_TOKENIZER_ARRAY_KEYS = {
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
}


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unerwartetes Dateiende (erwartet {n} Bytes, erhalten {len(buf)})")
    return buf


def _read_string(f) -> str:
    n = struct.unpack("<Q", _read_exact(f, 8))[0]
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _skip_value(f, vtype: int) -> None:
    if vtype == 8:  # STRING
        n = struct.unpack("<Q", _read_exact(f, 8))[0]
        f.seek(n, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        etype, count = struct.unpack("<IQ", _read_exact(f, 12))
        if etype in GGUF_SCALAR_TYPES:
            f.seek(GGUF_SCALAR_TYPES[etype][1] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, etype)
    elif vtype in GGUF_SCALAR_TYPES:
        f.seek(GGUF_SCALAR_TYPES[vtype][1], os.SEEK_CUR)
    else:
        raise ValueError(f"Unbekannter GGUF-Werttyp: {vtype}")


def _format_scalar(val) -> str:
    if isinstance(val, float):
        return f"{val:g}"
    return str(val)


def _read_value(f, vtype: int, key: str = "", max_inline_array: int = 16):
    if vtype == 8:  # STRING
        return _read_string(f)
    if vtype == 9:  # ARRAY
        etype, count = struct.unpack("<IQ", _read_exact(f, 12))
        if key in LARGE_TOKENIZER_ARRAY_KEYS or count > max_inline_array:
            if etype in GGUF_SCALAR_TYPES:
                f.seek(GGUF_SCALAR_TYPES[etype][1] * count, os.SEEK_CUR)
            else:
                for _ in range(count):
                    _skip_value(f, etype)
            return f"<{count} Einträge>"
        return [_read_value(f, etype, max_inline_array=8) for _ in range(count)]
    if vtype in GGUF_SCALAR_TYPES:
        fmt, sz = GGUF_SCALAR_TYPES[vtype]
        return struct.unpack("<" + fmt, _read_exact(f, sz))[0]
    raise ValueError(f"Unbekannter GGUF-Werttyp: {vtype}")


def read_gguf_metadata(filepath: str) -> dict:
    """Liest GGUF-Metadaten (inkl. UTF-8-Strings) und Tensor-Quant-Typen fehlertolerant ohne Tensor-Daten zu laden."""
    fields = {}
    with open(filepath, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise ValueError(f"Keine gültige GGUF-Datei (Magic: {magic!r})")

        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        fields["GGUF.version"] = version
        fields["GGUF.tensor_count"] = tensor_count
        fields["GGUF.kv_count"] = kv_count
        fields["GGUF.size_mb"] = f"{os.path.getsize(filepath) / (1024 * 1024):.2f}"

        for _ in range(kv_count):
            key = _read_string(f)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            fields[key] = _read_value(f, vtype, key=key)

        # Tensor-Header lesen, um Quantisierungstypen (auch unbekannte/Custom-IDs) sauber auszugeben
        quant_counts: dict[int, int] = {}
        for _ in range(tensor_count):
            tname_len = struct.unpack("<Q", _read_exact(f, 8))[0]
            f.seek(tname_len, os.SEEK_CUR)
            ndims = struct.unpack("<I", _read_exact(f, 4))[0]
            f.seek(ndims * 8, os.SEEK_CUR)
            ttype, _offset = struct.unpack("<IQ", _read_exact(f, 12))
            quant_counts[ttype] = quant_counts.get(ttype, 0) + 1

        if quant_counts:
            parts = []
            for qid, cnt in sorted(quant_counts.items(), key=lambda x: (-x[1], x[0])):
                qname = GGML_QUANT_NAMES.get(qid, f"UNKNOWN_{qid}")
                parts.append(f"{qname}:{cnt}")
            fields["GGUF.tensor_types"] = ", ".join(parts)

    return fields


def _format_value(val) -> str:
    if isinstance(val, list):
        return "[" + ", ".join(_format_value(v) for v in val) + "]"
    if isinstance(val, str):
        return val
    return _format_scalar(val)


def scan_models(start_path: str, output_md: str) -> None:
    print(f"Starte Scan in: {os.path.abspath(start_path)}...")
    count = 0
    errors = 0

    with open(output_md, "w", encoding="utf-8") as md:
        md.write("# GGUF Modelle - Metadaten Übersicht\n\n")

        for root, dirs, files in os.walk(start_path):
            dirs[:] = sorted(d for d in dirs if d != ".mypy_cache")
            for file in sorted(files):
                if file.endswith(".gguf"):
                    count += 1
                    filepath = os.path.join(root, file)
                    rel_path = os.path.relpath(filepath, start_path)
                    print(f"Lese: {rel_path}")

                    md.write(f"## {file}\n")
                    md.write(f"**Pfad:** `{rel_path}`\n\n")

                    long_fields = {}
                    md.write("| Metadaten-Schlüssel | Wert |\n")
                    md.write("|---|---|\n")

                    try:
                        fields = read_gguf_metadata(filepath)
                        for key, val in fields.items():
                            val_str = _format_value(val)

                            # Lange Texte (wie Jinja Templates) oder mehrzeilige Strings separat behandeln
                            if "template" in key or "\n" in val_str or len(val_str) > 100:
                                long_fields[key] = val_str
                                md.write(f"| `{key}` | *Siehe Code-Block unten* |\n")
                            else:
                                escaped = val_str.replace("|", "\\|").replace("\r", "").replace("`", "'")
                                md.write(f"| `{key}` | `{escaped}` |\n")

                        md.write("\n")

                        for l_key, l_val in long_fields.items():
                            lang = "jinja" if "template" in l_key else "text"
                            fence = "````" if "```" in l_val else "```"
                            md.write(f"**{l_key}:**\n{fence}{lang}\n{l_val}\n{fence}\n\n")

                    except Exception as e:
                        errors += 1
                        md.write(f"| Fehler | Konnte Metadaten nicht lesen: {e} |\n\n")

                    md.write("---\n\n")

    print(f"\nFertig! {count} GGUF-Dateien gescannt ({errors} Fehler) -> '{output_md}'.")


def discover_gguf_files(roots: Iterable[Path]) -> List[Path]:
    """Return unique GGUF files below existing roots in deterministic order."""
    files: List[Path] = []
    seen: set[str] = set()
    for raw_root in roots:
        root = Path(raw_root).expanduser()
        if not root.is_dir():
            continue
        try:
            candidates = sorted(root.rglob("*.gguf"), key=lambda p: str(p).casefold())
        except (OSError, PermissionError):
            continue
        for path in candidates:
            try:
                key = os.path.normcase(str(path.resolve(strict=False)))
            except (OSError, RuntimeError):
                key = os.path.normcase(str(path))
            if key in seen:
                continue
            seen.add(key)
            files.append(path)
    return files


def _relative_label(path: Path, roots: List[Path]) -> str:
    for root in roots:
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if len(roots) > 1:
            return str(Path(root.name) / relative)
        return str(relative)
    return path.name


def format_metadata_markdown(
    files: List[Path],
    metadata_by_path: Dict[Path, Dict[str, object]],
    roots: Iterable[Path],
) -> str:
    """Format already-read metadata without exposing absolute root paths."""
    normalized_roots = [Path(root).expanduser().resolve(strict=False) for root in roots]
    lines = [
        "# GGUF Modelle - Metadaten Übersicht",
        "",
        (
            "Generated by AutoTuner's bounded header reader (incl. tensor quant "
            "counts). Tensor payloads and prompts are not included; paths are "
            "root-relative."
        ),
        "",
        f"Files: **{len(files)}**",
        "",
    ]
    for path in files:
        try:
            resolved = path.expanduser().resolve(strict=False)
        except (OSError, RuntimeError):
            resolved = path
        rel_label = _relative_label(resolved, normalized_roots)
        lines.extend(
            [
                f"## {path.name}",
                f"**Pfad:** `{rel_label}`",
                "",
                "| Metadaten-Schlüssel | Wert |",
                "|---|---|",
            ]
        )
        fields = metadata_by_path.get(path)
        long_fields: Dict[str, str] = {}
        if not fields:
            lines.append("| `error` | `Konnte Metadaten nicht lesen` |")
        else:
            for key, val in fields.items():
                val_str = _format_value(val)
                if "template" in key or "\n" in val_str or len(val_str) > 100:
                    long_fields[key] = val_str
                    lines.append(f"| `{key}` | *Siehe Code-Block unten* |")
                else:
                    escaped = val_str.replace("|", "\\|").replace("\r", "").replace("`", "'")
                    lines.append(f"| `{key}` | `{escaped}` |")
        lines.append("")
        for l_key, l_val in long_fields.items():
            lang = "jinja" if "template" in l_key else "text"
            fence = "````" if "```" in l_val else "```"
            lines.append(f"**{l_key}:**\n{fence}{lang}\n{l_val}\n{fence}\n")
        lines.append("---\n")
    return "\n".join(lines)


def write_metadata_report(
    roots: Iterable[Path],
    output_path: Path,
    progress: Optional[ProgressCallback] = None,
) -> Tuple[Path, int]:
    """Scan GGUF headers under *roots* and write a redacted Markdown inventory."""
    root_list = [Path(r) for r in roots]
    files = discover_gguf_files(root_list)
    total = len(files)
    metadata_by_path: Dict[Path, Dict[str, object]] = {}
    for idx, path in enumerate(files, start=1):
        if progress is not None:
            progress(idx, total, path.name)
        try:
            metadata_by_path[path] = read_gguf_metadata(str(path))
        except Exception as exc:
            metadata_by_path[path] = {"error": str(exc)}
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        format_metadata_markdown(files, metadata_by_path, root_list),
        encoding="utf-8",
    )
    return out, total


if __name__ == "__main__":
    scan_models(".", "models_metadata.md")
