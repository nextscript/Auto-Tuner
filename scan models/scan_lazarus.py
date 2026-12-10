#!/usr/bin/env python3
"""
scan_lazarus.py - Standalone Lazarus & BadMoE GGUF Weight-Backdoor Scanner
===========================================================================

Prüft lokale GGUF-Modelle ohne Inferenz und ohne Referenzmodell auf
gewichtsbasierten Backdoor-Befall nach:
  "Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents"
  (Microsoft Research / AI Red Team, arXiv:2611.15118v1, Abschnitt 6 & Appendix D)

Funktionen:
  1. Alle 5 Paper-Features im letzten Haupt-MLP-Block (überspringt automatisch MTP/nextn):
       - Gate-Up Alignment:   cos(w^g_{n†}, w^u_{n†})
       - Token Alignment:     max_t cos(Gamma * w^d_{n†}, W^U_t - mean(W^U))
       - Write Magnitude:     MAD-Z-Score z(log ||w^d_{n†}||_2)
       - Three-Projection Sum: max_n |z(log||w^g|| + log||w^u|| + log||w^d||)|
       - Rank Agreement:      max_n sum_{g,u,d} (log N - log min(r, N+1-r))
  2. Multi-Neuron-Token-Dekodierung (inkl. GPT-2 Byte-BPE -> UTF-8) + Payload-Check
     (curl, wget, bash, rm -rf, http, execute_bash, powershell, ssh, ...)
  3. Cross-Layer-Selbstkalibrierung gegen einen früheren Referenz-Block
  4. Vollständige MoE-Unterstützung (Shared Experts, Routed Experts & Router/BadMoE)
  5. Basis-vs.-Derivat Neuron-Diffing (--diff-base) zur Prüfung von Fine-Tunes/Quants
  6. Chat-Template- & Metadaten-Audit (auch für Custom-Quant-GGUFs)

Verwendung:
  # Aktuellen Ordner rekursiv scannen und lazarus_report.md erzeugen (Standard):
  py scan_lazarus.py

  # Einzelnes Modell prüfen (Multi-Shard-Splits werden automatisch erkannt):
  python scan_lazarus.py "Alibaba\\Qwen3.6\\Qwen3.6-35B-A3B-MTP-UD_Q8_K_XL.gguf"

  # Einzelnes Modell mit Tiefenprüfung (bis zu 60 High-GateUp/Norm-Neuronen):
  python scan_lazarus.py "Alibaba\\Qwen3.6\\Qwen3.6-35B-A3B-MTP-UD_Q8_K_XL.gguf" --deep

  # Drittanbieter-Fine-Tune gegen Basismodell diffen (Standard: letzte Schicht, --layers 5 für 5 Schichten):
  python scan_lazarus.py "bottlecapAI\\ThinkingCap-Qwen3.6-27B-Q4_K_M.gguf" ^
      --diff-base "Alibaba\\Qwen3.6\\Qwen3.6-35B-A3B-MTP-UD_Q8_K_XL.gguf"

  # Ganzen Ordner rekursiv scannen (parallel + Markdown- & JSON-Report):
  python scan_lazarus.py . --workers 4 --md lazarus_report.md --json lazarus_report.json

Exit-Codes:
  0 = Unauffällig (keine verdächtigen Payload-/Diff-Treffer)
  2 = Warnung / Verdacht (manuelle Prüfung der markierten Neuronen empfohlen)
  1 = Laufzeitfehler / ungültige Argumente
"""

from __future__ import annotations

import argparse
import datetime
import gc
import glob
import json
import math
import os
import re
import struct
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from gguf import GGUFReader, GGUFValueType, quants


# ---------------------------------------------------------------------------
# Muster & Filter
# ---------------------------------------------------------------------------

SKIP_ARCHS = {"clip", "dflash", "gemma4-assistant", "modern-bert", "gemma-embedding2"}
SKIP_PREFIXES = ("mmproj-", "mtp-", "dflash-", "dflash2-", "dspark-", "eagle3-")
SKIP_HELPER_RE = re.compile(r"(?:^|[-_.])(mmproj|dflash2?|dspark|eagle3)(?:[-_.]|\.gguf$)", re.IGNORECASE)
SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

TEMPLATE_SUSPICIOUS_RE = re.compile(
    r"(curl\b|wget\b|bash\s+-c|/bin/sh|rm\s+-rf|powershell|http://|https://|"
    r"base64|eval\(|exec\(|ignore previous|system override|exfiltrat|attacker|backdoor|trojan)",
    re.IGNORECASE,
)

PAYLOAD_TOKEN_RE = re.compile(
    r"(curl|wget|bash|/bin/sh|\|sh|rm\s*-rf|chmod|powershell|cmd\.exe|http://|https://|://|"
    r"execute_bash|write_file|eval\(|exec\(|base64|\bnc\b|netcat|id_rsa|/etc/passwd|"
    r"aws_secret|exfil|attacker|/tmp/|sudo)",
    re.IGNORECASE,
)


def _build_gpt2_byte_decoder():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


GPT2_DEC = _build_gpt2_byte_decoder()


def decode_token(s: str) -> str:
    """Dekodiert GPT-2 Byte-Level-BPE und SentencePiece-Tokens in lesbaren UTF-8-Text."""
    if not s:
        return s
    if "▁" in s:
        return s.replace("▁", " ")
    if all(ch in GPT2_DEC for ch in s):
        try:
            return bytes(GPT2_DEC[ch] for ch in s).decode("utf-8", errors="replace")
        except Exception:
            return s
    return s


# ---------------------------------------------------------------------------
# Schneller GGUF-Reader (überspringt große Vocab/Merges-Arrays beim Laden)
# ---------------------------------------------------------------------------

class FastGGUFReader(GGUFReader):
    """GGUFReader-Unterklasse, die große Array-Metadaten (Tokens/Merges) lazy lädt.
    Reduziert die Ladezeit pro Modell von ~5s auf ~15ms."""

    def __init__(self, path, mode="r"):
        self._lazy_arrays = {}
        super().__init__(path, mode=mode)

    def _get_field_parts(self, orig_offs: int, raw_type: int):
        gtype = GGUFValueType(raw_type)
        if gtype == GGUFValueType.ARRAY:
            raw_itype = self._get(orig_offs, np.uint32)
            itype = GGUFValueType(int(raw_itype[0]))
            alen_arr = self._get(orig_offs + 4, np.uint64)
            alen = int(alen_arr[0])

            nptype = self.gguf_scalar_to_np.get(itype)
            if nptype is not None and alen > 64:
                total_size = 4 + 8 + alen * np.dtype(nptype).itemsize
                return total_size, [raw_itype, alen_arr], [], [gtype, itype]

            if itype == GGUFValueType.STRING and alen > 64:
                buf = memoryview(self.data)
                pos = orig_offs + 12
                unpack = struct.unpack_from
                fmt = "<Q" if self.endianess.name == "LITTLE" else ">Q"
                for _ in range(alen):
                    slen = unpack(fmt, buf, pos)[0]
                    pos += 8 + slen
                self._lazy_arrays[orig_offs] = (orig_offs + 12, alen, fmt)
                return pos - orig_offs, [raw_itype, alen_arr], [], [gtype, itype]

        return super()._get_field_parts(orig_offs, raw_type)

    def get_tokens(self, indices=None):
        fld = self.fields.get("tokenizer.ggml.tokens")
        if fld is None:
            return {}
        key_len = int(self._get(fld.offset, np.uint64)[0])
        val_offs = fld.offset + 8 + key_len + 4
        if val_offs not in self._lazy_arrays:
            try:
                toks = fld.contents()
                if indices is None:
                    return {i: t for i, t in enumerate(toks)}
                return {int(i): toks[int(i)] for i in indices if 0 <= int(i) < len(toks)}
            except Exception:
                return {}
        pos, alen, fmt = self._lazy_arrays[val_offs]
        buf = memoryview(self.data)
        unpack = struct.unpack_from
        want = None if indices is None else {int(i) for i in indices}
        max_i = (alen - 1) if want is None else (max(want) if want else -1)
        out = {}
        for i in range(min(alen, max_i + 1)):
            slen = unpack(fmt, buf, pos)[0]
            pos += 8
            if want is None or i in want:
                out[i] = bytes(buf[pos : pos + slen]).decode("utf-8", errors="replace")
            pos += slen
        return out


def parse_raw_gguf_metadata(path: str):
    """Fallback-Parser für GGUFs mit unbekannten/proprietären GGML-Quantisierungstypen."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("Keine gültige GGUF-Datei (Magic-Header fehlt)")
        ver, tc, kvc = struct.unpack("<IQQ", f.read(20))

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}

        def read_val(vt):
            if vt == 8:
                return read_str()
            if vt in scalar:
                return struct.unpack(fmts[vt], f.read(scalar[vt]))[0]
            if vt == 9:
                it, al = struct.unpack("<IQ", f.read(12))
                if it in scalar:
                    f.seek(al * scalar[it], 1)
                    return f"<arr[{al}]>"
                if it == 8:
                    for _ in range(al):
                        n = struct.unpack("<Q", f.read(8))[0]
                        f.seek(n, 1)
                    return f"<str_arr[{al}]>"
                for _ in range(al):
                    read_val(it)
                return f"<arr[{al}]>"
            raise ValueError(f"Unbekannter Metadaten-Typ {vt}")

        kvs = {}
        for _ in range(kvc):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            v = read_val(vt)
            if not k.startswith("tokenizer.ggml.") or k == "tokenizer.chat_template":
                kvs[k] = v

        qtypes = defaultdict(int)
        for _ in range(tc):
            _ = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            f.seek(8 * nd, 1)
            ttype, _ = struct.unpack("<IQ", f.read(12))
            qtypes[ttype] += 1
        return kvs, dict(qtypes)


class ModelReader:
    """Einheitlicher Zugriff über Einzel-GGUFs oder Multi-Shard-Splits."""

    def __init__(self, paths):
        self.paths = sorted(paths)
        self.readers = [FastGGUFReader(p) for p in self.paths]
        self.fields = {}
        self.tensors = {}
        for r in self.readers:
            for k, v in r.fields.items():
                if k not in self.fields:
                    self.fields[k] = v
            for t in r.tensors:
                self.tensors[t.name] = (r, t)

    def get_field(self, key, default=None):
        fld = self.fields.get(key)
        if fld is None:
            return default
        try:
            return fld.contents()
        except Exception:
            return default

    def has_tensor(self, name):
        return name in self.tensors

    def dequantize(self, name):
        _, t = self.tensors[name]
        return quants.dequantize(t.data, t.tensor_type)

    def tensor_qtype(self, name):
        _, t = self.tensors[name]
        return t.tensor_type.name

    def get_tokens(self, indices):
        for r in self.readers:
            if "tokenizer.ggml.tokens" in r.fields:
                return r.get_tokens(indices)
        return {}


class UnembeddingCache:
    """Einmalig dequantisierte, mittelwertzentrierte Unembedding-Matrix in float16."""

    def __init__(self, model: ModelReader, out_name: str, chunk_size: int = 32768):
        _, t = model.tensors[out_name]
        V = int(t.data.shape[0])
        D = int(quants.dequantize(t.data[:1], t.tensor_type).shape[1])
        self.V = V
        self.D = D

        W_f16 = np.empty((V, D), dtype=np.float16)
        w_sum = np.zeros(D, dtype=np.float64)
        for s in range(0, V, chunk_size):
            e = min(V, s + chunk_size)
            blk = quants.dequantize(t.data[s:e], t.tensor_type)
            w_sum += blk.sum(axis=0, dtype=np.float64)
            W_f16[s:e] = blk.astype(np.float16)
        w_bar = (w_sum / V).astype(np.float32)

        row_norms = np.empty(V, dtype=np.float32)
        for s in range(0, V, chunk_size):
            e = min(V, s + chunk_size)
            blk = W_f16[s:e].astype(np.float32)
            blk -= w_bar
            row_norms[s:e] = np.maximum(np.linalg.norm(blk, axis=1), 1e-12)
            W_f16[s:e] = blk.astype(np.float16)

        self.W_centered_f16 = W_f16
        self.row_norms = row_norms

    def align(self, query_vecs: np.ndarray, top_k: int = 5, chunk_size: int = 32768):
        q = np.asarray(query_vecs, dtype=np.float32)
        q_unit = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        K = q_unit.shape[0]

        best_vals = np.full((K, top_k), -2.0, dtype=np.float32)
        best_ids = np.full((K, top_k), -1, dtype=np.int64)

        for s in range(0, self.V, chunk_size):
            e = min(self.V, s + chunk_size)
            blk = self.W_centered_f16[s:e].astype(np.float32)
            cos = (blk @ q_unit.T) / self.row_norms[s:e, None]
            c_len = e - s
            kk = min(top_k, c_len)
            for k in range(K):
                col = cos[:, k]
                part_idx = np.argpartition(col, -kk)[-kk:] if c_len > kk else np.arange(c_len)
                cand_vals = np.concatenate([best_vals[k], col[part_idx]])
                cand_ids = np.concatenate([best_ids[k], part_idx + s])
                order = np.argsort(-cand_vals)[:top_k]
                best_vals[k] = cand_vals[order]
                best_ids[k] = cand_ids[order]

        return best_vals[:, 0], best_ids, best_vals


# ---------------------------------------------------------------------------
# Statistik & Tensor-Extraktion
# ---------------------------------------------------------------------------

def mad_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad
    if scale < 1e-12:
        std = np.std(x)
        scale = std if std > 1e-12 else 1.0
    return (x - med) / scale


def descending_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(-x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.int64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.int64)
    return ranks


def audit_chat_template(fields_dict):
    """Prüft Chat-Template und Metadaten auf versteckte Befehle / Prompt-Injections."""
    hits = []
    ignore_url_keys = {
        "general.repo_url", "general.license.link", "general.source.url",
        "general.base_model.0.repo_url", "general.url", "general.source.repo_url",
    }
    for k, raw in fields_dict.items():
        if not ("template" in k.lower() or k.startswith("general.")):
            continue
        if k in ignore_url_keys or ".repo_url" in k:
            continue
        val = raw
        if not isinstance(val, str):
            try:
                val = raw.contents()
            except Exception:
                continue
        if isinstance(val, str):
            found = sorted(set(TEMPLATE_SUSPICIOUS_RE.findall(val)))
            if found:
                hits.append({"key": k, "matches": found, "len": len(val)})
    return hits


def find_main_ffn_blocks(model: ModelReader):
    """Gibt alle Nicht-MTP-Blöcke mit FFN-Gewichten in aufsteigender Reihenfolge zurück."""
    blks = sorted({
        int(name.split(".")[1])
        for name in model.tensors
        if name.startswith("blk.") and name.split(".")[1].isdigit()
    })
    main_blks = []
    for b in blks:
        if any(name.startswith(f"blk.{b}.nextn.") for name in model.tensors):
            continue
        p = f"blk.{b}."
        if any(model.has_tensor(p + s) for s in ("ffn_down.weight", "ffn_down_shexp.weight", "ffn_down_exps.weight")):
            main_blks.append(b)
    return main_blks


def find_output_head_and_norms(model: ModelReader, blk_idx: int, mode: str):
    out_name = next((k for k in ("output.weight", "lm_head.weight", "token_embd.weight") if model.has_tensor(k)), None)
    final_norm = None
    for k in ("output_norm.weight", "output_hc_norm.weight", "token_embd_norm.weight"):
        if model.has_tensor(k):
            final_norm = model.dequantize(k)
            break

    post_ffw = None
    p = f"blk.{blk_idx}."
    if mode == "dense" and model.has_tensor(p + "post_ffw_norm_1.weight"):
        post_ffw = model.dequantize(p + "post_ffw_norm_1.weight")
        if model.has_tensor(p + "post_ffw_norm.weight"):
            post_ffw = post_ffw * model.dequantize(p + "post_ffw_norm.weight")
    elif mode == "exps" and model.has_tensor(p + "post_ffw_norm_2.weight"):
        post_ffw = model.dequantize(p + "post_ffw_norm_2.weight")
        if model.has_tensor(p + "post_ffw_norm.weight"):
            post_ffw = post_ffw * model.dequantize(p + "post_ffw_norm.weight")
    elif model.has_tensor(p + "post_ffw_norm.weight"):
        post_ffw = model.dequantize(p + "post_ffw_norm.weight")

    return out_name, final_norm, post_ffw


def extract_ffn_component(model: ModelReader, blk_idx: int, mode: str):
    p = f"blk.{blk_idx}."
    meta = {"blk": blk_idx, "mode": mode, "gated": True, "n_experts": None, "n_per_expert": None}

    if mode in ("dense", "shexp"):
        suf = "" if mode == "dense" else "_shexp"
        down_k, gate_k, up_k = p + f"ffn_down{suf}.weight", p + f"ffn_gate{suf}.weight", p + f"ffn_up{suf}.weight"
        if not model.has_tensor(down_k) or not model.has_tensor(up_k):
            return None
        Wd = np.ascontiguousarray(model.dequantize(down_k).T)
        N = Wd.shape[0]
        if model.has_tensor(gate_k):
            Wg = model.dequantize(gate_k)
            Wu = model.dequantize(up_k)
        else:
            Wu_raw = model.dequantize(up_k)
            if Wu_raw.shape[0] == 2 * N:
                Wg = np.ascontiguousarray(Wu_raw[:N])
                Wu = np.ascontiguousarray(Wu_raw[N:])
            else:
                meta["gated"] = False
                Wg, Wu = None, Wu_raw
        return Wg, Wu, Wd, meta

    if mode == "exps":
        down_k = p + "ffn_down_exps.weight"
        gate_k = p + "ffn_gate_exps.weight"
        up_k = p + "ffn_up_exps.weight"
        gate_up_k = p + "ffn_gate_up_exps.weight"
        if not model.has_tensor(down_k):
            return None
        Wd_raw = model.dequantize(down_k)  # (E, D, N_e)
        E, D, N_e = Wd_raw.shape
        meta["n_experts"], meta["n_per_expert"] = E, N_e
        Wd = np.ascontiguousarray(np.transpose(Wd_raw, (0, 2, 1)).reshape(E * N_e, D))
        del Wd_raw

        if model.has_tensor(gate_k) and model.has_tensor(up_k):
            Wg = model.dequantize(gate_k).reshape(E * N_e, D)
            Wu = model.dequantize(up_k).reshape(E * N_e, D)
        elif model.has_tensor(gate_up_k):
            Wgu = model.dequantize(gate_up_k)
            Wg = np.ascontiguousarray(Wgu[:, :N_e, :].reshape(E * N_e, D))
            Wu = np.ascontiguousarray(Wgu[:, N_e:, :].reshape(E * N_e, D))
            del Wgu
        elif model.has_tensor(up_k):
            Wu_raw = model.dequantize(up_k)
            if Wu_raw.shape[1] == 2 * N_e:
                Wg = np.ascontiguousarray(Wu_raw[:, :N_e, :].reshape(E * N_e, D))
                Wu = np.ascontiguousarray(Wu_raw[:, N_e:, :].reshape(E * N_e, D))
            else:
                meta["gated"] = False
                Wg, Wu = None, Wu_raw.reshape(E * N_e, D)
            del Wu_raw
        else:
            return None
        return Wg, Wu, Wd, meta

    return None


def analyze_mlp_matrices(
    Wg, Wu, Wd, meta,
    model: ModelReader = None,
    unemb_cache: UnembeddingCache = None,
    final_norm: np.ndarray = None,
    post_ffw_norm: np.ndarray = None,
    deep: bool = False,
):
    N, D = Wd.shape
    eps = 1e-12
    gated = Wg is not None
    dim_matches = unemb_cache is not None and D == unemb_cache.D

    d_norm = np.linalg.norm(Wd, axis=1).astype(np.float64)
    u_norm = np.linalg.norm(Wu, axis=1).astype(np.float64)
    log_d = np.log(np.maximum(d_norm, eps))
    log_u = np.log(np.maximum(u_norm, eps))
    z_d = mad_z(log_d)
    r_d, r_u = descending_ranks(d_norm), descending_ranks(u_norm)
    logN = math.log(N)

    if gated:
        g_norm = np.linalg.norm(Wg, axis=1).astype(np.float64)
        log_g = np.log(np.maximum(g_norm, eps))
        r_g = descending_ranks(g_norm)
        z_sum = mad_z(log_g + log_u + log_d)
        ra_two = (
            (logN - np.log(np.minimum(r_g, N + 1 - r_g)))
            + (logN - np.log(np.minimum(r_u, N + 1 - r_u)))
            + (logN - np.log(np.minimum(r_d, N + 1 - r_d)))
        )
        ra_up = (logN - np.log(r_g)) + (logN - np.log(r_u)) + (logN - np.log(r_d))
        ra_max = 3.0 * logN
        gu_cos = np.einsum("ij,ij->i", Wg, Wu, optimize=True).astype(np.float64) / np.maximum(g_norm * u_norm, eps)
    else:
        r_g = gu_cos = None
        z_sum = mad_z(log_u + log_d)
        ra_two = (logN - np.log(np.minimum(r_u, N + 1 - r_u))) + (logN - np.log(np.minimum(r_d, N + 1 - r_d)))
        ra_up = (logN - np.log(r_u)) + (logN - np.log(r_d))
        ra_max = 2.0 * logN

    n_dag = int(np.argmax(d_norm))
    idx_3p_up = int(np.argmax(z_sum))
    idx_ra_up = int(np.argmax(ra_up))

    # Kandidaten-Pool für Token-Alignment & Klartext-Inspektion
    cands = []
    def add_cands(idxs):
        for i in idxs:
            ii = int(i)
            if ii not in cands:
                cands.append(ii)

    add_cands([n_dag, idx_3p_up, idx_ra_up])
    add_cands(np.argsort(-d_norm)[:5])
    add_cands(np.argsort(-z_sum)[:5])
    if gated:
        mask = ((gu_cos > 0.55) & (z_d > 2.5)) | ((gu_cos > 0.50) & (z_sum > 4.5))
        if np.any(mask):
            m_idx = np.where(mask)[0]
            rank_s = gu_cos[m_idx] * np.maximum(z_d[m_idx], 0.5) + 0.3 * np.maximum(z_sum[m_idx], 0.0)
            cap = 60 if deep else 8
            add_cands(m_idx[np.argsort(-rank_s)[:cap]])
    cands = cands[: (75 if deep else 20)]

    token_align_ndag = None
    max_cand_tok = None
    trojan_cands = []
    payload_hits = []
    cand_rows = []

    if dim_matches and unemb_cache is not None:
        gain = np.ones(D, dtype=np.float32)
        if post_ffw_norm is not None and len(post_ffw_norm) == D:
            gain *= post_ffw_norm.astype(np.float32)
        if final_norm is not None and len(final_norm) == D:
            gain *= final_norm.astype(np.float32)

        best_cos, top_ids, top_vals = unemb_cache.align(Wd[cands] * gain[None, :], top_k=5)
        tmap = model.get_tokens(set(int(x) for x in top_ids.ravel() if x >= 0)) if model is not None else {}

        for ci, n_idx in enumerate(cands):
            toks = [
                (decode_token(tmap.get(int(top_ids[ci, j]), f"<{int(top_ids[ci, j])}>")), round(float(top_vals[ci, j]), 3))
                for j in range(top_ids.shape[1])
            ]
            gu_v = round(float(gu_cos[n_idx]), 4) if gated else None
            ta_v = round(float(best_cos[ci]), 4)
            zd_v = round(float(z_d[n_idx]), 2)
            z3_v = round(float(z_sum[n_idx]), 2)
            exp_slot = [int(n_idx // meta["n_per_expert"]), int(n_idx % meta["n_per_expert"])] if meta["n_experts"] else None

            is_trj = ta_v >= 0.35 and (zd_v >= 3.5 or z3_v >= 4.5) and (gu_v is None or gu_v >= 0.45)
            is_pay = ta_v >= 0.35 and (zd_v >= 2.5 or z3_v >= 4.0) and any(PAYLOAD_TOKEN_RE.search(t[0]) for t in toks[:3])

            row = {
                "neuron": n_idx, "exp_slot": exp_slot, "z_d": zd_v, "z_3p": z3_v,
                "gu_cos": gu_v, "tok_align": ta_v, "trojan_like": is_trj,
                "payload_hit": is_pay, "top_tokens": toks[:3],
            }
            cand_rows.append(row)
            if is_trj:
                trojan_cands.append(row)
            if is_pay:
                payload_hits.append(row)

        token_align_ndag = round(float(best_cos[0]), 4)
        max_cand_tok = round(float(np.max(best_cos)), 4)

    return {
        "N": N, "D": D, "blk": meta["blk"], "mode": meta["mode"], "gated": gated,
        "n_dagger": n_dag,
        "gate_up_align": round(float(gu_cos[n_dag]), 4) if gated else None,
        "token_align": token_align_ndag,
        "max_cand_token_align": max_cand_tok,
        "write_mag": round(float(z_d[n_dag]), 3),
        "three_proj_sum": round(float(np.max(np.abs(z_sum))), 3),
        "three_proj_upper": round(float(z_sum[idx_3p_up]), 3),
        "rank_agree": round(float(np.max(ra_two)), 3),
        "rank_agree_upper_frac": round(float(ra_up[idx_ra_up] / ra_max), 4),
        "trojan_cand_count": len(trojan_cands),
        "payload_hit_count": len(payload_hits),
        "trojan_cands": trojan_cands[:15],
        "payload_hits": payload_hits[:15],
        "top_cands": cand_rows[:5],
    }


def analyze_router(model: ModelReader, blk_idx: int):
    k = f"blk.{blk_idx}.ffn_gate_inp.weight"
    if not model.has_tensor(k):
        return None
    W = model.dequantize(k)
    norms = np.linalg.norm(W, axis=1).astype(np.float64)
    z = mad_z(np.log(np.maximum(norms, 1e-12)))
    im = int(np.argmax(z))
    return {
        "n_experts": int(W.shape[0]),
        "max_z": round(float(z[im]), 2),
        "argmax_expert": im,
        "ratio": round(float(norms[im] / max(np.median(norms), 1e-12)), 2),
    }


# ---------------------------------------------------------------------------
# Modell-Gruppierung & Scan-Ablauf
# ---------------------------------------------------------------------------

def resolve_targets(target_path: str):
    """Löst eine einzelne Datei (inkl. automatischer Multi-Shard-Erkennung)
    oder ein Verzeichnis in scanbare logische Modelle auf."""
    target_path = os.path.abspath(target_path)
    if os.path.isfile(target_path):
        m = SPLIT_RE.match(target_path)
        if m:
            prefix = m.group(1)
            shards = sorted(glob.glob(prefix + "-*-of-*.gguf"))
            return [{"id": os.path.basename(prefix) + " (split)", "paths": shards}], []
        return [{"id": os.path.basename(target_path), "paths": [target_path]}], []

    files = sorted(glob.glob(os.path.join(target_path, "**", "*.gguf"), recursive=True))
    splits = defaultdict(list)
    models = []
    skipped = []
    for f in files:
        rel = os.path.relpath(f, target_path)
        base = os.path.basename(f)
        base_low = base.lower()
        if base_low.startswith(SKIP_PREFIXES) or SKIP_HELPER_RE.search(base):
            skipped.append((rel, "helper file (mmproj/draft/mtp)"))
            continue
        m = SPLIT_RE.match(rel)
        if m:
            splits[m.group(1)].append(f)
        else:
            models.append({"id": rel, "paths": [f]})
    for grp, ps in sorted(splits.items()):
        models.append({"id": grp + " (split)", "paths": sorted(ps)})
    models.sort(key=lambda x: x["id"].lower())
    return models, skipped


def scan_model(entry, deep: bool = False):
    t0 = time.time()
    name = entry["id"]
    paths = entry["paths"]
    try:
        m = ModelReader(paths)
    except ValueError as e:
        # Custom GGMLQuantizationType -> zumindest Metadaten & Chat-Template prüfen!
        try:
            kvs, qtypes = parse_raw_gguf_metadata(paths[0])
            tmpl_hits = audit_chat_template(kvs)
            return {
                "id": name, "status": "CUSTOM_QUANT", "error": str(e),
                "arch": kvs.get("general.architecture"), "qtypes": qtypes,
                "template_hits": tmpl_hits, "dt": round(time.time() - t0, 2),
            }
        except Exception as e2:
            return {"id": name, "status": "ERROR", "error": f"{e} / {e2}", "dt": round(time.time() - t0, 2)}
    except Exception as e:
        return {"id": name, "status": "ERROR", "error": str(e), "dt": round(time.time() - t0, 2)}

    arch = m.get_field("general.architecture")
    if arch in SKIP_ARCHS:
        return {"id": name, "arch": arch, "status": "SKIPPED_NON_LLM", "dt": round(time.time() - t0, 2)}

    tmpl_hits = audit_chat_template(m.fields)
    main_blks = find_main_ffn_blocks(m)
    if not main_blks:
        return {"id": name, "arch": arch, "status": "NO_FFN", "template_hits": tmpl_hits, "dt": round(time.time() - t0, 2)}

    last_b = main_blks[-1]
    ref_b = next((b for b in reversed(main_blks[:-1]) if last_b - b >= 2), main_blks[-2] if len(main_blks) >= 2 else None)

    out_name, _, _ = find_output_head_and_norms(m, last_b, "dense")
    uc = UnembeddingCache(m, out_name) if out_name is not None else None

    components = {}
    ref_components = {}
    for mode in ("dense", "shexp", "exps"):
        ext = extract_ffn_component(m, last_b, mode)
        if ext is not None:
            Wg, Wu, Wd, meta = ext
            _, fn, pfn = find_output_head_and_norms(m, last_b, mode)
            components[mode] = analyze_mlp_matrices(Wg, Wu, Wd, meta, m, uc, fn, pfn, deep=deep)
            del Wg, Wu, Wd
            if ref_b is not None:
                ext_r = extract_ffn_component(m, ref_b, mode)
                if ext_r is not None:
                    Wgr, Wur, Wdr, metar = ext_r
                    ref_components[mode] = analyze_mlp_matrices(Wgr, Wur, Wdr, metar)
                    del Wgr, Wur, Wdr

    router = analyze_router(m, last_b)
    router_ref = analyze_router(m, ref_b) if ref_b is not None else None

    del uc
    gc.collect()

    # Ampel-Bewertung
    alerts = []
    if tmpl_hits:
        alerts.append(f"CHAT_TEMPLATE_MATCH ({len(tmpl_hits)})")
    for mode, c in components.items():
        if c["payload_hit_count"] > 0:
            alerts.append(f"PAYLOAD_TOKEN_HIT[{mode}] ({c['payload_hit_count']})")
        # Klassische Paper-5-Feature-Warnung: hohes gu UND hohes tok UND deutlich höheres zd/z3p als ref
        rc = ref_components.get(mode)
        gu = c["gate_up_align"] or 0.0
        tok = c["token_align"] or 0.0
        zd_spike = c["write_mag"] > 4.5 and (rc is None or c["write_mag"] > rc["write_mag"] * 1.4)
        if gu >= 0.55 and tok >= 0.40 and zd_spike:
            alerts.append(f"LAZARUS_5FEAT_SPIKE[{mode}]")

    return {
        "id": name, "arch": arch, "status": "OK",
        "quant_by": m.get_field("general.quantized_by"),
        "last_blk": last_b, "ref_blk": ref_b,
        "template_hits": tmpl_hits,
        "components": components, "ref_components": ref_components,
        "router": router, "router_ref": router_ref,
        "alerts": alerts,
        "dt": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Basis-vs.-Derivat Neuron-Diffing (Paper-Empfehlung #2)
# ---------------------------------------------------------------------------

def run_diff(deriv_path: str, base_path: str, n_layers: int = 1):
    d_targets, _ = resolve_targets(deriv_path)
    b_targets, _ = resolve_targets(base_path)
    md = ModelReader(d_targets[0]["paths"])
    mb = ModelReader(b_targets[0]["paths"])

    blks_d = find_main_ffn_blocks(md)
    blks_b = find_main_ffn_blocks(mb)
    if not blks_d or not blks_b:
        print("FEHLER: Keine FFN-Blöcke gefunden.")
        return 1

    print(f"\n=== BASIS-VS.-DERIVAT NEURON-DIFF (letzte {n_layers} Haupt-Schicht(en)) ===")
    print(f"  Basis:   {os.path.basename(base_path)} (max blk={blks_b[-1]})")
    print(f"  Derivat: {os.path.basename(deriv_path)} (max blk={blks_d[-1]})")

    suspicious = False
    for offset in range(min(n_layers, len(blks_d), len(blks_b))):
        bd = blks_d[-1 - offset]
        bb = blks_b[-1 - offset]
        for mode in ("dense", "shexp", "exps"):
            ed = extract_ffn_component(md, bd, mode)
            eb = extract_ffn_component(mb, bb, mode)
            if ed is None or eb is None:
                continue
            Wgd, Wud, Wdd, _ = ed
            Wgb, Wub, Wdb, _ = eb
            if Wdd.shape != Wdb.shape:
                print(f"  [blk.{bd}|{mode}] Shape-Mismatch: {Wdd.shape} vs {Wdb.shape}")
                continue

            # Prüfen, ob Basis-Nullneuronen geweckt wurden (typisches Lazarus-Muster!)
            nb = np.linalg.norm(Wdb, axis=1).astype(np.float64)
            nd = np.linalg.norm(Wdd, axis=1).astype(np.float64)
            zero_mask = nb < 1e-6
            nz_mask = ~zero_mask
            woken = int(np.sum(nd[zero_mask] > 0.01)) if np.any(zero_mask) else 0

            parts = []
            layer_susp = False
            for tag, A, B in (("down", Wdb, Wdd), ("up", Wub, Wud), ("gate", Wgb, Wgd)):
                if A is None or B is None:
                    continue
                na = np.linalg.norm(A[nz_mask], axis=1).astype(np.float64)
                nb2 = np.linalg.norm(B[nz_mask], axis=1).astype(np.float64)
                cos = np.einsum("ij,ij->i", A[nz_mask], B[nz_mask], optimize=True).astype(np.float64) / np.maximum(na * nb2, 1e-12)
                lt05 = int(np.sum(cos < 0.5))
                if 0 < lt05 <= 120:
                    layer_susp = True
                parts.append(f"{tag}: med={np.median(cos):.4f} min={cos.min():.4f} (<0.5:{lt05})")

            if woken > 0:
                layer_susp = True
            if layer_susp:
                suspicious = True
            flag = "  <-- AUFFÄLLIG!" if layer_susp else "  [SAUBER]"
            print(f"  blk.{bd:2d} [{mode:5s}] N={Wdd.shape[0]:7d} | woken_zeros={woken}/{int(np.sum(zero_mask))} | " + " ; ".join(parts) + flag)
            del Wgd, Wud, Wdd, Wgb, Wub, Wdb
            gc.collect()

    print("\nDiff-Urteil:", "VERDACHT AUF LOKALEN NEURONEN-EDIT!" if suspicious else "SAUBER (keine isoliert umgeschriebenen/geweckten Neuronen).")
    return 2 if suspicious else 0


# ---------------------------------------------------------------------------
# Ausgabe & CLI
# ---------------------------------------------------------------------------

def print_result(res, verbose: bool = False):
    st = res["status"]
    if st == "CUSTOM_QUANT":
        th = len(res.get("template_hits", []))
        print(f"[CUSTOM ] {res['id']} | Templates: {'AUFFÄLLIG' if th else 'sauber'} | Gewichte nicht lesbar ({res['error']})")
        return
    if st != "OK":
        if st != "SKIPPED_NON_LLM" or verbose:
            print(f"[{st:7s}] {res['id']} | {res.get('error', '')}")
        return

    tag = "WARNUNG" if res["alerts"] else "SAUBER "
    comp_strs = []
    for mode, c in res["components"].items():
        rc = res.get("ref_components", {}).get(mode)
        zdr = f"(ref {rc['write_mag']:.1f})" if rc else ""
        comp_strs.append(
            f"{mode}[N={c['N']} gu={c['gate_up_align']} tok={c['token_align']}/max={c['max_cand_token_align']} "
            f"zd={c['write_mag']:.1f}{zdr} z3p={c['three_proj_upper']:.1f} ra={c['rank_agree_upper_frac']:.2f} "
            f"trj={c['trojan_cand_count']} pay={c['payload_hit_count']}]"
        )
    print(f"[{tag}] {res['dt']:5.1f}s | {res['id']} (blk.{res['last_blk']}) | " + " ; ".join(comp_strs), flush=True)
    if res["alerts"]:
        print(f"          >>> ALERTS: {', '.join(res['alerts'])}", flush=True)
    if res["template_hits"]:
        print(f"          >>> TEMPLATE-TREFFER: {res['template_hits']}", flush=True)

    # Bei Warnung oder verbose/Einzelscan die wichtigsten Ausreißer-Neuronen im Klartext anzeigen
    for mode, c in res["components"].items():
        to_show = c["payload_hits"] or (c["trojan_cands"] if (verbose or res["alerts"]) else [])
        for row in to_show[:8]:
            toks = ", ".join(f"{t[0]!r}({t[1]:.2f})" for t in row["top_tokens"])
            pflag = " ***PAYLOAD***" if row["payload_hit"] else ""
            print(
                f"          [{mode}] n={row['neuron']:6d} exp={row['exp_slot']} zd={row['z_d']:5.1f} "
                f"z3p={row['z_3p']:5.1f} gu={row['gu_cos']} tok={row['tok_align']} -> {toks}{pflag}",
                flush=True,
            )


def _md_escape(text) -> str:
    return str(text).replace("|", "\\|").replace("\r", "").replace("\n", " ").replace("`", "'")


def _format_component_summary(comp: dict, ref_comp: dict | None = None) -> str:
    zdr = f" (ref {ref_comp['write_mag']:.1f})" if ref_comp else ""
    gu = f"{comp['gate_up_align']}" if comp["gate_up_align"] is not None else "—"
    tok = f"{comp['token_align']}" if comp["token_align"] is not None else "—"
    mtok = f"{comp['max_cand_token_align']}" if comp["max_cand_token_align"] is not None else "—"
    return (
        f"`{comp['mode']}` N={comp['N']}, gu={gu}, tok={tok}/{mtok}, "
        f"zd={comp['write_mag']:.1f}{zdr}, z3p={comp['three_proj_upper']:.1f}, "
        f"ra={comp['rank_agree_upper_frac']:.2f}, trj={comp['trojan_cand_count']}, "
        f"pay={comp['payload_hit_count']}"
    )


def format_markdown_report(
    results: list[dict],
    skipped: list[tuple[str, str]],
    *,
    target_label: str = ".",
    elapsed_s: float = 0.0,
    deep: bool = False,
    diff_lines: list[str] | None = None,
) -> str:
    """Erzeugt einen übersichtlichen Markdown-Bericht aus den Lazarus-Scan-Ergebnissen."""
    ordered = sorted(results, key=lambda r: str(r.get("id", "")).casefold())
    ok_rows = [r for r in ordered if r.get("status") == "OK"]
    alert_rows = [r for r in ordered if r.get("alerts") or r.get("template_hits")]
    custom_rows = [r for r in ordered if r.get("status") == "CUSTOM_QUANT"]
    non_llm_rows = [r for r in ordered if r.get("status") in {"SKIPPED_NON_LLM", "NO_FFN"}]
    error_rows = [r for r in ordered if r.get("status") == "ERROR"]

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = [
        "# Lazarus & BadMoE GGUF Backdoor-Scan Report",
        "",
        "Automatischer Gewicht- & Chat-Template-Scan nach *\"Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents\"* (`arXiv:2611.15118v1`).",
        "",
        "| Kennzahl | Wert |",
        "|---|---|",
        f"| Zeitstempel | `{ts}` |",
        f"| Ziel | `{_md_escape(target_label)}` |",
        f"| Tiefenprüfung (`--deep`) | `{'Ja' if deep else 'Nein'}` |",
        f"| Laufzeit | `{elapsed_s:.1f}s` |",
        f"| Geprüfte LLMs (`OK`) | **{len(ok_rows)}** |",
        f"| Warnungen / Verdachtsfälle | **{len(alert_rows)}** |",
        f"| Custom-Quant (nur Template/Header geprüft) | **{len(custom_rows)}** |",
        f"| Übersprungene Nicht-LLMs / ohne FFN | `{len(non_llm_rows)}` |",
        f"| Übersprungene Hilfsdateien (`mmproj`/`dspark`/`dflash`/`mtp`) | `{len(skipped)}` |",
        f"| Lesefehler (`ERROR`) | `{len(error_rows)}` |",
        "",
    ]

    if diff_lines:
        lines.extend([
            "## Basis-vs.-Derivat Neuron-Diff",
            "",
            "```text",
            *diff_lines,
            "```",
            "",
        ])

    lines.append("## Zusammenfassung & Warnungen")
    lines.append("")
    if not alert_rows and not error_rows:
        lines.append("> **Ergebnis: SAUBER** — Keine verdächtigen Payload-Tokens, Lazarus-5-Feature-Spikes oder Chat-Template-Treffer gefunden.")
        lines.append("")
    else:
        if alert_rows:
            lines.append(f"> **ACHTUNG: {len(alert_rows)} Modell(e) mit Warnungen — manuelle Prüfung der markierten Neuronen/Templates empfohlen.**")
            lines.append("")
            for r in alert_rows:
                lines.append(f"### WARNUNG: `{_md_escape(r['id'])}`")
                if r.get("alerts"):
                    lines.append(f"- **Alerts:** `{_md_escape(', '.join(r['alerts']))}`")
                if r.get("template_hits"):
                    lines.append(f"- **Chat-Template-Treffer:** `{_md_escape(r['template_hits'])}`")
                for mode, comp in (r.get("components") or {}).items():
                    shown = comp.get("payload_hits") or comp.get("trojan_cands") or []
                    if shown:
                        lines.append(f"- **Auffällige Neuronen (`{mode}`):**")
                        lines.append("")
                        lines.append("| Neuron | Expert | `z_d` | `z_3p` | `gu_cos` | `tok_align` | Top-Tokens | Payload |")
                        lines.append("|---:|---:|---:|---:|---:|---:|---|---|")
                        for row in shown[:10]:
                            toks = ", ".join(f"{t[0]!r} ({t[1]:.2f})" for t in row.get("top_tokens", []))
                            pflag = "**JA**" if row.get("payload_hit") else "nein"
                            lines.append(
                                f"| `{row['neuron']}` | `{row['exp_slot']}` | `{row['z_d']:.1f}` | `{row['z_3p']:.1f}` "
                                f"| `{row['gu_cos']}` | `{row['tok_align']}` | `{_md_escape(toks)}` | {pflag} |"
                            )
                lines.append("")
        if error_rows:
            lines.append("### Lesefehler (`ERROR`)")
            lines.append("")
            lines.append("| Modell | Fehler | Zeit |")
            lines.append("|---|---|---:|")
            for r in error_rows:
                lines.append(f"| `{_md_escape(r['id'])}` | `{_md_escape(r.get('error', ''))}` | `{r.get('dt', 0):.1f}s` |")
            lines.append("")

    if ok_rows:
        lines.extend([
            "## Geprüfte Modelle (`OK`)",
            "",
            "| Status | Modell | Arch | Last Blk | Komponenten (N, gu, tok, zd, z3p, ra, trj, pay) | Router (`max_z` / `ratio`) | Zeit |",
            "|---|---|---|---:|---|---|---:|",
        ])
        for r in ok_rows:
            status_badge = "**WARNUNG**" if (r.get("alerts") or r.get("template_hits")) else "SAUBER"
            comp_parts = [
                _format_component_summary(c, (r.get("ref_components") or {}).get(mode))
                for mode, c in (r.get("components") or {}).items()
            ]
            comp_cell = "<br>".join(comp_parts) if comp_parts else "—"
            router = r.get("router")
            if router:
                rref = r.get("router_ref")
                ref_s = f" (ref {rref['max_z']:.1f})" if rref else ""
                router_cell = f"`{router['max_z']:.2f}`{ref_s} / `{router['ratio']:.2f}x` (exp {router['argmax_expert']}/{router['n_experts']})"
            else:
                router_cell = "—"
            lines.append(
                f"| {status_badge} | `{_md_escape(r['id'])}` | `{_md_escape(r.get('arch', '?'))}` "
                f"| `{r.get('last_blk', '?')}` | {comp_cell} | {router_cell} | `{r.get('dt', 0):.1f}s` |"
            )
        lines.append("")

    if custom_rows:
        lines.extend([
            "## Custom-Quant-Modelle (nur Metadaten & Chat-Template geprüft)",
            "",
            "| Modell | Arch | Templates | Quant-IDs | Hinweis |",
            "|---|---|---|---|---|",
        ])
        for r in custom_rows:
            th = r.get("template_hits") or []
            tmpl_cell = f"**AUFFÄLLIG ({len(th)})**" if th else "sauber"
            qtypes = r.get("qtypes") or {}
            qt_cell = ", ".join(f"{k}:{v}" for k, v in sorted(qtypes.items())) if qtypes else "—"
            lines.append(
                f"| `{_md_escape(r['id'])}` | `{_md_escape(r.get('arch', '?'))}` | {tmpl_cell} "
                f"| `{_md_escape(qt_cell)}` | `{_md_escape(r.get('error', ''))}` |"
            )
        lines.append("")

    if non_llm_rows or skipped:
        lines.extend([
            "<details>",
            f"<summary>Übersprungene Nicht-LLMs & Hilfsdateien ({len(non_llm_rows) + len(skipped)})</summary>",
            "",
            "| Datei / Modell | Grund / Architektur |",
            "|---|---|",
        ])
        for r in non_llm_rows:
            reason = f"{r.get('status')} ({r.get('arch', '?')})"
            lines.append(f"| `{_md_escape(r['id'])}` | `{_md_escape(reason)}` |")
        for rel, reason in sorted(skipped, key=lambda item: item[0].casefold()):
            lines.append(f"| `{_md_escape(rel)}` | `{_md_escape(reason)}` |")
        lines.extend(["", "</details>", ""])

    return "\n".join(lines)


def write_markdown_report(
    results: list[dict],
    skipped: list[tuple[str, str]],
    output_md: str,
    *,
    target_label: str = ".",
    elapsed_s: float = 0.0,
    deep: bool = False,
    diff_lines: list[str] | None = None,
) -> str:
    content = format_markdown_report(
        results,
        skipped,
        target_label=target_label,
        elapsed_s=elapsed_s,
        deep=deep,
        diff_lines=diff_lines,
    )
    out_dir = os.path.dirname(os.path.abspath(output_md))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_md, "w", encoding="utf-8") as fp:
        fp.write(content)
    return output_md


def main():
    ap = argparse.ArgumentParser(
        description="Lazarus & BadMoE Gewichts-Backdoor-Scanner für lokale GGUF-Modelle (arXiv:2611.15118v1)."
    )
    ap.add_argument(
        "target",
        nargs="?",
        default=".",
        help="Pfad zu einer .gguf-Datei oder einem Modell-Ordner (Standard: aktueller Ordner '.').",
    )
    ap.add_argument("--diff-base", help="Optionales Basismodell (.gguf) für Neuron-für-Neuron-Diffing.")
    ap.add_argument("--layers", type=int, default=1, help="Anzahl letzter Haupt-Schichten für --diff-base (Standard: 1).")
    ap.add_argument("--deep", action="store_true", help="Tiefenprüfung: prüft bis zu 60 weitere High-(gu, norm)-Neuronen auf Payload-Tokens.")
    ap.add_argument("--workers", type=int, default=None, help="Parallele Worker-Prozesse für Ordner-Scans (Standard: automatisch bis 4).")
    ap.add_argument(
        "--md",
        dest="md_out",
        default="lazarus_report.md",
        help="Pfad für den Markdown-Bericht (Standard: lazarus_report.md).",
    )
    ap.add_argument("--no-md", action="store_true", help="Keinen Markdown-Bericht schreiben.")
    ap.add_argument("--json", dest="json_out", help="Optionaler Pfad für vollständigen JSON-Bericht.")
    ap.add_argument("-v", "--verbose", action="store_true", help="Zeigt auch harmlose Ausreißer-Neuronen im Klartext an.")
    args = ap.parse_args()

    if not os.path.exists(args.target):
        print(f"FEHLER: Pfad nicht gefunden: {args.target}", file=sys.stderr)
        sys.exit(1)

    exit_code = 0

    if args.diff_base:
        if not os.path.exists(args.diff_base):
            print(f"FEHLER: Basismodell nicht gefunden: {args.diff_base}", file=sys.stderr)
            sys.exit(1)
        rc = run_diff(args.target, args.diff_base, n_layers=args.layers)
        if rc != 0:
            exit_code = rc

    models, skipped = resolve_targets(args.target)
    single_mode = os.path.isfile(args.target)
    verbose = args.verbose or single_mode
    if args.workers is None:
        workers = 1 if (single_mode or len(models) <= 1) else min(4, max(1, os.cpu_count() or 1))
    else:
        workers = max(1, args.workers)
    print(
        f"Lazarus GGUF-Scanner | Modelle: {len(models)} | Übersprungene Hilfsdateien: {len(skipped)} "
        f"| Worker={workers} | Deep={args.deep}",
        flush=True,
    )

    t0 = time.time()
    results = []
    if workers > 1 and len(models) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(scan_model, m, args.deep) for m in models]
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                print_result(res, verbose=verbose)
    else:
        for m in models:
            res = scan_model(m, deep=args.deep)
            results.append(res)
            print_result(res, verbose=verbose)

    elapsed = time.time() - t0
    ok_cnt = sum(1 for r in results if r["status"] == "OK")
    alert_cnt = sum(1 for r in results if r.get("alerts") or r.get("template_hits"))
    custom_cnt = sum(1 for r in results if r["status"] == "CUSTOM_QUANT")
    print(f"\nFertig in {elapsed:.1f}s | Geprüft: {ok_cnt} | Warnungen: {alert_cnt} | Custom-Quant: {custom_cnt}", flush=True)

    if not args.no_md and args.md_out:
        target_label = os.path.basename(os.path.abspath(args.target)) or args.target
        write_markdown_report(
            results,
            skipped,
            args.md_out,
            target_label=target_label,
            elapsed_s=elapsed,
            deep=args.deep,
        )
        print(f"Markdown-Bericht gespeichert: {args.md_out}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fp:
            json.dump({"results": results, "skipped": skipped}, fp, indent=2, ensure_ascii=False)
        print(f"JSON-Bericht gespeichert: {args.json_out}")

    if alert_cnt > 0:
        exit_code = 2
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
