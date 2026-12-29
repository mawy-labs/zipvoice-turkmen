"""Pure-Python reader & G2P frontend for local RHVoice Turkmen FSTs (strictly read-only)."""

from __future__ import annotations

import os
import pathlib
import re
import struct
from dataclasses import dataclass
from typing import Any

try:
    from .turkmen_text import clean_turkmen_latin, turkmen_latin_to_cyrillic_with_map
except ImportError:
    from turkmen_text import clean_turkmen_latin, turkmen_latin_to_cyrillic_with_map

RHVOICE_LANG_DIR = pathlib.Path(os.path.abspath(__file__)).parent / "rhvoice_data"
RHVOICE_FIXES_PATH = RHVOICE_LANG_DIR / "turkmen_fixes.txt"

# RHVoice uses FST symbol IDs: 0 = <eps>, 1 = identity/boundary, 2..n_sym+1 = file symbol table.
EPS_ID = 0
ID_OFFSET = 2


@dataclass
class BinaryFST:
    """Compact RHVoice binary FST (big-endian)."""

    symbols: list[str]
    sym_to_id: dict[str, int]
    id_to_sym: dict[int, str]
    states: list[tuple[bool, list[tuple[int, int, int]]]]

    @classmethod
    def load(cls, path: pathlib.Path | str) -> "BinaryFST":
        data = pathlib.Path(path).read_bytes()
        pos = 0
        n_sym = struct.unpack_from(">H", data, pos)[0]
        pos += 2
        syms: list[str] = []
        for _ in range(n_sym):
            ln = data[pos]
            pos += 1
            syms.append(data[pos : pos + ln].decode("utf-8"))
            pos += ln
        n_states = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        states: list[tuple[bool, list[tuple[int, int, int]]]] = []
        for _ in range(n_states):
            is_final = bool(data[pos])
            pos += 1
            n_arcs = struct.unpack_from(">I", data, pos)[0]
            pos += 4
            arcs = [struct.unpack_from(">IHH", data, pos + 8 * i) for i in range(n_arcs)]
            pos += 8 * n_arcs
            states.append((is_final, arcs))
        if pos != len(data):
            raise ValueError(f"FST byte mismatch for {path}: consumed {pos} of {len(data)}")
        sym_to_id = {s: idx + ID_OFFSET for idx, s in enumerate(syms)}
        id_to_sym = {0: "", 1: "#"}
        for idx, s in enumerate(syms):
            id_to_sym[idx + ID_OFFSET] = s
        return cls(symbols=syms, sym_to_id=sym_to_id, id_to_sym=id_to_sym, states=states)

    def translate(self, tokens: list[str], max_expansions: int = 200_000) -> list[str] | None:
        """BFS/DFS deterministic FST transduction (handles epsilon inputs/outputs cleanly)."""
        in_ids: list[int] = []
        for t in tokens:
            if t == "#":
                in_ids.append(1)
            elif t in self.sym_to_id:
                in_ids.append(self.sym_to_id[t])
            else:
                return None

        n_in = len(in_ids)
        # Stack items: (state, pos, out_tuple). Track visited (state, pos) to prevent epsilon loops.
        # Prefer consuming input / deterministic first valid path.
        stack: list[tuple[int, int, list[int]]] = [(0, 0, [])]
        visited: set[tuple[int, int]] = set()
        steps = 0
        while stack and steps < max_expansions:
            steps += 1
            st, pos, out = stack.pop()
            is_final, arcs = self.states[st]
            if pos == n_in and is_final:
                # Check exact match immediately
                return [self.id_to_sym[o] for o in out if o != 0]
            if (st, pos) in visited:
                continue
            visited.add((st, pos))
            # Push in reverse so earlier arcs are tried first
            cur_in = in_ids[pos] if pos < n_in else None
            for nxt, inp, oup in reversed(arcs):
                if inp == EPS_ID:
                    if nxt != st or oup != EPS_ID:
                        stack.append((nxt, pos, out + ([oup] if oup != EPS_ID else [])))
                elif cur_in is not None and inp == cur_in:
                    stack.append((nxt, pos + 1, out + ([oup] if oup != EPS_ID else [])))
        return None


def load_turkmen_fixes(path: pathlib.Path | str = RHVOICE_FIXES_PATH) -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Load exact (`word=repl`) and prefix (`stem=repl*`) entries from turkmen_fixes.txt."""
    exact: dict[str, str] = {}
    prefixes: list[tuple[str, str]] = []
    for raw in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().lower()
        v = v.strip().lower()
        if v.endswith("*"):
            prefixes.append((k, v[:-1]))
        else:
            exact[k] = v
    # Longest prefix first
    prefixes.sort(key=lambda kv: len(kv[0]), reverse=True)
    return exact, prefixes


def _apply_fixes(word: str, exact: dict[str, str], prefixes: list[tuple[str, str]]) -> tuple[str, bool]:
    w = word.lower()
    if w in exact:
        return exact[w], True
    for pfx, repl in prefixes:
        if w.startswith(pfx):
            return repl + w[len(pfx) :], True
    return w, False


def _g2g_token_to_g2p_tokens(ch: str, g2p_syms: set[str]) -> list[str]:
    """Map RHVoice g2g output chars (with `:`, `~`, etc.) to g2p input tokens."""
    # Note: RHVoice g2g uses lowercase + ':' for length, '~' for alveolar, '+' for stress
    if ch in g2p_syms:
        return [ch]
    up = ch.upper()
    if up in g2p_syms:
        return [up]
    return [ch]


class RHVoiceTurkmenG2P:
    """Read-only wrapper over RHVoice's Turkmen FST pipeline."""

    def __init__(
        self,
        lang_dir: pathlib.Path = RHVOICE_LANG_DIR,
        fixes_path: pathlib.Path = RHVOICE_FIXES_PATH,
    ) -> None:
        self.downcase = BinaryFST.load(lang_dir / "downcase.fst")
        self.g2g = BinaryFST.load(lang_dir / "g2g.fst")
        self.g2p = BinaryFST.load(lang_dir / "g2p.fst")
        self.pg2p = BinaryFST.load(lang_dir / "pg2p.fst")
        self.exact_fixes, self.prefix_fixes = load_turkmen_fixes(fixes_path)
        self.g2p_syms = set(self.g2p.symbols)

    def _apply_pg2p_vowel_harmony(self, ph_only: list[str]) -> tuple[list[str], bool]:
        """Run RHVoice's vowel-harmony/length pg2p.fst over vowel+# projection, keeping consonants."""
        pg_syms = set(self.pg2p.symbols)
        proj_idx = [i for i, p in enumerate(ph_only) if p in pg_syms]
        if not proj_idx:
            return ph_only, True
        proj = ["#"] + [ph_only[i] for i in proj_idx] + ["#"]
        out = self.pg2p.translate(proj)
        if out is None:
            return ph_only, False
        # Reconstruct realized vowel phonemes: `_l` marks length, `_r` marks rounded realization
        items: list[tuple[str, bool, bool]] = []
        for tok in out:
            if tok in ("#", "-", "_a", "_d", "_s", "*", "+", "!", "$", ";", "%", "^", "|"):
                continue
            if tok == "_l" and items:
                p, _l, r = items[-1]
                items[-1] = (p, True, r)
            elif tok == "_r" and items:
                p, l, _r = items[-1]
                items[-1] = (p, l, True)
            elif tok.startswith("/"):
                items.append((tok, False, False))
        if len(items) != len(proj_idx):
            return ph_only, False

        long_map = {
            "a": "aa", "ae": "aae", "e": "ee", "i": "ii",
            "o": "oo", "ox": "oox", "u": "uu", "ux": "uux", "y": "yy",
        }
        rebuilt = list(ph_only)
        for src_i, (tok, is_long, _is_round) in zip(proj_idx, items):
            if tok == "/j":
                rebuilt[src_i] = "/j"
                continue
            base, stressed = strip_stress(tok)
            st = "1" if stressed else "0"
            if is_long and base in long_map:
                base = long_map[base]
            rebuilt[src_i] = f"/{base}{st}"
        return rebuilt, True

    def _run_g2g_then_g2p(self, word_or_fixed: str, skip_g2g: bool = False) -> tuple[str, list[str], list[str], dict[str, Any]]:
        """Run g2g -> g2p -> pg2p on a lowercase Turkmen Latin word (or turkmen_fixes string)."""
        chars = list(word_or_fixed.lower())
        if skip_g2g:
            g2g_out = None
            g2g_tokens = chars
            g2g_str = word_or_fixed.lower()
        else:
            g2g_out = self.g2g.translate(chars)
            g2g_str = "".join(g2g_out) if g2g_out is not None else word_or_fixed.lower()
            g2g_tokens = g2g_out if g2g_out is not None else chars
        g2p_in: list[str] = []
        for t in g2g_tokens:
            if t in self.g2p_syms:
                g2p_in.append(t)
            elif t.upper() in self.g2p_syms:
                g2p_in.append(t.upper())
            elif t == "’":
                g2p_in.append("'")
            else:
                g2p_in.append(t)
        raw_ph = self.g2p.translate(g2p_in)
        if raw_ph is None and not skip_g2g:
            raw_ph = self.g2p.translate(chars)
        if raw_ph is None:
            return g2g_str, [], [], {"g2g_ok": g2g_out is not None, "g2p_ok": False, "pg2p_ok": False}

        ph_only = [t for t in raw_ph if t.startswith("/")]
        real_ph, pg2p_ok = self._apply_pg2p_vowel_harmony(ph_only)
        return g2g_str, ph_only, real_ph, {
            "g2g_ok": (g2g_out is not None) or skip_g2g,
            "g2p_ok": True,
            "pg2p_ok": pg2p_ok,
        }

    def transcribe_word(self, word: str) -> dict[str, Any]:
        fixed_word, fixed = _apply_fixes(word, self.exact_fixes, self.prefix_fixes)
        g2g_str, g2p_ph, pg2p_ph, flags = self._run_g2g_then_g2p(fixed_word, skip_g2g=fixed)
        # Note: if turkmen_fixes is a prefix rule without ':' or '~', keep suffix vowel lengths via g2g when helpful
        if fixed and not flags["g2p_ok"]:
            g2g_str, g2p_ph, pg2p_ph, flags = self._run_g2g_then_g2p(fixed_word, skip_g2g=False)
        return {
            "word": word,
            "fixed_word": fixed_word,
            "fix_applied": fixed,
            "g2g": g2g_str,
            "g2p_phonemes": g2p_ph,
            "pg2p_phonemes": pg2p_ph,
            **flags,
        }


# Vowel phoneme base (strip stress digit 0/1 and leading '/') -> (short_cyr, long_cyr)
_VOWEL_PH_TO_CYR = {
    "a": ("а", "а"),
    "aa": ("аа", "аа"),
    "ax": ("а", "а"),
    "ae": ("ә", "ә"),
    "aae": ("әә", "әә"),
    "e": ("е", "е"),
    "ee": ("ее", "ее"),
    "i": ("и", "и"),
    "ii": ("ии", "ии"),
    "o": ("о", "о"),
    "oo": ("оо", "оо"),
    "ox": ("ө", "ө"),
    "oox": ("өө", "өө"),
    "u": ("у", "у"),
    "uu": ("уу", "уу"),
    "ux": ("ү", "ү"),
    "uux": ("үү", "үү"),
    "y": ("ы", "ы"),
    "yy": ("ыы", "ыы"),
}


def strip_stress(ph: str) -> tuple[str, bool]:
    s = ph.lstrip("/")
    stressed = s.endswith("1")
    if s and s[-1] in ("0", "1"):
        s = s[:-1]
    return s, stressed


def phonemes_to_silero_cyrillic(
    word_latin: str,
    phonemes: list[str],
    *,
    expand_long_vowels: bool = True,
    apply_harmony: bool = False,
    long_mode: str = "double",
    stress_accent: bool = False,
) -> str:
    """Translate RHVoice Turkmen word phonemes into safe Silero Soviet Cyrillic.

    By default preserves Silero's native Turkmen consonants (с=th, з=dh, г, х, в)
    because zero-shot probes showed Bashkir ҫ/ҙ degraded tuk_2 quality, while
    explicitly expanding RHVoice's 9 hidden long-vowel pairs (e.g. ýanyna -> яанына).
    """
    std_cyr, _ = turkmen_latin_to_cyrillic_with_map(word_latin.lower())
    if not phonemes:
        return std_cyr

    # Extract ordered vowel phonemes from RHVoice output
    vowel_phs: list[tuple[str, bool]] = []
    for ph in phonemes:
        base, stressed = strip_stress(ph)
        if base in _VOWEL_PH_TO_CYR:
            vowel_phs.append((base, stressed))

    # Align RHVoice vowels to vowel positions in std_cyr (safe: never corrupts consonants or ligatures)
    silero_vowels = set("аеёиоуыэюяәөү")
    v_positions = [i for i, ch in enumerate(std_cyr) if ch in silero_vowels]
    if len(v_positions) != len(vowel_phs):
        return std_cyr

    out = list(std_cyr)
    # Build replacement per vowel position
    for pos, (vbase, stressed) in zip(v_positions, vowel_phs):
        orig_ch = std_cyr[pos]
        is_long = vbase in ("aa", "aae", "ee", "ii", "oo", "oox", "uu", "uux", "yy")
        # Optional pg2p harmony replacement for non-ligature simple vowels
        target_ch = orig_ch
        if apply_harmony and orig_ch not in ("я", "ю", "ё", "э"):
            short_base = vbase[0] if (is_long and len(vbase) == 2) else ("ae" if vbase == "aae" else ("ox" if vbase == "oox" else ("ux" if vbase == "uux" else vbase)))
            if orig_ch == "е":
                # Only harmonize non-initial 'е' to rounded 'ө' when pg2p outputs /ox or /oox
                if pos > 0 and short_base == "ox":
                    target_ch = "ө"
            else:
                target_ch = _VOWEL_PH_TO_CYR.get(short_base, (orig_ch, orig_ch))[0]

        if is_long and expand_long_vowels:
            if orig_ch == "я":
                rep = "яа"
            elif orig_ch == "ю":
                rep = "юу"
            elif orig_ch == "ё":
                rep = "ёо"
            elif orig_ch == "е":
                rep = "еэ" if pos == 0 else "ее"
            elif orig_ch == "э":
                rep = "ээ"
            else:
                rep = target_ch + target_ch
        else:
            rep = target_ch

        if stress_accent and stressed:
            rep = "+" + rep
        out[pos] = rep

    return "".join(out)


def convert_sentence_with_rhvoice(
    text_latin: str,
    g2p: RHVoiceTurkmenG2P,
    *,
    use_pg2p: bool = True,
    expand_long_vowels: bool = True,
    apply_harmony: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Convert a Turkmen Latin sentence using RHVoice G2P -> safe Silero Cyrillic."""
    cleaned, _ = clean_turkmen_latin(text_latin)
    parts = re.split(r"([A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç'’]+)", cleaned)
    out_parts: list[str] = []
    traces: list[dict[str, Any]] = []
    for part in parts:
        if not part:
            continue
        if re.fullmatch(r"[A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç'’]+", part):
            tr = g2p.transcribe_word(part)
            ph = tr["pg2p_phonemes"] if (use_pg2p and tr["pg2p_phonemes"]) else tr["g2p_phonemes"]
            cyr_rhv = phonemes_to_silero_cyrillic(
                part,
                ph,
                expand_long_vowels=expand_long_vowels,
                apply_harmony=apply_harmony,
            )
            std_cyr, _ = turkmen_latin_to_cyrillic_with_map(part.lower())
            tr["std_cyrillic"] = std_cyr
            tr["rhv_cyrillic"] = cyr_rhv
            traces.append(tr)
            out_parts.append(cyr_rhv)
        else:
            out_parts.append(part.lower())
    return "".join(out_parts), traces
