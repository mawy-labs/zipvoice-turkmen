"""Deterministic Turkmen Latin -> Soviet Turkmen Cyrillic normalization & Silero tokenization."""

from __future__ import annotations

import re
from typing import Any

TURKMEN_LATIN_VOWELS = set("aäeioöuüyýAÄEIOÖUÜYÝ")

# Single-character Turkmen Latin -> Soviet Turkmen Cyrillic mapping.
# Note: 'ý' followed by a/u/o/e and initial/post-vowel 'e' are handled specially.
LATIN_TO_CYR_SINGLE: dict[str, str] = {
    "a": "а",
    "b": "б",
    "ç": "ч",
    "d": "д",
    "ä": "ә",
    "f": "ф",
    "g": "г",
    "h": "х",
    "i": "и",
    "j": "җ",
    "ž": "ж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "ň": "ң",
    "o": "о",
    "ö": "ө",
    "p": "п",
    "r": "р",
    "s": "с",
    "ş": "ш",
    "t": "т",
    "u": "у",
    "ü": "ү",
    "w": "в",
    "y": "ы",
    "z": "з",
    "ý": "й",
    "e": "е",
    # Rare loanword fallbacks
    "c": "с",
    "q": "к",
    "v": "в",
    "x": "кс",
}

# Mapping from Turkmen Latin letters to MMS_FA Roman alphabet (a-z).
LATIN_TO_MMS_FA: dict[str, str] = {
    "a": "a",
    "ä": "a",
    "b": "b",
    "c": "c",
    "ç": "c",
    "d": "d",
    "e": "e",
    "f": "f",
    "g": "g",
    "h": "h",
    "i": "i",
    "j": "j",
    "ž": "z",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "ň": "n",
    "o": "o",
    "ö": "o",
    "p": "p",
    "q": "k",
    "r": "r",
    "s": "s",
    "ş": "s",
    "t": "t",
    "u": "u",
    "ü": "u",
    "v": "v",
    "w": "v",
    "x": "ks",
    "y": "y",
    "ý": "y",
    "z": "z",
}

SILERO_TURK_VOWELS = set("аеёиоуыэюяәөү")
PUNCT_SET = set("!'+,-.:;?—… ")


def clean_turkmen_latin(text: str) -> tuple[str, dict[str, Any]]:
    """Strip bracketed paralinguistic tags (e.g. [laughter]), normalize dashes/ellipsis/whitespace."""
    raw = text or ""
    tags = re.findall(r"\[[^\]]*\]", raw)
    has_laughter = any("laughter" in t.lower() or "laugh" in t.lower() for t in tags)
    s = re.sub(r"\[[^\]]*\]", " ", raw)
    s = s.replace("…", "...").replace("—", "-").replace("–", "-").replace("‑", "-")
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace('"', "").replace(";", ",")
    # Fix stray spaces before punctuation introduced by tag removal
    s = re.sub(r"\s+([,.!?:;])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    meta = {
        "has_laughter": has_laughter,
        "removed_tags": tags,
        "original_len": len(raw),
    }
    return s, meta


def turkmen_latin_to_cyrillic_with_map(
    text_latin: str,
) -> tuple[str, list[tuple[int, int]]]:
    """Convert cleaned Turkmen Latin text to Soviet Turkmen Cyrillic.

    Returns:
        cyr_text: lowercased Cyrillic string ready for Silero V5 Turkic.
        char_map: list of (lat_start, lat_end) slices in `text_latin` for every char in `cyr_text`.
                  For 2-to-1 ligatures (ýa->я, ýu->ю, ýo->ё, initial/post-vowel ýe->е),
                  span covers both Latin characters. For '...' -> '…', span covers all 3 dots.
    """
    s = text_latin.lower()
    n = len(s)
    out_chars: list[str] = []
    char_map: list[tuple[int, int]] = []
    i = 0
    prev_is_letter = False
    prev_is_vowel = False

    while i < n:
        ch = s[i]
        nxt = s[i + 1] if i + 1 < n else ""

        # Collapse ASCII ellipsis '...' -> single '…' (present in Silero symbol_to_id)
        if s[i : i + 3] == "...":
            out_chars.append("…")
            char_map.append((i, i + 3))
            i += 3
            prev_is_letter = False
            prev_is_vowel = False
            continue

        # Ligatures with 'ý'
        if ch == "ý" and nxt in ("a", "u", "o"):
            lig = {"a": "я", "u": "ю", "o": "ё"}[nxt]
            out_chars.append(lig)
            char_map.append((i, i + 2))
            i += 2
            prev_is_letter = True
            prev_is_vowel = True
            continue

        if ch == "ý" and nxt == "e":
            if not prev_is_letter or prev_is_vowel:
                out_chars.append("е")
                char_map.append((i, i + 2))
            else:
                out_chars.append("й")
                char_map.append((i, i + 1))
                out_chars.append("е")
                char_map.append((i + 1, i + 2))
            i += 2
            prev_is_letter = True
            prev_is_vowel = True
            continue

        # Word-initial or post-vowel 'e' -> 'э'
        if ch == "e" and (not prev_is_letter or prev_is_vowel):
            out_chars.append("э")
            char_map.append((i, i + 1))
            i += 1
            prev_is_letter = True
            prev_is_vowel = True
            continue

        if ch in LATIN_TO_CYR_SINGLE:
            mapped = LATIN_TO_CYR_SINGLE[ch]
            for mch in mapped:
                out_chars.append(mch)
                char_map.append((i, i + 1))
            i += 1
            prev_is_letter = True
            prev_is_vowel = ch in TURKMEN_LATIN_VOWELS
            continue

        # Keep punctuation/space as-is
        out_chars.append(ch)
        char_map.append((i, i + 1))
        i += 1
        prev_is_letter = False
        prev_is_vowel = False

    return "".join(out_chars), char_map


def latin_to_cyrillic(text: str) -> str:
    """Convenience wrapper: raw Turkmen Latin -> Silero-ready Cyrillic."""
    cleaned, _ = clean_turkmen_latin(text)
    cyr, _ = turkmen_latin_to_cyrillic_with_map(cleaned)
    return cyr


def latin_to_mms_fa_tokens_with_map(
    text_latin: str,
) -> tuple[list[str], list[tuple[int, int]]]:
    """Convert cleaned Turkmen Latin text to MMS_FA word list and char-to-latin-index map.

    Returns:
        words: list of lowercase a-z words for MMS_FA tokenizer (spaces separate words).
        mms_char_map: flattened list of (lat_start, lat_end) matching every character across `"".join(words)`.
    """
    s = text_latin.lower()
    words: list[str] = []
    mms_char_map: list[tuple[int, int]] = []
    cur_chars: list[str] = []
    cur_spans: list[tuple[int, int]] = []

    for idx, ch in enumerate(s):
        if ch in LATIN_TO_MMS_FA:
            mapped = LATIN_TO_MMS_FA[ch]
            for mch in mapped:
                cur_chars.append(mch)
                cur_spans.append((idx, idx + 1))
        else:
            # Any non-letter (space, hyphen, punctuation) breaks MMS_FA word tokens
            if cur_chars:
                words.append("".join(cur_chars))
                mms_char_map.extend(cur_spans)
                cur_chars = []
                cur_spans = []

    if cur_chars:
        words.append("".join(cur_chars))
        mms_char_map.extend(cur_spans)

    return words, mms_char_map


def tokenize_silero(
    pkg_part: Any,
    text_cyrillic: str,
    speaker_id: int = 23,
) -> tuple[Any, str, list[str], list[int]]:
    """Tokenize Cyrillic text using the exact Silero package frontend.

    Returns:
        seq: LongTensor [1, T_tok]
        clean_text: normalized text returned by prepare_tts_model_input
        decoded_symbols: list[str] of length T_tok (starts with '|', ends with '~')
        kept_cyr_indices: list[int] mapping token index k in [1..T_tok-2] -> index in `text_cyrillic`
    """
    texts, _clean, breaks, rates, pitches, _sps = pkg_part.prepare_tts_model_input(
        text_cyrillic, False, [speaker_id], None
    )
    seq, _sd, _rate, _pc = pkg_part.merge_batch_model(texts, breaks, rates, pitches)
    ids = seq[0].tolist()
    decoded = [pkg_part.id_to_symbol[int(i)] for i in ids]
    # Keep track of which indices in text_cyrillic survived prepare_text_input filtering
    allowed = set(pkg_part.symbols[3:])
    raw_low = text_cyrillic.lower().replace("—", "–").replace("–", "–").replace("‑", "-")
    raw_low = re.sub(r"\s+", " ", raw_low).strip()
    kept_indices: list[int] = []
    # Match against texts[0] sequentially (ignoring collapsed spaces)
    target_str = texts[0]
    ti = 0
    for ri, ch in enumerate(raw_low):
        if ti < len(target_str) and ch == target_str[ti]:
            kept_indices.append(ri)
            ti += 1
        elif ch not in allowed:
            continue
    # Fallback exact match check
    if len(kept_indices) != len(ids) - 2:
        # Handle rare whitespace collapsing edge cases by direct alignment of raw text_cyrillic
        kept_indices = []
        raw_s = text_cyrillic.lower()
        ri = 0
        for tok in decoded[1:-1]:
            while ri < len(raw_s) and raw_s[ri] != tok:
                ri += 1
            if ri < len(raw_s):
                kept_indices.append(ri)
                ri += 1
            else:
                kept_indices.append(max(0, len(raw_s) - 1))
    assert decoded[0] == "|" and decoded[-1] == "~", f"Unexpected boundary tokens: {decoded[0]}, {decoded[-1]}"
    return seq, texts[0], decoded, kept_indices
