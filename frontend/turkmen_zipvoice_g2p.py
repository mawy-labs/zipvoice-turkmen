#!/usr/bin/env python3
"""Turkmen Text -> Exact ZipVoice IPA Token Frontend (pure Python, zero torch).

Pipeline:
    raw text -> normalize_turkmen()
             -> Loan Guard (alveolar s/z, crisp b, single stress) / clean overrides
             -> RHVoiceTurkmenG2P (g2p_phonemes: preserves long vowels & native θ/ð/ŋ/assimilation,
                skips pg2p's over-aggressive a->o / e->j / i->j distortions)
             -> single primary stress normalization (keep final stress if >1)
             -> exact ZipVoice tokens.txt IPA symbols (100% pretrained coverage, 0 OOVs).
"""

from __future__ import annotations

import os
import pathlib
import re
import sys
from typing import Optional

THIS_DIR = pathlib.Path(os.path.abspath(__file__)).parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

try:
    from .rhvoice_g2p import RHVoiceTurkmenG2P, strip_stress
    from .turkmen_tn import normalize_turkmen
except ImportError:
    try:
        from rhvoice_g2p import RHVoiceTurkmenG2P, strip_stress
        from turkmen_tn import normalize_turkmen
    except ImportError:
        raise

DEFAULT_TOKENS_PATH = THIS_DIR.parent / "onnx" / "tokens.txt"

# Every symbol in every list below is asserted to exist in zipvoice_tokens.txt at load time.
_RHV_VOWEL_TO_IPA: dict[str, list[str]] = {
    "a": ["ɑ"],
    "aa": ["ɑ", "ː"],
    "ax": ["ə"],
    "ae": ["æ"],
    "aae": ["æ", "ː"],
    "e": ["e"],
    "ee": ["e", "ː"],
    "i": ["i"],
    "ii": ["i", "ː"],
    "o": ["o"],
    "oo": ["o", "ː"],
    "ox": ["ø"],
    "oox": ["ø", "ː"],
    "u": ["u"],
    "uu": ["u", "ː"],
    "ux": ["y"],
    "uux": ["y", "ː"],
    "y": ["ɯ"],
    "yy": ["ɯ", "ː"],
}

_RHV_CONS_TO_IPA: dict[str, list[str]] = {
    "b": ["b"],
    "bw": ["β"],
    "d": ["d"],
    "dh": ["ð"],
    "dzh": ["d", "ʒ"],
    "f": ["f"],
    "g": ["ɡ"],
    "gv": ["ɣ"],
    "h": ["h"],
    "hh": ["x"],
    "j": ["j"],
    "k": ["k"],
    "l": ["l"],
    "m": ["m"],
    "n": ["n"],
    "ng": ["ŋ"],
    "p": ["p"],
    "r": ["r"],
    "s": ["s"],
    "sh": ["ʃ"],
    "t": ["t"],
    "th": ["θ"],
    "ts": ["t", "s"],
    "tsh": ["t", "ʃ"],
    "v": ["w"],
    "vv": ["v"],
    "z": ["z"],
    "zh": ["ʒ"],
}

# Clean phonetic Turkmen Latin -> IPA used for loanwords & OOV fallback (alveolar s/z, crisp b).
_LATIN_TO_IPA: dict[str, list[str]] = {
    "a": ["ɑ"],
    "ä": ["æ"],
    "b": ["b"],
    "c": ["s"],
    "ç": ["t", "ʃ"],
    "d": ["d"],
    "e": ["e"],
    "f": ["f"],
    "g": ["ɡ"],
    "h": ["h"],
    "i": ["i"],
    "j": ["d", "ʒ"],
    "ž": ["ʒ"],
    "k": ["k"],
    "l": ["l"],
    "m": ["m"],
    "n": ["n"],
    "ň": ["ŋ"],
    "o": ["o"],
    "ö": ["ø"],
    "p": ["p"],
    "q": ["k"],
    "r": ["r"],
    "s": ["s"],
    "ş": ["ʃ"],
    "t": ["t"],
    "u": ["u"],
    "ü": ["y"],
    "v": ["v"],
    "w": ["w"],
    "x": ["k", "s"],
    "y": ["ɯ"],
    "ý": ["j"],
    "z": ["z"],
}

_LATIN_VOWELS = frozenset("aäeioöuüy")

# Clean exact overrides for words where RHVoice gives a colloquial/distorted output.
_EXACT_IPA_OVERRIDES: dict[str, list[str]] = {
    "hawa": ["h", "ɑ", "w", "ˈ", "ɑ"],
    "sagat": ["θ", "ɑ", "ː", "ˈ", "ɑ", "t"],
    "öňki": ["ø", "ː", "ŋ", "k", "ˈ", "i"],
    "güni": ["ɡ", "y", "ː", "n", "ˈ", "i"],
    "wideo": ["w", "ˈ", "i", "ː", "d", "e", "j", "o"],
    "kofe": ["k", "o", "ː", "f", "ˈ", "e"],
    "radio": ["r", "ˈ", "ɑ", "d", "i", "o"],
    "audio": ["ˈ", "ɑ", "u", "d", "i", "o"],
    "foto": ["f", "ˈ", "o", "t", "o"],
    "maýlar": ["m", "ɑ", "ː", "j", "l", "ˈ", "ɑ", "ː", "r"],
    "goýbermäliň": ["ɡ", "o", "j", "b", "ˈ", "e", "r", "m", "æ", "l", "i", "ː", "ŋ"],
    "kesgitläliň": ["k", "e", "θ", "ɡ", "i", "t", "l", "ˈ", "æ", "ː", "l", "i", "ː", "ŋ"],
}

_ACRONYM_PHRASE_IPA: dict[str, list[str]] = {
    "es em es": list("es em ˈes"),
    "ji pi es": list("dʒiːpiːˈes"),
    "pe de ef": list("pe de ˈef"),
    "we pe en": list("we pe ˈen"),
    "ýu es bi": list("juː es bˈiː"),
    "eý pi aý": list("ej piː ˈɑj"),
    "o ti pi": list("oː tiː pˈiː"),
    "ýu er el": list("juː er ˈel"),
    "aý di": list("ɑj dˈiː"),
    "eý aý": list("ej ˈɑj"),
}

_BR_MONTH_PREFIXES = ("dekabr", "noýabr", "oktýabr", "sentýabr")

_HYPHEN_OVERRIDES: dict[str, list[str]] = {
    "ýa-da": ["j", "ɑ", "ː", "d", "ˈ", "ɑ"],
}

_IPA_VOWELS = frozenset("ɑəæeioøuyɯ")

_Q_SUFFIXES = (
    "ynmy", "inmi", "unmy", "ünmi", "akmy", "ekmi", "ýarmy", "ýärmi",
    "ýanmy", "ýänmi", "dimi", "dymy", "dumy", "dümi", "ňmy", "ňmi",
    "zmy", "zmi", "smy", "smi", "army", "ermi", "yňmy", "iňmi",
)

# Genitive singular nouns ending in -alyň / -eliň (keep short stressed -ɯŋ / -iŋ).
_GENITIVE_AL_EL_NOUNS = frozenset({
    "aýalyň", "aksakgalyň", "jemalyň", "annajemalyň", "akjemalyň",
    "oguljemalyň", "aýjemalyň", "žurnalyň", "wokzalyň", "generalyň",
    "ahalyň", "malyň", "zalyň", "şemalyň", "ykbalyň", "kanalyň",
    "mytgalyň", "hyýalyň", "mysalyň", "sowalyň", "peliň", "eliň",
    "ýeliň", "seliň", "teliň", "beliň",
})

_REDUPLICATED_RE = re.compile(
    r"([A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç]+(?:be|ba|me|ma))-([A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç]+)",
    re.IGNORECASE,
)

_LOAN_CHARS = frozenset("žfvcqx")
_LOAN_PREFIXES = ("st", "sp", "sk", "pr", "tr", "kr", "fl", "ps", "pl")
_LOAN_WORDS = frozenset({
    "watsap", "ýutub", "waý", "faý", "aýfon", "gugl", "çatjipiti", "blutuz",
    "androýd", "noutbuk", "podkast", "imeýl", "dollar", "ýewro", "kilogram",
    "kilometr", "santimetr", "millimetr", "gigabaýt", "megabaýt", "kilobaýt",
    "sekunt", "stadion", "stansiýa", "sport", "internet", "programma",
    "redaktor", "režissýor", "telefon", "telewizor", "fakultet", "sistema",
    "sistem", "žurnal", "žurnalist", "bagaž", "garaž", "etaž", "žanr",
    "infrastruktura", "orkestr", "býudžet", "montaž", "link", "wideo",
    "futbol", "smartfon", "serwer", "serwis", "skaner", "restoran", "standart",
    "stambul", "studiýa", "tekst", "brauzer", "dizaýn", "status", "biznes",
    "kredit", "bank", "kamera", "kompýuter", "kafe", "kino", "metro", "taksi",
    "awtobus", "poçta", "adres", "nomer", "kod", "parol", "profil", "faýl",
    "papka", "ekran", "knopka", "menu", "kanal", "gruppa", "çat", "mesaj",
    "plýus", "minus", "sim", "instagram", "telegram", "tiktok", "model",
    "motiw", "original", "polimer", "informatika",
})
_LOAN_STEMS = (
    "watsap", "ýutub", "aýfon", "gugl", "çatjipiti", "blutuz", "androýd",
    "noutbuk", "podkast", "imeýl", "dollar", "ýewro", "kilogram", "kilometr",
    "santimetr", "millimetr", "gigabaýt", "megabaýt", "kilobaýt", "sekunt",
    "stadion", "stansiýa", "sport", "internet", "programm", "redaktor",
    "režissýor", "telefon", "telewizor", "fakultet", "sistem", "žurnal",
    "bagaž", "garaž", "etaž", "žanr", "infrastruktur", "orkestr", "býudžet",
    "montaž", "link", "wideo", "futbol", "smartfon", "serwer", "serwis",
    "skaner", "restoran", "standart", "stambul", "studiýa", "tekst", "brauzer",
    "dizaýn", "status", "biznes", "kredit", "kamera", "kompýuter", "awtobus",
    "instagram", "telegram", "tiktok", "original", "informatika", "polimer",
    "plýus", "minus", "akkaunt", "aktýor",
)

_KEEP_PUNCT = frozenset(" ,.!?:;-'")
def _replace_seq(tokens: list[str], old: list[str], new: list[str]) -> list[str]:
    n = len(old)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i:i + n] == old:
            out.extend(new)
            i += n
        else:
            out.append(tokens[i])
            i += 1
    return out


_ACRONYM_RE_PART = "|".join(re.escape(k) for k in sorted(_ACRONYM_PHRASE_IPA, key=len, reverse=True))
_CHUNK_RE = re.compile(
    rf"((?<![A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç])(?:{_ACRONYM_RE_PART})(?![A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç])|ýa-da|[A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç]+(?:be|ba|me|ma)-[A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç]+|[A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç]+|-)",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç]+")


def load_token_map(path: pathlib.Path | str = DEFAULT_TOKENS_PATH) -> dict[str, int]:
    """Load ZipVoice `tokens.txt` mapping token string -> integer ID."""
    mapping: dict[str, int] = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        tok, idx = line.rsplit("\t", 1)
        mapping[tok] = int(idx)
    return mapping


def _validate_mapping(token_map: dict[str, int]) -> None:
    missing: set[str] = set()
    for seq in (
        *_RHV_VOWEL_TO_IPA.values(),
        *_RHV_CONS_TO_IPA.values(),
        *_LATIN_TO_IPA.values(),
        *_EXACT_IPA_OVERRIDES.values(),
        *_HYPHEN_OVERRIDES.values(),
        *_ACRONYM_PHRASE_IPA.values(),
        ["ˈ"],
        list(_KEEP_PUNCT),
    ):
        for tok in seq:
            if tok not in token_map:
                missing.add(tok)
    if missing:
        raise ValueError(f"Tokens missing from ZipVoice tokens.txt: {sorted(missing)}")


def _is_loanword(low: str) -> bool:
    if low in _LOAN_WORDS:
        return True
    if any(ch in _LOAN_CHARS for ch in low):
        return True
    if low.startswith(_LOAN_PREFIXES):
        return True
    if any(low.startswith(st) for st in _LOAN_STEMS):
        return True
    return False


def _keep_single_final_stress(tokens: list[str]) -> list[str]:
    """Keep at most one primary stress marker per word (the last one, matching Turkmen stress)."""
    stress_idx = [i for i, t in enumerate(tokens) if t == "ˈ"]
    if len(stress_idx) <= 1:
        return tokens
    drop = set(stress_idx[:-1])
    return [t for i, t in enumerate(tokens) if i not in drop]


class TurkmenZipVoiceG2P:
    """Converts Turkmen Latin text into exact ZipVoice IPA tokens & IDs (0 OOVs)."""

    def __init__(
        self,
        tokens_path: pathlib.Path | str = DEFAULT_TOKENS_PATH,
        g2p: Optional[RHVoiceTurkmenG2P] = None,
        *,
        rhvoice_data_dir: Optional[pathlib.Path | str] = None,
        rhvoice_fixes_path: Optional[pathlib.Path | str] = None,
    ) -> None:
        self.token_map = load_token_map(tokens_path)
        _validate_mapping(self.token_map)
        if g2p is not None:
            self.g2p = g2p
        elif rhvoice_data_dir is not None or rhvoice_fixes_path is not None:
            kwargs = {}
            if rhvoice_data_dir is not None:
                kwargs["lang_dir"] = rhvoice_data_dir
            if rhvoice_fixes_path is not None:
                kwargs["fixes_path"] = rhvoice_fixes_path
            self.g2p = RHVoiceTurkmenG2P(**kwargs)
        else:
            self.g2p = RHVoiceTurkmenG2P()
        self._word_cache: dict[str, tuple[list[str], bool]] = {}
        self.loan_words_hit: set[str] = set()
        self.fallback_words: set[str] = set()
        self.unknown_rhv_phonemes: set[str] = set()

    def _phonemize_clean_latin(self, low: str) -> list[str]:
        """Clean deterministic Latin -> IPA with alveolar s/z, crisp b, and single final stress."""
        out: list[str] = []
        last_vowel_out_idx: Optional[int] = None
        for ch in low:
            if ch in _LATIN_TO_IPA:
                if ch in _LATIN_VOWELS:
                    last_vowel_out_idx = len(out)
                out.extend(_LATIN_TO_IPA[ch])
        if last_vowel_out_idx is not None:
            out.insert(last_vowel_out_idx, "ˈ")
        return out

    def _phonemize_word_part(self, word: str) -> tuple[list[str], bool]:
        """Return (ipa_tokens, used_rhvoice) for a single alphabetic Turkmen word."""
        low = word.lower()
        if low in self._word_cache:
            return self._word_cache[low]

        # 1. Exact override
        if low in _EXACT_IPA_OVERRIDES:
            out = list(_EXACT_IPA_OVERRIDES[low])
            self._word_cache[low] = (out, True)
            return out, True

        # 2. Loan Guard (prevents s/z -> θ/ð lisp, b -> β, and distorted vowel reduction)
        if _is_loanword(low):
            self.loan_words_hit.add(low)
            out = self._phonemize_clean_latin(low)
            self._word_cache[low] = (out, True)
            return out, True

        # 3. RHVoice g2p_phonemes (preserves long vowels, native θ/ð, assimilation; avoids pg2p distortions)
        tr = self.g2p.transcribe_word(low)
        ph_list = tr.get("g2p_phonemes") or []
        if not ph_list:
            tokens = self._fallback_word(low)
            self._word_cache[low] = (tokens, False)
            return tokens, False

        out = []
        ok = True
        for ph in ph_list:
            base, stressed = strip_stress(ph)
            if base in _RHV_VOWEL_TO_IPA:
                if stressed:
                    out.append("ˈ")
                out.extend(_RHV_VOWEL_TO_IPA[base])
            elif base in _RHV_CONS_TO_IPA:
                out.extend(_RHV_CONS_TO_IPA[base])
            else:
                self.unknown_rhv_phonemes.add(base)
                ok = False
                break

        if not ok or not out:
            tokens = self._fallback_word(low)
            self._word_cache[low] = (tokens, False)
            return tokens, False

        out = _keep_single_final_stress(out)

        # Inflected sagat* words (e.g. sagatda, sagatdan, sagatly): use soft /θɑː.../ instead of hard /ɡ/
        if low.startswith("sagat") and len(low) > 5:
            if out[:3] == ["θ", "ɑ", "ɡ"]:
                out = ["θ", "ɑ", "ː"] + out[3:]
            elif out[:4] == ["θ", "ɑ", "ː", "ɡ"]:
                out = ["θ", "ɑ", "ː"] + out[4:]

        # Inflected umyt* words (e.g. umytly, umytsyz, umytlar): keep stressed long /umˈɯːt.../
        if low.startswith("umyt") and len(low) > 4:
            unstressed = [t for t in out if t != "ˈ"]
            if unstressed[:4] == ["u", "m", "ɯ", "t"]:
                out = ["u", "m", "ˈ", "ɯ", "ː", "t"] + unstressed[4:]

        # Hortative -alyň / -eliň / -äliň verbs: lengthen final /ɯːŋ/ or /iːŋ/
        if len(low) >= 6 and low not in _GENITIVE_AL_EL_NOUNS:
            if low.endswith("alyň") and out[-4:] == ["l", "ˈ", "ɯ", "ŋ"]:
                out = out[:-4] + ["l", "ˈ", "ɯ", "ː", "ŋ"]
            elif low.endswith(("eliň", "äliň")) and out[-4:] == ["l", "ˈ", "i", "ŋ"]:
                out = out[:-4] + ["l", "ˈ", "i", "ː", "ŋ"]

        # Fix RHVoice consonant-drop over-assimilations (spelling-gated)
        if "nb" in low:
            out = _replace_seq(out, ["n", "β"], ["n", "b"])
        if "ýb" in low:
            out = _replace_seq(out, ["j", "β"], ["j", "b"])
        if "zd" in low:
            out = _replace_seq(out, ["ð", "ð"], ["ð", "d"])
        if "ndir" in low:
            out = _replace_seq(out, ["n", "n", "i", "r"], ["n", "d", "i", "r"])
        if "ndyr" in low:
            out = _replace_seq(out, ["n", "n", "ɯ", "r"], ["n", "d", "ɯ", "r"])
        if low.startswith("habar"):
            out = _replace_seq(out, ["h", "ɑ", "β"], ["h", "ɑ", "b"])
        if low.startswith(_BR_MONTH_PREFIXES):
            out = _replace_seq(out, ["ɑ", "β", "r"], ["ɑ", "ː", "b", "r"])
            out = _replace_seq(out, ["β", "r"], ["b", "r"])
            if "nd" in low:
                out = _replace_seq(out, ["n", "n"], ["n", "d"])
            if "ˈ" not in out:
                vpos = [i for i, t in enumerate(out) if t in _IPA_VOWELS]
                if vpos:
                    out.insert(vpos[-1], "ˈ")

        # Negative/front -mäliň verbs (U10 winner v3_b_stress_ae: goýbermäliň -> ɡojbermˈæːliːŋ)
        if low.endswith("mäliň") and out[-7:] == ["æ", "ː", "l", "ˈ", "i", "ː", "ŋ"]:
            out = out[:-7] + ["ˈ", "æ", "ː", "l", "i", "ː", "ŋ"]
        elif low.endswith("mäliň") and out[-6:] == ["æ", "ː", "l", "ˈ", "i", "ŋ"]:
            out = out[:-6] + ["ˈ", "æ", "ː", "l", "i", "ː", "ŋ"]

        # Unstressed question particle -my / -mi: shift primary stress one syllable left
        if (
            len(low) >= 6
            and low.endswith(_Q_SUFFIXES)
            and (out[-3:] == ["m", "ˈ", "ɯ"] or out[-3:] == ["m", "ˈ", "i"])
        ):
            out = [t for t in out if t != "ˈ"]
            vowel_positions = [i for i, t in enumerate(out) if t in _IPA_VOWELS]
            if len(vowel_positions) >= 2:
                out.insert(vowel_positions[-2], "ˈ")

        self._word_cache[low] = (out, True)
        return out, True

    def _fallback_word(self, low: str) -> list[str]:
        self.fallback_words.add(low)
        return self._phonemize_clean_latin(low)

    def text_to_tokens(
        self,
        text: str,
        *,
        use_tech_map: bool = True,
        strip_tags: bool = True,
    ) -> list[str]:
        norm = normalize_turkmen(text, expand_tech_words=use_tech_map, strip_tags=strip_tags)
        parts = _CHUNK_RE.split(norm)
        tokens: list[str] = []
        for part in parts:
            if not part:
                continue
            if part.lower() in _ACRONYM_PHRASE_IPA:
                tokens.extend(_ACRONYM_PHRASE_IPA[part.lower()])
                continue
            if part.lower() in _HYPHEN_OVERRIDES:
                tokens.extend(_HYPHEN_OVERRIDES[part.lower()])
                continue
            m_red = _REDUPLICATED_RE.fullmatch(part)
            if m_red and m_red.group(1).lower()[:-2] == m_red.group(2).lower():
                first_toks, _ = self._phonemize_word_part(m_red.group(1))
                second_toks, _ = self._phonemize_word_part(m_red.group(2))
                first_clean = ["b" if t == "β" else t for t in first_toks if t != "ˈ"]
                tokens.extend(first_clean)
                tokens.extend(second_toks)
            elif "-" in part and part != "-":
                for idx_sub, sub in enumerate(part.split("-")):
                    if idx_sub > 0 and tokens and tokens[-1] != " ":
                        tokens.append("-")
                    if sub and _WORD_RE.fullmatch(sub):
                        wtoks, _ = self._phonemize_word_part(sub)
                        tokens.extend(wtoks)
            elif _WORD_RE.fullmatch(part):
                wtoks, _used_rhv = self._phonemize_word_part(part)
                tokens.extend(wtoks)
            elif part == "-":
                if tokens and tokens[-1] != " ":
                    tokens.append("-")
            else:
                for ch in part:
                    if ch in _KEEP_PUNCT:
                        if ch == " ":
                            if tokens and tokens[-1] != " ":
                                tokens.append(" ")
                        else:
                            tokens.append(ch)
                    elif ch == '"':
                        continue
        while tokens and tokens[-1] == " ":
            tokens.pop()
        for tok in tokens:
            if tok not in self.token_map:
                raise AssertionError(f"OOV token {tok!r} generated for text: {text!r}")
        return tokens

    def tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [self.token_map[t] for t in tokens]

    def text_to_ipa(
        self,
        text: str,
        *,
        use_tech_map: bool = True,
        strip_tags: bool = True,
    ) -> str:
        return "".join(self.text_to_tokens(text, use_tech_map=use_tech_map, strip_tags=strip_tags))


if __name__ == "__main__":
    fe = TurkmenZipVoiceG2P()
    sample = "Salam! Sagat 14:30-da 2026-njy ýylyň täze žurnal we umyt barada Ýutub-dan wideo iberýän."
    norm = normalize_turkmen(sample)
    toks = fe.text_to_tokens(sample)
    ids = fe.tokens_to_ids(toks)
    print("RAW :", sample)
    print("TN  :", norm)
    print("IPA :", "".join(toks))
    print("LEN :", len(toks), "tokens,", len(ids), "ids (0 OOV)")
