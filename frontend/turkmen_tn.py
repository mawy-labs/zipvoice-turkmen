#!/usr/bin/env python3
"""Deterministic Turkmen text normalizer (pure Python, zero external dependencies).

Handles:
- Unicode/punctuation cleanup (Ň -> ň, smart quotes, dashes, ellipses, optional [tag] stripping)
- Modern English/tech loanword respellings (optional via expand_tech_words=True)
- Phone numbers (+993 65 12 34 56 -> spoken pairs with commas)
- Clock times with optional case suffix (14:30-da, 09:05, 10:00)
- Currencies & percentages (150 TMT, $25, 25$, €10, 10€, %15, 15%)
- Ordinals (2026-njy, 1-nji, 4-nji, 10-njy) with vowel harmony and dört -> dördünji
- Digit + case suffixes (5-de, 10-da, 8-e, 4-e, 15-den, 2026-da)
- Decimals (2.34, 3,5) and standalone integers (0..999_999_999)
- Common abbreviations & units (kg, km, sm, mm, sag., min., sek., ş.m., m.ü.)
"""

from __future__ import annotations

import re

TK_WORD_MAP: dict[str, str] = {
    "WhatsApp": "Watsap",
    "YouTube": "Ýutub",
    "Wi-Fi": "Waý-faý",
    "WiFi": "Waý-faý",
    "iPhone": "Aýfon",
    "Google": "Gugl",
    "ChatGPT": "Çatjipiti",
    "Bluetooth": "Blutuz",
    "Android": "Androýd",
    "Laptop": "Noutbuk",
    "Podcast": "Podkast",
    "E-mail": "Imeýl",
    "Email": "Imeýl",
    "PDF": "pe de ef",
    "API": "eý pi aý",
    "VPN": "we pe en",
    "SMS": "es em es",
    "SIM": "sim",
    "AI": "eý aý",
    "USB": "ýu es bi",
    "GPS": "ji pi es",
    "OTP": "o ti pi",
    "ID": "aý di",
    "URL": "ýu er el",
    "PIN": "pin",
    "GB": "gigabaýt",
    "MB": "megabaýt",
    "KB": "kilobaýt",
    "TB": "terabaýt",
}

_ONES = ("nol", "bir", "iki", "üç", "dört", "bäş", "alty", "ýedi", "sekiz", "dokuz")
_TENS = ("", "on", "ýigrimi", "otuz", "kyrk", "elli", "altmyş", "ýetmiş", "segsen", "togsan")

_TK_VOWELS = frozenset("aäeioöuüy")
_FRONT_VOWELS = frozenset("äeiöü")
_ROUNDED_VOWELS = frozenset("oöuü")

_TK_BOUND_LEFT = r"(?<![A-Za-zÄÇŇÖŞÜÝŽäçňöşüýž])"
_TK_BOUND_RIGHT = r"(?![A-Za-zÄÇŇÖŞÜÝŽäçňöşüýž])"

_ABBREV_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(_TK_BOUND_LEFT + r"ş\.m\." + r"(?!\w)", re.IGNORECASE), "şeýle hem beýlekiler"),
    (re.compile(_TK_BOUND_LEFT + r"m\.ü\." + r"(?!\w)", re.IGNORECASE), "mysal üçin"),
    (re.compile(_TK_BOUND_LEFT + r"sag\.", re.IGNORECASE), "sagat"),
    (re.compile(_TK_BOUND_LEFT + r"min\.", re.IGNORECASE), "minut"),
    (re.compile(_TK_BOUND_LEFT + r"sek\.", re.IGNORECASE), "sekunt"),
)

_UNIT_AFTER_NUM = {
    "tmt": "manat",
    "kg": "kilogram",
    "km": "kilometr",
    "sm": "santimetr",
    "mm": "millimetr",
    "m": "metr",
    "l": "litr",
    "g": "gram",
    "gb": "gigabaýt",
    "mb": "megabaýt",
    "kb": "kilobaýt",
    "tb": "terabaýt",
    "ml": "millilitr",
    "ron": "leý",
}

_TAG_RE = re.compile(r"\[[^\]]*\]")
_MD_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_MD_CODE_RE = re.compile(r"`([^`]*)`")
_MD_EMPH_RE = re.compile(r"(\*\*|__|\*)")
_TWENTY_FOUR_SEVEN_RE = re.compile(r"(?<!\d)24/7(?!\d)")
_TEMP_RE = re.compile(r"(?<![A-Za-z0-9ÄÇŇÖŞÜÝŽäçňöşüýž])([+-]?\d+(?:[.,]\d+)?)\s*°\s*[Cc]?")
_KM_PER_H_RE = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*km/sag\.?(?![A-Za-zÄÇŇÖŞÜÝŽäçňöşüýž])", re.IGNORECASE)
_PHONE_RE = re.compile(
    r"(?<!\d)(\+?993[\s\-]?\d{2}[\s\-]?\d{2}[\s\-]?\d{2}[\s\-]?\d{2})(?!\d)"
)
_TIME_RE = re.compile(
    r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?:-([A-Za-zÄäÖöÜüŇňŽžÝýŞşÇç]+))?(?!\d)"
)
_ORDINAL_RE = re.compile(
    r"(?<!\d)(\d{1,9})-(?:njy|nji|ynjy|inji|unjy|ünji)" + _TK_BOUND_RIGHT,
    re.IGNORECASE,
)
_NUM_CASE_RE = re.compile(
    r"(?<!\d)(\d{1,9})-(da|de|dan|den|nyň|niň|yň|iň|a|e|ä|ny|ni|y|i|la|le|ly|li)" + _TK_BOUND_RIGHT,
    re.IGNORECASE,
)
_NUM_RANGE_RE = re.compile(r"(?<!\d)(\d{1,6})\s*[-–]\s*(\d{1,6})(?!\d)")
_NEG_NUM_RE = re.compile(r"(?<![A-Za-z0-9ÄÇŇÖŞÜÝŽäçňöşüýž])-(\d+(?:[.,]\d+)?)")
_CURR_PREFIX_RE = re.compile(r"([\$€£₺₽])(\d+(?:[.,]\d+)?)")
_CURR_SUFFIX_RE = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*([\$€£₺₽])")
_PCT_PREFIX_RE = re.compile(r"%(\d+(?:[.,]\d+)?)")
_PCT_SUFFIX_RE = re.compile(r"(?<!\d)(\d+(?:[.,]\d+)?)\s*%")
_NUM_UNIT_RE = re.compile(
    r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(TMT|RON|kg|km|sm|mm|TB|GB|MB|KB|ml)(?![A-Za-zÄÇŇÖŞÜÝŽäçňöşüýž])",
    re.IGNORECASE,
)
_DECIMAL_RE = re.compile(r"(?<!\d)(\d+)[.,](\d+)(?!\d)")
_INT_RE = re.compile(r"(?<!\d)(\d+)(?!\d)")


def _last_vowel(word: str) -> str:
    for ch in reversed(word.lower()):
        if ch in _TK_VOWELS:
            return ch
    return "a"


def _is_front(word: str) -> bool:
    return _last_vowel(word) in _FRONT_VOWELS


def _is_rounded(word: str) -> bool:
    return _last_vowel(word) in _ROUNDED_VOWELS


def _under_thousand(n: int) -> str:
    parts: list[str] = []
    hundreds, rem = divmod(n, 100)
    if hundreds:
        if hundreds > 1:
            parts.append(_ONES[hundreds])
        parts.append("ýüz")
    tens, ones = divmod(rem, 10)
    if tens:
        parts.append(_TENS[tens])
    if ones or not parts:
        parts.append(_ONES[ones])
    return " ".join(parts)


def number_to_turkmen(n: int) -> str:
    """Convert a non-negative integer (0..999_999_999) to spoken Turkmen words."""
    if n < 0:
        return "minus " + number_to_turkmen(-n)
    if n == 0:
        return "nol"
    if n >= 1_000_000_000:
        return " ".join(_ONES[int(d)] for d in str(n))

    parts: list[str] = []
    millions, rem = divmod(n, 1_000_000)
    if millions:
        parts.append(_under_thousand(millions))
        parts.append("million")
    thousands, rem = divmod(rem, 1_000)
    if thousands:
        if thousands > 1:
            parts.append(_under_thousand(thousands))
        parts.append("müň")
    if rem:
        parts.append(_under_thousand(rem))
    return " ".join(parts)


def _num_str_to_turkmen(raw: str) -> str:
    if len(raw) > 1 and raw.startswith("0"):
        return " ".join(_ONES[int(d)] for d in raw)
    return number_to_turkmen(int(raw))


def _number_or_decimal(raw: str) -> str:
    m = re.fullmatch(r"(\d+)[.,](\d+)", raw)
    if not m:
        return _num_str_to_turkmen(raw)
    whole, frac = m.group(1), m.group(2)
    frac_words = (
        " ".join(_ONES[int(d)] for d in frac)
        if frac.startswith("0") or len(frac) > 2
        else number_to_turkmen(int(frac))
    )
    return f"{number_to_turkmen(int(whole))} nokat {frac_words}"


def ordinal_turkmen(n: int) -> str:
    """Expand an integer into its Turkmen ordinal with vowel harmony (e.g. 4 -> dördünji)."""
    words = number_to_turkmen(n).split()
    last = words[-1]
    ends_vowel = last[-1] in _TK_VOWELS
    front = _is_front(last)
    rounded = _is_rounded(last)

    if last == "dört":
        words[-1] = "dördünji"
    elif ends_vowel:
        words[-1] = last + ("nji" if front else "njy")
    else:
        if front and rounded:
            suf = "ünji"
        elif front:
            suf = "inji"
        elif rounded:
            suf = "unjy"
        else:
            suf = "ynjy"
        words[-1] = last + suf
    return " ".join(words)


def attach_turkmen_case(word_phrase: str, suffix: str) -> str:
    """Attach a Turkmen case suffix to a spoken number phrase with vowel harmony & dört -> dörd-."""
    words = word_phrase.split()
    last = words[-1]
    suf = suffix.lower()
    front = _is_front(last)
    rounded = _is_rounded(last)
    ends_vowel = last[-1] in _TK_VOWELS

    if suf in ("da", "de"):
        real = "de" if front else "da"
    elif suf in ("dan", "den"):
        real = "den" if front else "dan"
    elif suf in ("a", "e", "ä"):
        real = "e" if front else "a"
        if last == "dört":
            last = "dörd"
    elif suf in ("ny", "ni", "y", "i"):
        if ends_vowel:
            real = "ni" if front else "ny"
        else:
            if last == "dört":
                last = "dörd"
            real = ("ü" if rounded else "i") if front else ("u" if rounded else "y")
    elif suf in ("nyň", "niň", "yň", "iň"):
        if ends_vowel:
            real = "niň" if front else "nyň"
        else:
            if last == "dört":
                last = "dörd"
            real = ("üň" if rounded else "iň") if front else ("uň" if rounded else "yň")
    elif suf in ("la", "le"):
        real = "le" if front else "la"
    elif suf in ("ly", "li"):
        real = ("lü" if rounded else "li") if front else ("lu" if rounded else "ly")
    else:
        real = suf

    words[-1] = last + real
    return " ".join(words)


def _expand_phone(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(1))
    # +993 XX XX XX XX
    if digits.startswith("993") and len(digits) == 11:
        rest = digits[3:]
        pairs = [rest[i : i + 2] for i in range(0, 8, 2)]
        spoken_pairs = [_num_str_to_turkmen(p) for p in pairs]
        return "plýus dokuz ýüz togsan üç, " + ", ".join(spoken_pairs)
    return ", ".join(_ONES[int(d)] for d in digits)


def _expand_time(match: re.Match[str]) -> str:
    hh_s, mm_s, suf = match.group(1), match.group(2), match.group(3)
    hh, mm = int(hh_s), int(mm_s)
    if mm == 0:
        phrase = number_to_turkmen(hh)
    elif mm_s.startswith("0"):
        phrase = f"{number_to_turkmen(hh)} nol {number_to_turkmen(mm)}"
    else:
        phrase = f"{number_to_turkmen(hh)} {number_to_turkmen(mm)}"
    if suf:
        phrase = attach_turkmen_case(phrase, suf)
    return phrase


def normalize_turkmen(
    text: str,
    *,
    expand_tech_words: bool = True,
    strip_tags: bool = True,
) -> str:
    """Normalize raw Turkmen text into clean spoken Latin words for G2P."""
    s = text or ""
    if strip_tags:
        s = _TAG_RE.sub(" ", s)

    # Strip raw LLM markdown syntax so live replies never leak formatting characters
    s = _MD_HEADING_RE.sub("", s)
    s = _MD_BULLET_RE.sub("", s)
    s = _MD_CODE_RE.sub(r"\1", s)
    s = _MD_EMPH_RE.sub("", s)

    s = (
        s.replace("Ň", "ň")
        .replace("„", '"')
        .replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("…", "...")
        .replace("—", ", ")
        .replace("–", "-")
        .replace("‑", "-")
    )

    if expand_tech_words:
        for src_w, dst_w in sorted(TK_WORD_MAP.items(), key=lambda kv: len(kv[0]), reverse=True):
            pat = re.compile(_TK_BOUND_LEFT + re.escape(src_w) + _TK_BOUND_RIGHT, flags=re.IGNORECASE)

            def _repl(match: re.Match[str], _dst: str = dst_w) -> str:
                orig = match.group(0)
                if orig.islower() and _dst[:1].isupper():
                    return _dst[0].lower() + _dst[1:]
                return _dst

            s = pat.sub(_repl, s)

    _CURR_WORD = {"$": "dollar", "€": "ýewro", "£": "funt", "₺": "lira", "₽": "rubl"}

    def _expand_temp(m: re.Match[str]) -> str:
        raw = m.group(1)
        if raw.startswith("-"):
            return f"minus {_number_or_decimal(raw[1:])} gradus"
        if raw.startswith("+"):
            return f"{_number_or_decimal(raw[1:])} gradus"
        return f"{_number_or_decimal(raw)} gradus"

    # Order matters: phones -> 24/7 -> temps -> km/sag -> times -> currencies/pct/units -> ordinals -> ranges -> number-cases -> negatives -> decimals -> ints -> abbrevs.
    s = _PHONE_RE.sub(_expand_phone, s)
    s = _TWENTY_FOUR_SEVEN_RE.sub("ýigrimi dört ýedi", s)
    s = _TEMP_RE.sub(_expand_temp, s)
    s = _KM_PER_H_RE.sub(lambda m: f"{_number_or_decimal(m.group(1))} kilometr sagatda", s)
    s = _TIME_RE.sub(_expand_time, s)
    s = _CURR_PREFIX_RE.sub(lambda m: f"{_number_or_decimal(m.group(2))} {_CURR_WORD[m.group(1)]}", s)
    s = _CURR_SUFFIX_RE.sub(lambda m: f"{_number_or_decimal(m.group(1))} {_CURR_WORD[m.group(2)]}", s)
    s = _PCT_PREFIX_RE.sub(lambda m: f"{_number_or_decimal(m.group(1))} göterim", s)
    s = _PCT_SUFFIX_RE.sub(lambda m: f"{_number_or_decimal(m.group(1))} göterim", s)
    s = _NUM_UNIT_RE.sub(
        lambda m: f"{_number_or_decimal(m.group(1))} {_UNIT_AFTER_NUM[m.group(2).lower()]}",
        s,
    )
    s = _ORDINAL_RE.sub(lambda m: ordinal_turkmen(int(m.group(1))), s)
    s = _NUM_RANGE_RE.sub(lambda m: f"{_num_str_to_turkmen(m.group(1))} {_num_str_to_turkmen(m.group(2))}", s)
    s = _NUM_CASE_RE.sub(
        lambda m: attach_turkmen_case(number_to_turkmen(int(m.group(1))), m.group(2)),
        s,
    )
    s = _NEG_NUM_RE.sub(lambda m: f"minus {_number_or_decimal(m.group(1))}", s)
    s = _DECIMAL_RE.sub(lambda m: _number_or_decimal(m.group(0)), s)
    s = _INT_RE.sub(lambda m: _num_str_to_turkmen(m.group(1)), s)

    for pat, repl in _ABBREV_MAP:
        s = pat.sub(repl, s)

    s = re.sub(r"\s+([,.!?:;])", r"\1", s)
    s = " ".join(s.split()).strip()
    return s
