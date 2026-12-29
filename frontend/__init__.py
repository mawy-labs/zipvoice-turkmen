"""Standalone Turkmen text normalization & ZipVoice IPA G2P frontend."""

from .turkmen_tn import normalize_turkmen
from .turkmen_zipvoice_g2p import TurkmenZipVoiceG2P

__all__ = ["normalize_turkmen", "TurkmenZipVoiceG2P"]
