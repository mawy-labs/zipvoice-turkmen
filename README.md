# ZipVoice Turkmen (24 kHz, Distilled ONNX)

Lightweight, CPU-friendly **24 kHz Turkmen (`tk`) text-to-speech** from **[Mawy Labs](https://mawylabs.com)**, fine-tuned and 2-stage distilled from [`k2-fsa/ZipVoice`](https://github.com/k2-fsa/ZipVoice) (`ZipVoice-Distill`).

**Weights & Audio Demos:** [huggingface.co/mawy-labs/zipvoice-turkmen](https://huggingface.co/mawy-labs/zipvoice-turkmen) · **Audio Showcase:** [Live Space](https://huggingface.co/spaces/mawy-labs/zipvoice-turkmen-demo) · **Clone Your Voice Free:** [Open in Google Colab](https://colab.research.google.com/github/mawy-labs/zipvoice-turkmen/blob/main/zipvoice_turkmen_voice_cloning.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mawy-labs/zipvoice-turkmen/blob/main/zipvoice_turkmen_voice_cloning.ipynb)

This repository contains the standalone Python inference engine (`synthesizer.py`), Turkmen text normalization and IPA G2P frontend (`frontend/`), configuration (`config.json`), and a bundled CC-0 Turkmen reference clip (`reference.wav` / `reference.txt`). ONNX model weights live on Hugging Face and are downloaded automatically via `from_pretrained()`.

---

## Highlights

- **INT8 (~124 MB, CPU) & FP32 (~473 MB, GPU / max fidelity):** Run INT8 on CPU with **0 MB VRAM**, or switch to FP32 with `CUDAExecutionProvider`.
- **2-stage distilled flow matching:** Natural 24 kHz Turkmen speech in **8 steps** by default (`guidance_scale=3.0`, `speed=0.92`).
- **Built-in Turkmen Text Normalization (`frontend/turkmen_tn.py`):** Handles numbers, ordinals with vowel harmony (`2026-njy`), times (`09:30-da`), negative temperatures (`-4°C`), currencies (`TMT`, `$`, `€`, `£`, `₺`, `₽`, `RON`), percentages and ranges (`10-15%`), phone numbers (`+993 ...`), units (`kg`, `km`, `ml`, `TB`), markdown stripping, and spoken acronyms (`SMS`, `PDF`, `GPS`, `VPN`, `USB`, `API`, `OTP`, `URL`, `ID`, `AI`, `PIN`).
- **Native Turkmen IPA Frontend (`frontend/turkmen_zipvoice_g2p.py`):** Preserves vowel length, interdental/alveolar contrast, and consonant clusters, with a Loan Guard for modern tech/loanwords and **0 OOV tokens**.
- **Zero-shot voice cloning:** Uses the bundled CC-0 reference clip by default, or any clean 3–8 s Turkmen reference WAV + transcript.
- **Minimal dependencies:** Zero runtime dependency on `ZipVoice`, `lhotse`, `k2`, or `piper_phonemize`.

---

## Model Variants (hosted on Hugging Face)

| Variant | Files | Size | Recommended Target | Measured CPU RTF (4 threads, 8 steps) |
| :--- | :--- | :---: | :--- | :---: |
| **`int8`** *(default)* | `onnx/text_encoder_int8.onnx` + `onnx/fm_decoder_int8.onnx` | **~124 MB** | CPU / edge / low-memory (`0 MB` VRAM) | **~1.07–1.20** |
| **`fp32`** | `onnx/text_encoder.onnx` + `onnx/fm_decoder.onnx` | **~473 MB** | GPU (`CUDAExecutionProvider`) / max fidelity | **~2.38** (CPU) |

Both variants use [`charactr/vocos-mel-24khz`](https://huggingface.co/charactr/vocos-mel-24khz) (~54 MB, downloaded automatically on first run and cached locally).

---

## Quickstart

### Installation

```bash
pip install -r requirements.txt
```

### Download Weights & Synthesize (INT8 Default)

```python
from synthesizer import TurkmenZipVoiceONNX

# Downloads only the INT8 ONNX variant (~124 MB) from Hugging Face
tts = TurkmenZipVoiceONNX.from_pretrained("mawy-labs/zipvoice-turkmen", variant="int8", num_threads=4)
meta = tts.synthesize_to_file(
    "Ertir sagat 09:30-da duşuşygymyz bar, howa -4°C bolar.",
    "output.wav",
)
print(meta)
```

### FP32 / GPU (`onnxruntime-gpu`)

```python
tts = TurkmenZipVoiceONNX.from_pretrained(
    "mawy-labs/zipvoice-turkmen",
    variant="fp32",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
wav, sr, meta = tts.synthesize("Salam! Bu gün howa örän gowy.")
```

### Zero-Shot Voice Cloning

```python
meta = tts.synthesize_to_file(
    "Salam! Bu ýörite ses bilen öndürilen synag ýazgysydyr.",
    "cloned.wav",
    ref_wav="my_speaker.wav",
    ref_text="Şol ýazgydaky takyk türkmençe tekst.",
    num_step=8,
    speed=0.92,
)
```

### CLI

```bash
python synthesizer.py \
  --variant int8 \
  --text "Hawa, düşündim! SMS arkaly PDF resminamany iberdik." \
  --out out.wav
```

---

## License & Attribution

- **Model weights (on Hugging Face):** `CC-BY-NC-4.0` (inherited from [`k2-fsa/ZipVoice`](https://github.com/k2-fsa/ZipVoice)).
- **Standalone inference code & Turkmen text normalization:** Apache License 2.0.
- **Vocoder:** [`charactr/vocos-mel-24khz`](https://huggingface.co/charactr/vocos-mel-24khz) (MIT).
- **G2P FST data (`frontend/rhvoice_data/`):** [RHVoice](https://github.com/RHVoice/RHVoice) (LGPL-2.1-or-later).
- **Bundled reference clip (`reference.wav`):** CC0 1.0 (from [`mawy-labs/omnivoice-turkmen`](https://huggingface.co/mawy-labs/omnivoice-turkmen)).

See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for full notices.

Published by **[Mawy Labs](https://mawylabs.com)**.
