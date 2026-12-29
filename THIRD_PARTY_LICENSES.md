# Third-Party Notices & Licenses

This release combines the following upstream components:

## 1. ZipVoice Architecture & Pretrained Base
- **Source:** [`k2-fsa/ZipVoice`](https://github.com/k2-fsa/ZipVoice)
- **Code license:** Apache License 2.0
- **Pretrained base weights:** CC-BY-NC-4.0 (inherited by this fine-tuned and distilled checkpoint)

## 2. Neural Vocoder
- **Source:** [`charactr/vocos-mel-24khz`](https://huggingface.co/charactr/vocos-mel-24khz) (downloaded at runtime or supplied locally via `vocoder_path`)
- **License:** MIT License

## 3. Turkmen G2P FST Resources (`frontend/rhvoice_data/`)
- **Source:** [RHVoice](https://github.com/RHVoice/RHVoice) Turkmen language FST tables (`downcase.fst`, `g2g.fst`, `g2p.fst`, `pg2p.fst`) with lightweight dictionary overrides (`turkmen_fixes.txt`).
- **License:** GNU Lesser General Public License v2.1 or later (LGPL-2.1-or-later)

## 4. Bundled Default Reference Audio (`reference.wav` / `reference.txt`)
- **Source:** [`mawy-labs/omnivoice-turkmen`](https://huggingface.co/mawy-labs/omnivoice-turkmen) (resampled to 24 kHz mono with 100 ms trailing silence padding)
- **License:** CC0 1.0 Universal (Public Domain Dedication)

All remaining standalone inference code and Turkmen text-normalization utilities (`synthesizer.py`, `frontend/turkmen_tn.py`, `frontend/turkmen_zipvoice_g2p.py`) are distributed by Mawy Labs under the Apache License 2.0.
