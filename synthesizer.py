#!/usr/bin/env python3
"""Standalone Turkmen ZipVoice-Distill ONNX Synthesizer (INT8 & FP32).

Supports:
  - Bundled default CC-0 Turkmen reference prompt (`reference.wav` + `reference.txt`)
  - Zero-shot voice cloning via custom `(ref_wav, ref_text)`
  - INT8 (CPU-friendly, ~124 MB) and FP32 (max fidelity / GPU, ~472 MB) ONNX variants
  - Automatic download of only the selected variant via `from_pretrained()`

Zero dependency on the ZipVoice repo, lhotse, k2, or piper_phonemize.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import time
from typing import Optional

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torchaudio
from vocos import Vocos

try:
    from .frontend import TurkmenZipVoiceG2P, normalize_turkmen
except ImportError:
    from frontend import TurkmenZipVoiceG2P, normalize_turkmen

PKG_DIR = pathlib.Path(os.path.abspath(__file__)).parent
DEFAULT_REPO_ID = "mawy-labs/zipvoice-turkmen"
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _get_time_steps(
    t_start: float = 0.0,
    t_end: float = 1.0,
    num_step: int = 8,
    t_shift: float = 0.5,
) -> torch.Tensor:
    timesteps = torch.linspace(t_start, t_end, num_step + 1)
    return t_shift * timesteps / (1.0 + (t_shift - 1.0) * timesteps)


def _rms_norm(wav: torch.Tensor, target_rms: float) -> tuple[torch.Tensor, float]:
    rms = float(torch.sqrt(torch.mean(torch.square(wav))).item())
    if rms < target_rms and rms > 1e-8:
        wav = wav * (target_rms / rms)
    return wav, rms


class _VocosFbank:
    """Exact match to ZipVoice's VocosFbank (24 kHz, n_fft=1024, hop=256, 100 mels, log power=1)."""

    def __init__(self, sample_rate: int = 24000, n_fft: int = 1024, hop_length: int = 256, n_mels: int = 100):
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.fbank = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            center=True,
            power=1,
        )

    def extract(self, samples: torch.Tensor, sampling_rate: int) -> torch.Tensor:
        if sampling_rate != self.sample_rate:
            samples = torchaudio.functional.resample(samples, sampling_rate, self.sample_rate)
        if samples.ndim == 1:
            samples = samples.unsqueeze(0)
        elif samples.shape[0] > 1:
            samples = samples.mean(dim=0, keepdim=True)
        mel = self.fbank(samples).clamp(min=1e-7).log()
        mel = mel.reshape(-1, mel.shape[-1]).t()  # (T, n_mels)
        num_frames = int(samples.shape[1] // self.hop_length)
        if mel.shape[0] > num_frames:
            mel = mel[:num_frames]
        elif mel.shape[0] < num_frames:
            mel = mel.unsqueeze(0)
            mel = torch.nn.functional.pad(
                mel, (0, 0, 0, num_frames - mel.shape[1]), mode="replicate"
            ).squeeze(0)
        return mel


class TurkmenZipVoiceONNX:
    """Self-contained Turkmen TTS engine (ZipVoice-Distill ONNX, INT8 or FP32)."""

    def __init__(
        self,
        model_dir: pathlib.Path | str = PKG_DIR,
        *,
        variant: Optional[str] = None,
        num_threads: Optional[int] = None,
        providers: Optional[list[str]] = None,
        vocoder_path: Optional[str] = None,
    ) -> None:
        self.model_dir = pathlib.Path(model_dir)
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.onnx_dir = self.model_dir / "onnx"

        self.variant = str(variant or self.config.get("default_variant", "int8")).lower()
        variants = self.config["variants"]
        if self.variant not in variants:
            raise ValueError(f"Unknown variant {self.variant!r}. Available: {sorted(variants)}")

        self.num_step = int(self.config.get("num_step", 8))
        self.guidance_scale = float(self.config.get("guidance_scale", 3.0))
        self.speed = float(self.config.get("speed", 0.92))
        self.t_shift = float(self.config.get("t_shift", 0.5))
        self.feat_scale = float(self.config.get("feat_scale", 0.1))
        self.target_rms = float(self.config.get("target_rms", 0.1))
        self.sample_rate = int(self.config.get("sample_rate", 24000))
        threads = int(num_threads if num_threads is not None else self.config.get("num_threads", 4))

        te_path = self.model_dir / variants[self.variant]["text_encoder"]
        fm_path = self.model_dir / variants[self.variant]["fm_decoder"]
        if not te_path.is_file() or not fm_path.is_file():
            raise FileNotFoundError(
                f"Missing ONNX files for variant {self.variant!r}: {te_path}, {fm_path}"
            )

        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = threads
        sess_opts.intra_op_num_threads = threads
        prov = providers or ["CPUExecutionProvider"]

        self.text_encoder = ort.InferenceSession(str(te_path), sess_options=sess_opts, providers=prov)
        self.fm_decoder = ort.InferenceSession(str(fm_path), sess_options=sess_opts, providers=prov)
        self.feat_dim = int(self.fm_decoder.get_modelmeta().custom_metadata_map["feat_dim"])

        self._te_in = [i.name for i in self.text_encoder.get_inputs()]
        self._te_out = self.text_encoder.get_outputs()[0].name
        self._fm_in = [i.name for i in self.fm_decoder.get_inputs()]
        self._fm_out = self.fm_decoder.get_outputs()[0].name

        rhv_dir = self.model_dir / "frontend" / "rhvoice_data"
        self.frontend = TurkmenZipVoiceG2P(
            tokens_path=self.onnx_dir / "tokens.txt",
            rhvoice_data_dir=rhv_dir if rhv_dir.is_dir() else None,
        )
        self.fbank = _VocosFbank(sample_rate=self.sample_rate)

        if vocoder_path:
            vp = pathlib.Path(vocoder_path)
            self.vocoder = Vocos.from_hparams(str(vp / "config.yaml"))
            sd = torch.load(str(vp / "pytorch_model.bin"), map_location="cpu", weights_only=True)
            self.vocoder.load_state_dict(sd)
        else:
            self.vocoder = Vocos.from_pretrained(self.config.get("vocoder_repo", "charactr/vocos-mel-24khz"))
        self.vocoder.eval()

        # Prompt feature cache keyed by (resolved_wav_path, ref_text)
        self._prompt_cache: dict[tuple[str, str], dict] = {}
        self.default_ref_wav = self.model_dir / self.config.get("default_ref_wav", "reference.wav")
        ref_text_file = self.model_dir / self.config.get("default_ref_text", "reference.txt")
        self.default_ref_text = ref_text_file.read_text(encoding="utf-8").strip()
        self._default_prompt = self._prepare_prompt(self.default_ref_wav, self.default_ref_text, pad_tail_ms=0)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        *,
        variant: str = "int8",
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        **kwargs,
    ) -> "TurkmenZipVoiceONNX":
        """Download only the selected variant from Hugging Face Hub and load the synthesizer."""
        from huggingface_hub import snapshot_download

        var = variant.lower()
        if var == "int8":
            onnx_patterns = ["onnx/text_encoder_int8.onnx", "onnx/fm_decoder_int8.onnx"]
        elif var == "fp32":
            onnx_patterns = ["onnx/text_encoder.onnx", "onnx/fm_decoder.onnx"]
        else:
            raise ValueError(f"Unknown variant {variant!r}. Choose 'int8' or 'fp32'.")

        local_dir = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            allow_patterns=[
                "config.json",
                "synthesizer.py",
                "reference.wav",
                "reference.txt",
                "onnx/model.json",
                "onnx/tokens.txt",
                "frontend/**",
                *onnx_patterns,
            ],
        )
        return cls(model_dir=local_dir, variant=var, **kwargs)

    def _prepare_prompt(
        self,
        ref_wav: pathlib.Path | str,
        ref_text: str,
        *,
        pad_tail_ms: int = 100,
    ) -> dict:
        rp = pathlib.Path(ref_wav).expanduser().resolve()
        clean_text = ref_text.strip()
        if not rp.is_file():
            raise FileNotFoundError(f"Reference audio not found: {rp}")
        if not clean_text:
            raise ValueError("ref_text must be a non-empty transcript of ref_wav.")

        key = (str(rp), clean_text)
        if key in self._prompt_cache:
            return self._prompt_cache[key]

        wav_np, sr = sf.read(str(rp), dtype="float32")
        wav_t = torch.from_numpy(wav_np)
        if wav_t.ndim == 1:
            wav_t = wav_t.unsqueeze(0)
        else:
            wav_t = wav_t.t().mean(dim=0, keepdim=True)
        if int(sr) != self.sample_rate:
            wav_t = torchaudio.functional.resample(wav_t, int(sr), self.sample_rate)

        # Ensure a short trailing silence tail to prevent start-of-utterance clipping
        if pad_tail_ms > 0:
            tail_samples = int(self.sample_rate * (pad_tail_ms / 1000.0))
            check_len = min(tail_samples, wav_t.shape[1])
            tail_rms = float(torch.sqrt(torch.mean(torch.square(wav_t[:, -check_len:]))).item()) if check_len else 0.0
            if tail_rms > 0.005:
                wav_t = torch.cat([wav_t, torch.zeros(1, tail_samples, dtype=wav_t.dtype)], dim=1)

        wav_norm, prompt_rms = _rms_norm(wav_t, self.target_rms)
        prompt_feats = self.fbank.extract(wav_norm, self.sample_rate).unsqueeze(0) * self.feat_scale
        ref_ipa = self.frontend.text_to_ipa(clean_text)
        prompt_ids = [self.frontend.token_map[ch] for ch in ref_ipa]

        entry = {
            "prompt_features": prompt_feats,
            "prompt_tokens": torch.tensor([prompt_ids], dtype=torch.int64),
            "prompt_features_len": torch.tensor(prompt_feats.size(1), dtype=torch.int64),
            "prompt_rms": prompt_rms,
            "ref_ipa": ref_ipa,
        }
        self._prompt_cache[key] = entry
        return entry

    def _chunk_text(self, text: str, max_tokens: int = 240) -> list[tuple[str, list[int]]]:
        ipa = self.frontend.text_to_ipa(text)
        if not ipa:
            return []
        ids = [self.frontend.token_map[ch] for ch in ipa]
        if len(ids) <= max_tokens:
            return [(ipa, ids)]
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]
        chunks: list[tuple[str, list[int]]] = []
        cur_txt = ""
        for s in sents:
            cand = f"{cur_txt} {s}".strip() if cur_txt else s
            c_ipa = self.frontend.text_to_ipa(cand)
            if len(c_ipa) <= max_tokens or not cur_txt:
                cur_txt = cand
            else:
                p_ipa = self.frontend.text_to_ipa(cur_txt)
                chunks.append((p_ipa, [self.frontend.token_map[ch] for ch in p_ipa]))
                cur_txt = s
        if cur_txt:
            p_ipa = self.frontend.text_to_ipa(cur_txt)
            chunks.append((p_ipa, [self.frontend.token_map[ch] for ch in p_ipa]))
        return chunks

    def _infer_chunk(
        self,
        token_ids: list[int],
        vdata: dict,
        *,
        num_step: int,
        guidance_scale: float,
        speed: float,
    ) -> tuple[np.ndarray, float, float]:
        tokens = torch.tensor([token_ids], dtype=torch.int64)
        speed_t = torch.tensor(speed, dtype=torch.float32)

        t0 = time.perf_counter()
        te_out = self.text_encoder.run(
            [self._te_out],
            {
                self._te_in[0]: tokens.numpy(),
                self._te_in[1]: vdata["prompt_tokens"].numpy(),
                self._te_in[2]: vdata["prompt_features_len"].numpy(),
                self._te_in[3]: speed_t.numpy(),
            },
        )[0]
        text_cond = torch.from_numpy(te_out)
        batch_size, num_frames, _ = text_cond.shape
        pf_len = int(vdata["prompt_features_len"].item())

        timesteps = _get_time_steps(0.0, 1.0, num_step, self.t_shift)
        x = torch.randn(batch_size, num_frames, self.feat_dim)
        speech_cond = torch.nn.functional.pad(
            vdata["prompt_features"], (0, 0, 0, num_frames - pf_len)
        )
        gs_t = torch.tensor(guidance_scale, dtype=torch.float32)

        for step in range(num_step):
            v_np = self.fm_decoder.run(
                [self._fm_out],
                {
                    self._fm_in[0]: timesteps[step].numpy(),
                    self._fm_in[1]: x.numpy(),
                    self._fm_in[2]: text_cond.numpy(),
                    self._fm_in[3]: speech_cond.numpy(),
                    self._fm_in[4]: gs_t.numpy(),
                },
            )[0]
            x = x + torch.from_numpy(v_np) * (timesteps[step + 1] - timesteps[step])

        pred = x[:, pf_len:, :].permute(0, 2, 1) / self.feat_scale
        t1 = time.perf_counter()
        with torch.no_grad():
            wav = self.vocoder.decode(pred).squeeze(1).clamp(-1.0, 1.0)
        if vdata["prompt_rms"] < self.target_rms:
            wav = wav * (vdata["prompt_rms"] / self.target_rms)
        t2 = time.perf_counter()
        return wav.squeeze(0).cpu().numpy().astype(np.float32), (t1 - t0), (t2 - t1)

    def synthesize(
        self,
        text: str,
        *,
        ref_wav: Optional[pathlib.Path | str] = None,
        ref_text: Optional[str] = None,
        num_step: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        speed: Optional[float] = None,
        target_sr: Optional[int] = None,
        seed: Optional[int] = 42,
    ) -> tuple[np.ndarray, int, dict]:
        if (ref_wav is None) != (ref_text is None):
            raise ValueError("Provide both ref_wav and ref_text for custom voice cloning.")
        vdata = self._default_prompt if ref_wav is None else self._prepare_prompt(ref_wav, ref_text)

        n_step = int(self.num_step if num_step is None else num_step)
        g_scale = float(self.guidance_scale if guidance_scale is None else guidance_scale)
        spd = float(self.speed if speed is None else speed)
        if seed is not None:
            torch.manual_seed(int(seed))

        chunks = self._chunk_text(text)
        if not chunks:
            return np.zeros(0, dtype=np.float32), int(target_sr or self.sample_rate), {
                "audio_s": 0.0, "wall_s": 0.0, "rtf": 0.0, "variant": self.variant, "ipa": "",
            }

        gap = np.zeros(int(self.sample_rate * 0.08), dtype=np.float32)
        wav_parts: list[np.ndarray] = []
        tot_model_s = 0.0
        tot_voc_s = 0.0
        for idx, (_ipa, ids) in enumerate(chunks):
            part, ms, vs = self._infer_chunk(
                ids, vdata, num_step=n_step, guidance_scale=g_scale, speed=spd
            )
            if idx > 0:
                wav_parts.append(gap)
            wav_parts.append(part)
            tot_model_s += ms
            tot_voc_s += vs

        wav_out = np.concatenate(wav_parts, axis=0) if len(wav_parts) > 1 else wav_parts[0]
        out_sr = self.sample_rate
        if target_sr is not None and int(target_sr) != self.sample_rate:
            wav_out = torchaudio.functional.resample(
                torch.from_numpy(wav_out).unsqueeze(0), self.sample_rate, int(target_sr)
            ).squeeze(0).numpy().astype(np.float32)
            out_sr = int(target_sr)

        audio_s = len(wav_out) / max(1, out_sr)
        wall_s = tot_model_s + tot_voc_s
        return wav_out, out_sr, {
            "audio_s": round(audio_s, 3),
            "model_s": round(tot_model_s, 3),
            "vocoder_s": round(tot_voc_s, 3),
            "wall_s": round(wall_s, 3),
            "rtf": round(wall_s / max(1e-6, audio_s), 4),
            "variant": self.variant,
            "num_step": n_step,
            "speed": spd,
            "guidance_scale": g_scale,
            "norm": normalize_turkmen(text),
            "ipa": " ".join(c[0] for c in chunks),
        }

    def synthesize_to_file(
        self,
        text: str,
        out_path: pathlib.Path | str,
        **kwargs,
    ) -> dict:
        wav, sr, meta = self.synthesize(text, **kwargs)
        sf.write(str(out_path), np.clip(wav, -1.0, 1.0), sr, subtype="PCM_16")
        return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="ZipVoice-Distill Turkmen ONNX TTS (INT8 / FP32)")
    parser.add_argument("--text", required=True, help="Turkmen text to synthesize")
    parser.add_argument("--out", required=True, help="Output WAV path")
    parser.add_argument("--variant", default="int8", choices=("int8", "fp32"), help="ONNX model variant")
    parser.add_argument("--ref-wav", default=None, help="Optional custom 3-8s reference WAV for voice cloning")
    parser.add_argument("--ref-text", default=None, help="Exact Turkmen transcript of --ref-wav")
    parser.add_argument("--num-step", type=int, default=None)
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--target-sr", type=int, default=None)
    parser.add_argument("--num-threads", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tts = TurkmenZipVoiceONNX(variant=args.variant, num_threads=args.num_threads)
    meta = tts.synthesize_to_file(
        args.text,
        args.out,
        ref_wav=args.ref_wav,
        ref_text=args.ref_text,
        num_step=args.num_step,
        speed=args.speed,
        guidance_scale=args.guidance_scale,
        target_sr=args.target_sr,
        seed=args.seed,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
