"""Commercial-safe Turkish TTS backends (Qwen3-TTS + Piper CPU fallback)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from creatorforge.agents.turkish_normalizer import normalize_turkish_for_tts
from creatorforge.config import ModelRegistry
from creatorforge.gpu.lease_manager import VRAMLeaseManager


@dataclass(slots=True)
class TTSResult:
    """Output of a TTS synthesis call."""

    audio_path: Path
    model_name: str
    normalized_text: str


class TTSBackend(Protocol):
    """Protocol for TTS engines."""

    async def synthesize(self, text: str, output_path: Path, ref_audio: Path | None = None) -> TTSResult:
        ...


class Qwen3TTSBackend:
    """Local Qwen3-TTS (Apache 2.0) running sequentially under VRAMLeaseManager."""

    def __init__(
        self,
        *,
        model_id: str = "erkamk/qwen3-0.6b-tr",
        registry_key: str = "qwen3-tts-0.6b-tr",
        registry: ModelRegistry,
        lease_manager: VRAMLeaseManager,
    ) -> None:
        self.spec = registry.get(registry_key, require_commercial_safe=True)
        self.model_id = model_id
        self.lease_manager = lease_manager

    async def synthesize(self, text: str, output_path: Path, ref_audio: Path | None = None) -> TTSResult:
        normalized = normalize_turkish_for_tts(text)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        async with self.lease_manager.lease(f"tts:{self.spec.name}", self.spec.vram_mb):
            import soundfile as sf  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]
            from qwen_tts import Qwen3TTSModel  # type: ignore[import-not-found]

            model = Qwen3TTSModel.from_pretrained(
                self.model_id,
                device_map="cuda",
                dtype=torch.bfloat16,
            )
            try:
                if ref_audio is not None:
                    prompt = model.create_voice_clone_prompt(
                        ref_audio=str(ref_audio),
                        x_vector_only_mode=True,
                    )
                    wavs, rate = model.generate_voice_clone(
                        text=normalized,
                        language="Auto",
                        voice_clone_prompt=prompt,
                        non_streaming_mode=True,
                    )
                else:
                    wavs, rate = model.generate_custom_voice(
                        text=normalized,
                        language="Turkish",
                    )
                sf.write(str(output_path), wavs[0], rate)
            finally:
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        return TTSResult(audio_path=output_path, model_name=self.spec.name, normalized_text=normalized)


class PiperCLIBackend:
    """Zero-VRAM CPU fallback using isolated piper1-gpl subprocess (GPL-3.0 boundary)."""

    def __init__(
        self,
        *,
        piper_exe: str = "piper",
        onnx_model_path: Path,
        registry: ModelRegistry,
        registry_key: str = "piper-tr-fahrettin",
    ) -> None:
        self.spec = registry.get(registry_key, require_commercial_safe=True)
        self.piper_exe = piper_exe
        self.onnx_model_path = onnx_model_path

    async def synthesize(self, text: str, output_path: Path, ref_audio: Path | None = None) -> TTSResult:
        del ref_audio
        normalized = normalize_turkish_for_tts(text)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        proc = await asyncio.create_subprocess_exec(
            self.piper_exe,
            "--model",
            str(self.onnx_model_path),
            "--output_file",
            str(output_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate(input=normalized.encode("utf-8"))
        if proc.returncode != 0:
            raise RuntimeError(f"Piper exited with {proc.returncode}: {stderr.decode('utf-8', errors='replace')}")
        return TTSResult(audio_path=output_path, model_name=self.spec.name, normalized_text=normalized)
