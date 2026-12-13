"""Word-level Turkish subtitle generation (.srt and .ass) via faster-whisper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from creatorforge.config import ModelRegistry
from creatorforge.gpu.lease_manager import VRAMLeaseManager


@dataclass(slots=True)
class SubtitleSegment:
    """Timed subtitle chunk."""

    start: float
    end: float
    text: str


@dataclass(slots=True)
class WordTiming:
    """Word-level timestamp for karaoke ASS highlighting."""

    word: str
    start: float
    end: float


def _fmt_srt_time(seconds: float) -> str:
    ms = round(seconds * 1000)
    hrs, ms = divmod(ms, 3_600_000)
    mins, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _fmt_ass_time(seconds: float) -> str:
    cs = round(seconds * 100)
    hrs, cs = divmod(cs, 360_000)
    mins, cs = divmod(cs, 6_000)
    secs, cs = divmod(cs, 100)
    return f"{hrs:d}:{mins:02d}:{secs:02d}.{cs:02d}"


def format_srt(segments: list[SubtitleSegment]) -> str:
    """Render subtitle segments into standard SRT format."""
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        blocks.append(
            f"{idx}\n{_fmt_srt_time(seg.start)} --> {_fmt_srt_time(seg.end)}\n{seg.text.strip()}\n"
        )
    return "\n".join(blocks)


def format_ass(segments: list[SubtitleSegment], aspect_ratio: str = "9:16") -> str:
    """Render styled ASS subtitles (centered bold for 9:16 Shorts, bottom for 16:9)."""
    res_x, res_y = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)
    font_size = 76 if aspect_ratio == "9:16" else 54
    margin_v = 420 if aspect_ratio == "9:16" else 70

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {res_x}\n"
        f"PlayResY: {res_y}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, "
        "Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Segoe UI,{font_size},&H00FFFFFF,&H00000000,&H80000000,-1,0,1,4,1,2,40,40,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    events = [
        f"Dialogue: 0,{_fmt_ass_time(s.start)},{_fmt_ass_time(s.end)},Default,,0,0,0,,{s.text.strip()}"
        for s in segments
    ]
    return header + "\n".join(events) + "\n"


def format_karaoke_ass(
    words: list[WordTiming],
    aspect_ratio: str = "9:16",
    words_per_line: int = 4,
) -> str:
    """Render word-by-word highlighted ASS karaoke subtitles using {\\k<cs>} tags."""
    res_x, res_y = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)
    font_size = 82 if aspect_ratio == "9:16" else 56
    margin_v = 440 if aspect_ratio == "9:16" else 75

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {res_x}\n"
        f"PlayResY: {res_y}\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Karaoke,Segoe UI,{font_size},&H0000D7FF,&H00FFFFFF,&H00000000,&H80000000,-1,0,1,4,1,2,40,40,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines: list[str] = []
    for i in range(0, len(words), words_per_line):
        chunk = words[i : i + words_per_line]
        start_t = _fmt_ass_time(chunk[0].start)
        end_t = _fmt_ass_time(chunk[-1].end)
        k_parts = [
            f"{{\\k{max(1, round((w.end - w.start) * 100))}}}{w.word.strip()}"
            for w in chunk
            if w.word.strip()
        ]
        lines.append(f"Dialogue: 0,{start_t},{end_t},Karaoke,,0,0,0,,{' '.join(k_parts)}")
    return header + "\n".join(lines) + "\n"


class WhisperSubtitleEngine:
    """Transcribes generated Turkish audio into timed segments using faster-whisper."""

    def __init__(
        self,
        *,
        model_size: str = "large-v3-turbo",
        registry: ModelRegistry,
        lease_manager: VRAMLeaseManager,
    ) -> None:
        self.spec = registry.get("faster-whisper-large-v3-turbo", require_commercial_safe=True)
        self.model_size = model_size
        self.lease_manager = lease_manager

    async def transcribe(self, audio_path: Path, language: str = "tr") -> list[SubtitleSegment]:
        async with self.lease_manager.lease(f"asr:{self.spec.name}", self.spec.vram_mb):
            from faster_whisper import WhisperModel

            model = WhisperModel(self.model_size, device="cuda", compute_type="int8")
            raw_segments, _ = model.transcribe(str(audio_path), language=language, word_timestamps=True)
            segments = [
                SubtitleSegment(start=float(s.start), end=float(s.end), text=s.text.strip())
                for s in raw_segments
                if s.text.strip()
            ]
            del model
            return segments

    async def transcribe_words(self, audio_path: Path, language: str = "tr") -> list[WordTiming]:
        """Return word-level timestamps for karaoke ASS subtitles."""
        async with self.lease_manager.lease(f"asr:{self.spec.name}", self.spec.vram_mb):
            from faster_whisper import WhisperModel

            model = WhisperModel(self.model_size, device="cuda", compute_type="int8")
            raw_segments, _ = model.transcribe(str(audio_path), language=language, word_timestamps=True)
            words: list[WordTiming] = []
            for seg in raw_segments:
                for w in getattr(seg, "words", None) or []:
                    token = str(w.word).strip()
                    if token:
                        words.append(WordTiming(word=token, start=float(w.start), end=float(w.end)))
            del model
            return words
