"""FFprobe post-render video & audio integrity verification."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class IntegrityReport:
    """Result of ffprobe verification on final rendered MP4."""

    passed: bool
    width: int = 0
    height: int = 0
    video_duration: float = 0.0
    audio_duration: float = 0.0
    errors: list[str] = field(default_factory=list)


class VideoIntegrityChecker:
    """Validates resolution, audio stream presence, and A/V sync via ffprobe."""

    def __init__(self, ffprobe_exe: str = "ffprobe") -> None:
        self.ffprobe_exe = ffprobe_exe

    def inspect_file(self, video_path: Path) -> dict[str, Any]:
        out = subprocess.check_output(
            [
                self.ffprobe_exe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                str(video_path),
            ],
            text=True,
            timeout=15,
        )
        return dict(json.loads(out))

    def verify_probe_payload(self, payload: dict[str, Any], expected_aspect: str = "9:16") -> IntegrityReport:
        streams = payload.get("streams", [])
        v_streams = [s for s in streams if s.get("codec_type") == "video"]
        a_streams = [s for s in streams if s.get("codec_type") == "audio"]
        errors: list[str] = []

        if not v_streams:
            errors.append("Missing video stream.")
        if not a_streams:
            errors.append("Missing audio stream.")

        w = int(v_streams[0].get("width", 0)) if v_streams else 0
        h = int(v_streams[0].get("height", 0)) if v_streams else 0
        exp_w, exp_h = (1080, 1920) if expected_aspect == "9:16" else (1920, 1080)
        if v_streams and (w, h) != (exp_w, exp_h):
            errors.append(f"Resolution mismatch: got {w}x{h}, expected {exp_w}x{exp_h}.")

        v_dur = float(v_streams[0].get("duration", 0.0)) if v_streams else 0.0
        a_dur = float(a_streams[0].get("duration", 0.0)) if a_streams else 0.0
        if v_streams and a_streams and abs(v_dur - a_dur) > 0.75:
            errors.append(f"Audio/video duration drift too large: |{v_dur:.2f} - {a_dur:.2f}| > 0.75s.")

        return IntegrityReport(
            passed=len(errors) == 0,
            width=w,
            height=h,
            video_duration=v_dur,
            audio_duration=a_dur,
            errors=errors,
        )

    def verify(self, video_path: Path, expected_aspect: str = "9:16") -> IntegrityReport:
        if not video_path.exists():
            return IntegrityReport(passed=False, errors=[f"File not found: {video_path}"])
        payload = self.inspect_file(video_path)
        return self.verify_probe_payload(payload, expected_aspect=expected_aspect)
