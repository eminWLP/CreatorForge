"""FFmpeg 1080p NVENC video assembly (Ken Burns motion, audio ducking, ASS subtitles)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class SceneClip:
    """An image or video asset paired with a target duration."""

    asset_path: Path
    duration_sec: float


class FFmpegAssembler:
    """Builds and executes deterministic, shell-free FFmpeg pipelines."""

    def __init__(self, ffmpeg_exe: str = "ffmpeg", use_nvenc: bool = True) -> None:
        self.ffmpeg_exe = ffmpeg_exe
        self.use_nvenc = use_nvenc

    def build_ken_burns_cmd(
        self,
        *,
        image_path: Path,
        output_path: Path,
        duration_sec: float,
        aspect_ratio: str = "9:16",
        fps: int = 30,
    ) -> list[str]:
        """Build an FFmpeg command turning a still image into a smooth zoompan clip."""
        w, h = (1080, 1920) if aspect_ratio == "9:16" else (1920, 1080)
        frames = max(round(duration_sec * fps), 15)
        vf = (
            f"scale={w*2}:{h*2}:force_original_aspect_ratio=increase,"
            f"crop={w*2}:{h*2},"
            f"zoompan=z='min(zoom+0.0008,1.12)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={w}x{h}:fps={fps},"
            "format=yuv420p"
        )
        vcodec = "h264_nvenc" if self.use_nvenc else "libx264"
        return [
            self.ffmpeg_exe,
            "-y",
            "-loop",
            "1",
            "-i",
            str(image_path),
            "-vf",
            vf,
            "-t",
            f"{duration_sec:.2f}",
            "-c:v",
            vcodec,
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]

    def build_final_mix_cmd(
        self,
        *,
        concat_list_path: Path,
        voiceover_path: Path,
        output_path: Path,
        music_path: Path | None = None,
        subtitles_ass_path: Path | None = None,
    ) -> list[str]:
        """Build an FFmpeg command combining video clips, voiceover, music, and ASS subtitles."""
        cmd = [
            self.ffmpeg_exe,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-i",
            str(voiceover_path),
        ]
        if music_path is not None:
            cmd.extend(["-stream_loop", "-1", "-i", str(music_path)])

        filter_parts: list[str] = []
        video_map = "0:v"
        if subtitles_ass_path is not None:
            escaped_sub = subtitles_ass_path.as_posix().replace(":", r"\:")
            filter_parts.append(f"[0:v]ass='{escaped_sub}'[vout]")
            video_map = "[vout]"

        if music_path is not None:
            filter_parts.append("[2:a]volume=0.14[bg];[1:a][bg]amix=inputs=2:duration=first[aout]")
            audio_map = "[aout]"
        else:
            filter_parts.append("[1:a]loudnorm=I=-14:TP=-1.5:LRA=11[aout]")
            audio_map = "[aout]"

        vcodec = "h264_nvenc" if self.use_nvenc else "libx264"
        cmd.extend(["-filter_complex", ";".join(filter_parts)])
        cmd.extend(["-map", video_map, "-map", audio_map, "-c:v", vcodec, "-c:a", "aac", "-shortest", str(output_path)])
        return cmd

    def run(self, cmd: list[str]) -> None:
        """Execute an FFmpeg command safely without shell=True."""
        subprocess.run(cmd, check=True, capture_output=True, text=True)
