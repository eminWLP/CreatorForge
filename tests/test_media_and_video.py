from pathlib import Path

import httpx

from creatorforge.config import ModelRegistry
from creatorforge.gpu.lease_manager import VRAMLeaseManager
from creatorforge.media.comfyui import ComfyUIClient
from creatorforge.media.openverse import OpenverseClient
from creatorforge.media.subtitles import SubtitleSegment, format_ass, format_srt
from creatorforge.media.video_assembler import FFmpegAssembler

REGISTRY_PATH = Path(__file__).resolve().parents[1] / "config" / "model_registry.yaml"


async def test_openverse_filters_non_commercial_and_builds_attribution() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["license_type"] == "commercial"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "1",
                        "title": "Nebula",
                        "url": "https://img.example/1.jpg",
                        "license": "by",
                        "license_version": "4.0",
                        "creator": "NASA",
                        "foreign_landing_url": "https://openverse.org/1",
                    },
                    {
                        "id": "2",
                        "title": "Blocked NC",
                        "url": "https://img.example/2.jpg",
                        "license": "by-nc",
                        "license_version": "4.0",
                        "creator": "Someone",
                    },
                ]
            },
        )

    client = OpenverseClient(transport=httpx.MockTransport(handler))
    assets = await client.search_images("nebula")
    assert len(assets) == 1
    assert assets[0].license == "BY"
    assert "NASA" in assets[0].attribution


async def test_comfyui_generates_image_and_frees_vram(tmp_path: Path) -> None:
    freed = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal freed
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "abc"})
        if request.url.path == "/history/abc":
            return httpx.Response(
                200,
                json={"abc": {"outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}},
            )
        if request.url.path == "/view":
            return httpx.Response(200, content=b"\x89PNG\r\n\x1a\n")
        if request.url.path == "/free":
            freed = True
            return httpx.Response(200, json={})
        return httpx.Response(404)

    registry = ModelRegistry.from_yaml(REGISTRY_PATH)
    client = ComfyUIClient(
        registry=registry,
        lease_manager=VRAMLeaseManager(7800),
        transport=httpx.MockTransport(handler),
    )
    out = await client.generate_image(prompt="space nebula", output_path=tmp_path / "scene.png")
    assert out.exists()
    assert freed is True


def test_subtitles_and_ffmpeg_commands(tmp_path: Path) -> None:
    segs = [SubtitleSegment(start=0.0, end=2.5, text="Merhaba dünya")]
    srt = format_srt(segs)
    ass = format_ass(segs, aspect_ratio="9:16")
    assert "00:00:00,000 --> 00:00:02,500" in srt
    assert "PlayResX: 1080" in ass

    assembler = FFmpegAssembler(use_nvenc=True)
    kb = assembler.build_ken_burns_cmd(
        image_path=tmp_path / "a.png",
        output_path=tmp_path / "a.mp4",
        duration_sec=4.0,
        aspect_ratio="9:16",
    )
    assert "h264_nvenc" in kb
    assert "zoompan=" in " ".join(kb)

    mix = assembler.build_final_mix_cmd(
        concat_list_path=tmp_path / "list.txt",
        voiceover_path=tmp_path / "voice.wav",
        output_path=tmp_path / "final.mp4",
        subtitles_ass_path=tmp_path / "sub.ass",
    )
    assert "h264_nvenc" in mix
    assert "loudnorm" in " ".join(mix)
