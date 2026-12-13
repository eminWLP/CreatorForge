"""Opt-in live RTX 4060 8 GB smoke test (skipped in standard CI)."""

from __future__ import annotations

import shutil

import pytest

from creatorforge.gpu.lease_manager import get_gpu_telemetry


@pytest.mark.live
def test_live_rtx4060_environment_ready() -> None:
    gpu = get_gpu_telemetry()
    assert gpu.available is True
    assert gpu.total_mb >= 7500
    assert shutil.which("ffmpeg") is not None, "Install FFmpeg via winget install Gyan.FFmpeg"
