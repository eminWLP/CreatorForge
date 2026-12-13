# CreatorForge Windows 11 Bootstrapper
# Installs FFmpeg, pulls recommended Apache-2.0 Ollama models, and runs `creatorforge doctor`.
Write-Host "=== CreatorForge Windows 11 Setup ===" -ForegroundColor Cyan

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "[1/3] Installing FFmpeg via winget..."
    winget install --id Gyan.FFmpeg -e --accept-package-agreements --accept-source-agreements
} else {
    Write-Host "[1/3] FFmpeg already installed."
}

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "[2/3] Pulling commercial-safe Ollama models (qwen3:8b, qwen3:4b, gemma3:4b)..."
    ollama pull qwen3:8b
    ollama pull qwen3:4b
    ollama pull gemma3:4b
} else {
    Write-Host "[2/3] Ollama not found. Install from https://ollama.com/download" -ForegroundColor Yellow
}

Write-Host "[3/3] Running CreatorForge doctor..."
& "$PSScriptRoot\..\.venv\Scripts\creatorforge.exe" doctor
