"""Secret-redacted rotating JSON logger compatible with LocalAgentBridge lab_analyze_logs."""

from __future__ import annotations

import json
import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

_SECRET_PATTERN = re.compile(r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*|ya29\.[A-Za-z0-9\-_]+|AIza[0-9A-Za-z\-_]+)")


def redact_secrets(text: str) -> str:
    """Mask OAuth2 bearer tokens and Google API keys before writing logs."""
    return _SECRET_PATTERN.sub("[REDACTED]", text)


class _JsonRedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(log_path: Path = Path("data/logs/creatorforge.log")) -> logging.Logger:
    """Configure a rotating JSON file logger for CreatorForge."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("creatorforge")
    logger.setLevel(logging.INFO)
    if not any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        handler = RotatingFileHandler(log_path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8")
        handler.setFormatter(_JsonRedactingFormatter())
        logger.addHandler(handler)
    return logger
