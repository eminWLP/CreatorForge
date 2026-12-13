"""Secure YouTube OAuth2 token storage via Windows Credential Manager (keyring)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import keyring


@dataclass(slots=True)
class YouTubeTokens:
    """OAuth2 tokens for YouTube Data & Analytics APIs."""

    access_token: str
    refresh_token: str
    client_id: str = ""
    client_secret: str = ""


class YouTubeCredentialStore:
    """Stores YouTube OAuth2 credentials in Windows Credential Manager, never in SQLite."""

    SERVICE_NAME = "creatorforge_youtube"

    def save(self, account: str, tokens: YouTubeTokens) -> None:
        """Persist OAuth2 tokens in the OS keyring."""
        keyring.set_password(self.SERVICE_NAME, account, json.dumps(asdict(tokens)))

    def load(self, account: str) -> YouTubeTokens | None:
        """Load OAuth2 tokens from the OS keyring."""
        raw = keyring.get_password(self.SERVICE_NAME, account)
        if not raw:
            return None
        data = json.loads(raw)
        return YouTubeTokens(**data)

    def delete(self, account: str) -> None:
        """Remove OAuth2 tokens from the OS keyring."""
        keyring.delete_password(self.SERVICE_NAME, account)
