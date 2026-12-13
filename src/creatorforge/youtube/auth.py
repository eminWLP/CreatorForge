"""Secure YouTube OAuth2 token storage via Windows Credential Manager (keyring)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import httpx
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
    TOKEN_URL = "https://oauth2.googleapis.com/token"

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

    async def refresh_access_token(
        self,
        account: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> YouTubeTokens:
        """Exchange stored refresh_token for a fresh access_token and update keyring."""
        tokens = self.load(account)
        if tokens is None or not tokens.refresh_token:
            raise PermissionError(f"No stored YouTube refresh_token for account '{account}'.")

        async with httpx.AsyncClient(timeout=20.0, transport=transport) as client:
            resp = await client.post(
                self.TOKEN_URL,
                data={
                    "client_id": tokens.client_id,
                    "client_secret": tokens.client_secret,
                    "refresh_token": tokens.refresh_token,
                    "grant_type": "refresh_token",
                },
            )
            resp.raise_for_status()
            payload = resp.json()

        updated = YouTubeTokens(
            access_token=str(payload["access_token"]),
            refresh_token=tokens.refresh_token,
            client_id=tokens.client_id,
            client_secret=tokens.client_secret,
        )
        self.save(account, updated)
        return updated
