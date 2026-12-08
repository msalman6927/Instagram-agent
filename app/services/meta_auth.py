from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode

import httpx
from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import MetaAccount

logger = logging.getLogger(__name__)


class MetaError(RuntimeError):
    http_status = 502
    public_message = "Meta request failed."


class MetaConfigurationError(MetaError):
    http_status = 503
    public_message = "Meta integration is not configured."


class MetaOAuthStateError(MetaError):
    http_status = 400
    public_message = "Meta OAuth state is invalid or expired."


class MetaAuthError(MetaError):
    http_status = 502
    public_message = "Meta authorization failed."


class MetaNoInstagramAccountError(MetaError):
    http_status = 422
    public_message = "No Instagram business account was found for this login."


class TokenCipher:
    def __init__(self, key: str | None = None) -> None:
        raw_key = (settings.meta_token_encryption_key if key is None else key) or ""
        raw_key = raw_key.strip()
        if not raw_key:
            raise MetaConfigurationError(
                "META_TOKEN_ENCRYPTION_KEY is not configured."
            )
        try:
            self._fernet = Fernet(raw_key.encode("utf-8"))
        except (ValueError, TypeError) as exc:
            raise MetaConfigurationError(
                "META_TOKEN_ENCRYPTION_KEY is not a valid Fernet key."
            ) from exc

    def encrypt(self, value: str) -> str:
        return self._fernet.encrypt(value.encode("utf-8")).decode("utf-8")

    def decrypt(self, value: str) -> str:
        try:
            return self._fernet.decrypt(value.encode("utf-8")).decode("utf-8")
        except (InvalidToken, ValueError, TypeError) as exc:
            raise MetaConfigurationError(
                "Stored Meta access token could not be decrypted."
            ) from exc


def _b64url_encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64url_decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(f"{value}{padding}")


def create_oauth_state(secret: str, ttl_seconds: int) -> tuple[str, datetime]:
    issued_at = int(time.time())
    payload = json.dumps(
        {
            "iat": issued_at,
            "nonce": secrets.token_urlsafe(24),
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    encoded_payload = _b64url_encode(payload)
    signature = hmac.new(
        secret.encode("utf-8"),
        encoded_payload.encode("ascii"),
        hashlib.sha256,
    ).digest()
    state = f"{encoded_payload}.{_b64url_encode(signature)}"
    expires_at = datetime.fromtimestamp(
        issued_at + ttl_seconds, tz=timezone.utc
    )
    return state, expires_at


def verify_oauth_state(secret: str, state: str, ttl_seconds: int) -> None:
    try:
        encoded_payload, encoded_signature = state.split(".", 1)
        expected_signature = hmac.new(
            secret.encode("utf-8"),
            encoded_payload.encode("ascii"),
            hashlib.sha256,
        ).digest()
        provided_signature = _b64url_decode(encoded_signature)
        if not hmac.compare_digest(expected_signature, provided_signature):
            raise MetaOAuthStateError()
        payload = json.loads(_b64url_decode(encoded_payload).decode("utf-8"))
        issued_at = int(payload["iat"])
    except MetaOAuthStateError:
        raise
    except Exception as exc:
        raise MetaOAuthStateError() from exc

    now = int(time.time())
    if issued_at > now + 60 or now - issued_at > ttl_seconds:
        raise MetaOAuthStateError()


class MetaAuthService:
    def __init__(
        self,
        *,
        app_id: str | None = None,
        app_secret: str | None = None,
        redirect_uri: str | None = None,
        api_version: str | None = None,
        graph_host: str | None = None,
        state_ttl_seconds: int | None = None,
        scopes: list[str] | None = None,
        cipher: TokenCipher | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.app_id = (settings.meta_app_id if app_id is None else app_id) or ""
        self.app_secret = (
            settings.meta_app_secret if app_secret is None else app_secret
        ) or ""
        self.redirect_uri = (
            settings.meta_redirect_uri if redirect_uri is None else redirect_uri
        ) or ""
        self.api_version = (
            settings.meta_api_version if api_version is None else api_version
        )
        self.graph_host = (
            settings.meta_graph_host if graph_host is None else graph_host
        )
        self.state_ttl_seconds = (
            settings.meta_oauth_state_ttl_seconds
            if state_ttl_seconds is None
            else state_ttl_seconds
        )
        self.scopes = list(scopes or settings.meta_oauth_scopes_list)
        self._cipher = cipher
        self._client = client
        self._owns_client = client is None

    @property
    def cipher(self) -> TokenCipher:
        if self._cipher is None:
            self._cipher = TokenCipher()
        return self._cipher

    def _validate_config(self) -> None:
        missing = []
        if not self.app_id.strip():
            missing.append("META_APP_ID")
        if not self.app_secret.strip():
            missing.append("META_APP_SECRET")
        if not self.redirect_uri.strip():
            missing.append("META_REDIRECT_URI")
        if missing:
            raise MetaConfigurationError(
                f"Meta configuration is incomplete: {', '.join(missing)}."
            )
        if not self.redirect_uri.startswith("https://"):
            raise MetaConfigurationError(
                "META_REDIRECT_URI must use HTTPS."
            )

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=30.0)
        return self._client

    def _graph_url(self, path: str) -> str:
        return (
            f"https://{self.graph_host}/{self.api_version}/"
            f"{path.lstrip('/')}"
        )

    def build_connect_url(self) -> tuple[str, datetime]:
        self._validate_config()
        state, expires_at = create_oauth_state(
            self.app_secret,
            self.state_ttl_seconds,
        )
        query = urlencode(
            {
                "client_id": self.app_id,
                "redirect_uri": self.redirect_uri,
                "state": state,
                "scope": ",".join(self.scopes),
                "response_type": "code",
            }
        )
        return (
            f"https://www.facebook.com/{self.api_version}/dialog/oauth?{query}",
            expires_at,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        url: str | None = None,
    ) -> dict[str, Any]:
        client = self._get_client()
        try:
            response = client.request(
                method,
                url or self._graph_url(path),
                params=params,
            )
        except httpx.TimeoutException as exc:
            raise MetaAuthError("Meta request timed out.") from exc
        except httpx.HTTPError as exc:
            raise MetaAuthError("Could not reach Meta.") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise MetaAuthError("Meta returned a non-JSON response.") from exc

        if response.status_code >= 400 or (
            isinstance(payload, dict) and payload.get("error")
        ):
            error = payload.get("error") if isinstance(payload, dict) else None
            message = (
                error.get("message")
                if isinstance(error, dict)
                else "Meta API request failed."
            )
            logger.error(
                "Meta API request failed with status %s.",
                response.status_code,
            )
            raise MetaAuthError(str(message or "Meta API request failed."))
        if not isinstance(payload, dict):
            raise MetaAuthError("Meta returned an invalid response.")
        return payload

    def exchange_code(self, code: str) -> dict[str, Any]:
        self._validate_config()
        code = code.strip()
        if not code:
            raise MetaOAuthStateError("Meta OAuth code is missing.")
        return self._request(
            "GET",
            "oauth/access_token",
            params={
                "client_id": self.app_id,
                "client_secret": self.app_secret,
                "redirect_uri": self.redirect_uri,
                "code": code,
            },
        )

    def exchange_long_lived_token(self, short_lived_token: str) -> dict[str, Any]:
        """Exchange a short-lived user token (~1h) for a long-lived one (~60d).

        Page access tokens derived from a long-lived user token do not expire,
        which scheduled publishing depends on.
        """
        self._validate_config()
        return self._request(
            "GET",
            "oauth/access_token",
            params={
                "grant_type": "fb_exchange_token",
                "client_id": self.app_id,
                "client_secret": self.app_secret,
                "fb_exchange_token": short_lived_token,
            },
        )

    def fetch_instagram_account(self, user_token: str) -> dict[str, Any]:
        next_url: str | None = None
        seen_urls: set[str] = set()
        while True:
            if next_url is None:
                payload = self._request(
                    "GET",
                    "me/accounts",
                    params={
                        "fields": (
                            "id,name,access_token,"
                            "instagram_business_account{id,username}"
                        ),
                        "access_token": user_token,
                    },
                )
            else:
                payload = self._request("GET", "", url=next_url)

            pages = payload.get("data")
            if not isinstance(pages, list):
                raise MetaAuthError("Meta returned an invalid page list.")

            for page in pages:
                if not isinstance(page, dict):
                    continue
                instagram = page.get("instagram_business_account")
                page_token = page.get("access_token")
                if (
                    isinstance(instagram, dict)
                    and instagram.get("id")
                    and page_token
                ):
                    return {
                        "ig_user_id": str(instagram["id"]),
                        "username": instagram.get("username"),
                        "account_type": "instagram_business",
                        "access_token": str(page_token),
                        "page_id": str(page.get("id") or ""),
                        "page_name": page.get("name"),
                    }

            paging = payload.get("paging")
            next_url = (
                paging.get("next")
                if isinstance(paging, dict)
                else None
            )
            if not isinstance(next_url, str) or not next_url:
                break
            if next_url in seen_urls:
                raise MetaAuthError("Meta returned a pagination loop.")
            seen_urls.add(next_url)

        raise MetaNoInstagramAccountError()

    def connect(
        self,
        db: Session,
        code: str,
    ) -> MetaAccount:
        token_payload = self.exchange_code(code)
        short_lived_token = token_payload.get("access_token")
        if not short_lived_token:
            raise MetaAuthError("Meta did not return an access token.")

        long_lived_payload = self.exchange_long_lived_token(str(short_lived_token))
        user_token = long_lived_payload.get("access_token")
        if not user_token:
            raise MetaAuthError("Meta did not return a long-lived access token.")

        # Page tokens fetched with a long-lived user token never expire, so the
        # stored page token has no expiry. token_expires_at tracks only a known
        # page-token expiry, which Meta does not report here.
        account_data = self.fetch_instagram_account(str(user_token))
        expires_at = None

        encrypted_token = self.cipher.encrypt(str(account_data["access_token"]))
        account = db.scalar(
            select(MetaAccount).where(
                MetaAccount.ig_user_id == account_data["ig_user_id"]
            )
        )
        if account is None:
            account = MetaAccount(
                ig_user_id=account_data["ig_user_id"],
                username=account_data.get("username"),
                account_type=account_data.get("account_type"),
                access_token_encrypted=encrypted_token,
                token_expires_at=expires_at,
                scopes=self.scopes,
            )
            db.add(account)
        else:
            account.username = account_data.get("username")
            account.account_type = account_data.get("account_type")
            account.access_token_encrypted = encrypted_token
            account.token_expires_at = expires_at
            account.scopes = self.scopes

        db.commit()
        db.refresh(account)
        return account

    def get_access_token(self, account: MetaAccount) -> str:
        return self.cipher.decrypt(account.access_token_encrypted)

    def verify_state(self, state: str) -> None:
        if not self.app_secret:
            raise MetaConfigurationError("META_APP_SECRET is not configured.")
        verify_oauth_state(self.app_secret, state, self.state_ttl_seconds)

    def close(self) -> None:
        if self._client is None or not self._owns_client:
            return
        try:
            self._client.close()
        except Exception:
            logger.debug("Failed to close Meta HTTP client.")
        self._client = None


def get_meta_auth_service() -> MetaAuthService:
    return MetaAuthService()
