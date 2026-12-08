from __future__ import annotations

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy.orm import Session

from app.services.meta_auth import (
    MetaAuthError,
    MetaAuthService,
    MetaNoInstagramAccountError,
    MetaOAuthStateError,
    TokenCipher,
    create_oauth_state,
    verify_oauth_state,
)


def make_service(handler) -> MetaAuthService:
    key = Fernet.generate_key().decode()
    return MetaAuthService(
        app_id="app-id",
        app_secret="app-secret",
        redirect_uri="https://example.com/api/meta/callback",
        api_version="v26.0",
        graph_host="graph.facebook.com",
        state_ttl_seconds=600,
        scopes=["instagram_basic", "instagram_content_publish"],
        cipher=TokenCipher(key),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_oauth_state_round_trip_and_tamper_detection() -> None:
    state, expires_at = create_oauth_state("secret", 600)

    verify_oauth_state("secret", state, 600)
    assert expires_at.tzinfo is not None

    with pytest.raises(MetaOAuthStateError):
        verify_oauth_state("wrong-secret", state, 600)

    with pytest.raises(MetaOAuthStateError):
        verify_oauth_state("secret", f"{state}tampered", 600)


def test_build_connect_url_contains_required_parameters() -> None:
    service = make_service(lambda request: httpx.Response(500))

    url, expires_at = service.build_connect_url()

    assert url.startswith("https://www.facebook.com/v26.0/dialog/oauth?")
    assert "client_id=app-id" in url
    assert "redirect_uri=https%3A%2F%2Fexample.com%2Fapi%2Fmeta%2Fcallback" in url
    assert "state=" in url
    assert "scope=instagram_basic%2Cinstagram_content_publish" in url
    assert expires_at.tzinfo is not None


def test_connect_encrypts_token_and_creates_account(db_session: Session) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "graph.facebook.com"
        if request.url.path.endswith("/oauth/access_token"):
            return httpx.Response(
                200,
                json={"access_token": "user-token", "expires_in": 3600},
            )
        if request.url.path.endswith("/me/accounts"):
            assert request.url.params["access_token"] == "user-token"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "page-1",
                            "name": "Example Page",
                            "access_token": "page-token",
                            "instagram_business_account": {
                                "id": "17890000000000000",
                                "username": "example_account",
                            },
                        }
                    ]
                },
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    service = make_service(handler)

    account = service.connect(db_session, "oauth-code")

    assert account.ig_user_id == "17890000000000000"
    assert account.username == "example_account"
    assert account.access_token_encrypted != "page-token"
    assert service.get_access_token(account) == "page-token"
    assert account.scopes == ["instagram_basic", "instagram_content_publish"]


def test_connect_follows_account_pagination(db_session: Session) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/oauth/access_token"):
            return httpx.Response(200, json={"access_token": "user-token"})
        if request.url.path.endswith("/me/accounts"):
            if request.url.params.get("after") == "next-page":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "page-2",
                                "name": "Second Page",
                                "access_token": "page-token-2",
                                "instagram_business_account": {
                                    "id": "17890000000000001",
                                    "username": "second_account",
                                },
                            }
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": [],
                    "paging": {
                        "next": (
                            "https://graph.facebook.com/v26.0/me/accounts"
                            "?access_token=user-token&after=next-page"
                        )
                    },
                },
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    service = make_service(handler)

    account = service.connect(db_session, "oauth-code")

    assert account.ig_user_id == "17890000000000001"
    assert account.username == "second_account"


def test_connect_fails_when_no_instagram_account(db_session: Session) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/oauth/access_token"):
            return httpx.Response(200, json={"access_token": "user-token"})
        return httpx.Response(200, json={"data": []})

    service = make_service(handler)

    with pytest.raises(MetaNoInstagramAccountError):
        service.connect(db_session, "oauth-code")


def test_meta_error_response_raises_generic_error(db_session: Session) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={"error": {"message": "bad code", "code": 100}},
        )

    service = make_service(handler)

    with pytest.raises(MetaAuthError):
        service.connect(db_session, "bad-code")


def test_connect_exchanges_for_long_lived_token(db_session: Session) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/oauth/access_token"):
            params = request.url.params
            if params.get("grant_type") == "fb_exchange_token":
                calls.append("long_lived")
                assert params["fb_exchange_token"] == "short-token"
                assert params["client_secret"] == "app-secret"
                return httpx.Response(
                    200,
                    json={"access_token": "long-token", "expires_in": 5183944},
                )
            calls.append("code")
            assert params["code"] == "oauth-code"
            return httpx.Response(
                200,
                json={"access_token": "short-token", "expires_in": 3600},
            )
        if request.url.path.endswith("/me/accounts"):
            calls.append("accounts")
            assert request.url.params["access_token"] == "long-token"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "page-1",
                            "access_token": "never-expiring-page-token",
                            "instagram_business_account": {
                                "id": "17890000000000001",
                                "username": "example_account",
                            },
                        }
                    ]
                },
            )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    service = make_service(handler)

    account = service.connect(db_session, "oauth-code")

    assert calls == ["code", "long_lived", "accounts"]
    assert service.get_access_token(account) == "never-expiring-page-token"
    assert account.token_expires_at is None


def test_connect_fails_when_long_lived_exchange_fails(db_session: Session) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("grant_type") == "fb_exchange_token":
            return httpx.Response(
                400,
                json={"error": {"message": "Invalid token", "code": 190}},
            )
        return httpx.Response(200, json={"access_token": "short-token"})

    service = make_service(handler)

    with pytest.raises(MetaAuthError):
        service.connect(db_session, "oauth-code")
