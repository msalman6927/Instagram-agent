from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import User
from app.services import auth_service

SECRET = "test-jwt-secret-key-that-is-long-enough-123456"
PASSWORD = "Str0ngPassw0rd"


@pytest.fixture(autouse=True)
def jwt_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "jwt_secret_key", SECRET)
    monkeypatch.setattr(settings, "admin_api_token", None)
    monkeypatch.setattr(settings, "auth_signup_enabled", True)
    # Fast hashing for tests; production uses 12 rounds.
    monkeypatch.setattr(auth_service, "BCRYPT_ROUNDS", 4)


def signup(client: TestClient, email: str = "Owner@Example.com", **extra):
    payload = {"email": email, "password": PASSWORD, **extra}
    return client.post("/api/auth/signup", json=payload)


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


# ---------------------------------------------------------------- signup
def test_signup_creates_user_and_returns_tokens(
    client: TestClient, db_session: Session
) -> None:
    response = signup(client, full_name="Shop Owner")

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"] and body["refresh_token"]
    assert body["expires_in"] == settings.jwt_access_token_expire_minutes * 60
    assert body["user"]["email"] == "owner@example.com"  # normalized
    assert body["user"]["full_name"] == "Shop Owner"
    assert "password" not in str(body).lower().replace("password_hash", "")

    user = db_session.scalar(select(User))
    assert user.password_hash != PASSWORD
    assert user.password_hash.startswith("$2")
    assert auth_service.verify_password(PASSWORD, user.password_hash)


def test_any_email_can_sign_up(client: TestClient) -> None:
    emails = ["a@gmail.com", "b@outlook.com", "c.d+ig@company.co.uk"]

    statuses = [signup(client, email).status_code for email in emails]

    assert statuses == [201, 201, 201]


def test_signup_rejects_duplicate_email_case_insensitive(client: TestClient) -> None:
    assert signup(client, "owner@example.com").status_code == 201

    duplicate = signup(client, "OWNER@example.com")

    assert duplicate.status_code == 409
    assert duplicate.json()["detail"] == "An account with this email already exists."


@pytest.mark.parametrize(
    "payload",
    [
        {"email": "not-an-email", "password": PASSWORD},
        {"email": "owner@example.com", "password": "short1"},
        {"email": "owner@example.com", "password": "onlyletters"},
        {"email": "owner@example.com", "password": "12345678"},
        {"email": "owner@example.com", "password": "a1" * 40},
    ],
)
def test_signup_validates_email_and_password(client: TestClient, payload) -> None:
    response = client.post("/api/auth/signup", json=payload)

    assert response.status_code == 422


def test_signup_can_be_disabled(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(settings, "auth_signup_enabled", False)

    response = signup(client)

    assert response.status_code == 403
    assert response.json()["detail"] == "Signup is disabled."


def test_signup_requires_jwt_secret(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(settings, "jwt_secret_key", "too-short")

    response = signup(client)

    assert response.status_code == 503


# ----------------------------------------------------------------- login
def test_login_returns_tokens_and_records_last_login(
    client: TestClient, db_session: Session
) -> None:
    signup(client)

    response = client.post(
        "/api/auth/login",
        json={"email": " OWNER@example.com ", "password": PASSWORD},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["user"]["last_login_at"] is not None
    me = client.get("/api/auth/me", headers=bearer(body["access_token"]))
    assert me.status_code == 200
    assert me.json()["email"] == "owner@example.com"


def test_login_with_wrong_password_or_unknown_email_is_401(client: TestClient) -> None:
    signup(client)

    wrong_password = client.post(
        "/api/auth/login",
        json={"email": "owner@example.com", "password": "Wr0ngPassword"},
    )
    unknown_email = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": PASSWORD},
    )

    assert wrong_password.status_code == 401
    assert unknown_email.status_code == 401
    # Same message, so attackers cannot discover which emails exist.
    assert wrong_password.json() == unknown_email.json()
    assert wrong_password.json()["detail"] == "Invalid email or password."


def test_disabled_user_cannot_login_or_use_token(
    client: TestClient, db_session: Session
) -> None:
    token = signup(client).json()["access_token"]
    user = db_session.scalar(select(User))
    user.is_active = False
    db_session.commit()

    login = client.post(
        "/api/auth/login",
        json={"email": "owner@example.com", "password": PASSWORD},
    )
    me = client.get("/api/auth/me", headers=bearer(token))

    assert login.status_code == 403
    assert me.status_code == 403


# ---------------------------------------------------------------- tokens
def test_refresh_returns_new_tokens(client: TestClient) -> None:
    refresh_token = signup(client).json()["refresh_token"]

    response = client.post("/api/auth/refresh", json={"refresh_token": refresh_token})

    assert response.status_code == 200
    new_access = response.json()["access_token"]
    assert client.get("/api/auth/me", headers=bearer(new_access)).status_code == 200


def test_token_types_cannot_be_swapped(client: TestClient) -> None:
    tokens = signup(client).json()

    access_as_refresh = client.post(
        "/api/auth/refresh", json={"refresh_token": tokens["access_token"]}
    )
    refresh_as_access = client.get(
        "/api/auth/me", headers=bearer(tokens["refresh_token"])
    )

    assert access_as_refresh.status_code == 401
    assert refresh_as_access.status_code == 401
    assert refresh_as_access.json()["detail"] == "Invalid token type."


def test_expired_token_is_rejected(client: TestClient, db_session: Session) -> None:
    signup(client)
    user = db_session.scalar(select(User))
    past = datetime.now(timezone.utc) - timedelta(days=1)
    expired, _ = auth_service.create_token(user, "access", now=past)

    response = client.get("/api/auth/me", headers=bearer(expired))

    assert response.status_code == 401
    assert response.json()["detail"] == "Token has expired."


def test_forged_or_tampered_token_is_rejected(
    client: TestClient, db_session: Session
) -> None:
    token = signup(client).json()["access_token"]
    user = db_session.scalar(select(User))
    forged = jwt.encode(
        {
            "sub": str(user.id),
            "type": "access",
            "iat": int(datetime.now(timezone.utc).timestamp()),
            "exp": int((datetime.now(timezone.utc) + timedelta(hours=1)).timestamp()),
        },
        "attacker-secret-attacker-secret-attacker-secret",
        algorithm="HS256",
    )
    tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
    unsigned = jwt.encode(
        {"sub": str(user.id), "type": "access"}, key=None, algorithm="none"
    )

    for bad in (forged, tampered, unsigned, "garbage"):
        response = client.get("/api/auth/me", headers=bearer(bad))
        assert response.status_code == 401, bad


def test_token_of_deleted_user_is_rejected(
    client: TestClient, db_session: Session
) -> None:
    token = signup(client).json()["access_token"]
    db_session.delete(db_session.scalar(select(User)))
    db_session.commit()

    response = client.get("/api/auth/me", headers=bearer(token))

    assert response.status_code == 401


# ------------------------------------------------- protecting the API
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/drafts"),
        ("post", "/api/drafts"),
        ("post", "/api/workflows/content"),
        ("post", "/api/workflows/auto-post"),
        ("post", "/api/ai/content-plan"),
        ("post", "/api/research/search"),
        ("get", "/api/scheduled-posts"),
        ("post", "/api/publish"),
        ("get", "/api/meta/account"),
        ("get", "/api/scheduler/status"),
    ],
)
def test_api_requires_login(client: TestClient, method: str, path: str) -> None:
    response = getattr(client, method)(path, json={}) if method == "post" else client.get(path)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_logged_in_user_can_use_protected_endpoints(client: TestClient) -> None:
    token = signup(client).json()["access_token"]

    drafts = client.get("/api/drafts", headers=bearer(token))
    created = client.post(
        "/api/drafts",
        json={"prompt": "Post about AI study tools."},
        headers=bearer(token),
    )
    scheduled = client.get("/api/scheduled-posts", headers=bearer(token))

    assert drafts.status_code == 200
    assert created.status_code == 201
    assert scheduled.status_code == 200


def test_public_endpoints_stay_open(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    # Meta must fetch images and call the OAuth callback without a login.
    assert client.get("/api/images/" + "x" * 43).status_code == 404
    assert client.get("/api/meta/callback").status_code != 401


def test_admin_token_still_works_alongside_jwt(
    client: TestClient, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "admin_api_token", "automation-admin-token")

    response = client.get("/api/drafts", headers=bearer("automation-admin-token"))
    me = client.get("/api/auth/me", headers=bearer("automation-admin-token"))

    assert response.status_code == 200
    assert me.status_code == 403  # admin token has no user profile


def test_auth_not_configured_returns_503(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(settings, "jwt_secret_key", None)
    monkeypatch.setattr(settings, "admin_api_token", None)

    response = client.get("/api/drafts", headers=bearer("anything"))

    assert response.status_code == 503
    assert response.json()["detail"] == "Authentication is not configured."
