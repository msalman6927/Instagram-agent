"""User signup/login with bcrypt password hashing and JWT access/refresh tokens."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

import bcrypt
import jwt
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import User, utcnow

logger = logging.getLogger(__name__)

TokenType = Literal["access", "refresh"]

BCRYPT_ROUNDS = 12
BCRYPT_MAX_PASSWORD_BYTES = 72
MIN_SECRET_LENGTH = 32
PLACEHOLDER_SECRETS = {
    "changeme",
    "replace_with_a_long_random_secret",
    "your_jwt_secret_here",
}
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class AuthError(RuntimeError):
    http_status = 401
    public_message = "Authentication failed."

    def __init__(self, message: str | None = None) -> None:
        if message:
            self.public_message = message
        super().__init__(message or self.public_message)


class AuthConfigurationError(AuthError):
    http_status = 503
    public_message = "Authentication is not configured."


class AuthConflictError(AuthError):
    http_status = 409
    public_message = "An account with this email already exists."


class AuthForbiddenError(AuthError):
    http_status = 403
    public_message = "This action is not allowed."


class AuthValidationError(AuthError):
    http_status = 422
    public_message = "Invalid authentication request."


@dataclass(frozen=True)
class TokenPair:
    access_token: str
    refresh_token: str
    expires_in: int
    refresh_expires_in: int


def normalize_email(email: str) -> str:
    value = (email or "").strip().lower()
    if not value or len(value) > 320 or not EMAIL_PATTERN.fullmatch(value):
        raise AuthValidationError("A valid email address is required.")
    return value


def hash_password(password: str) -> str:
    encoded = password.encode("utf-8")
    if len(encoded) > BCRYPT_MAX_PASSWORD_BYTES:
        raise AuthValidationError("Password must be at most 72 bytes.")
    return bcrypt.hashpw(encoded, bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode(
        "utf-8"
    )


def verify_password(password: str, password_hash: str) -> bool:
    encoded = password.encode("utf-8")
    if len(encoded) > BCRYPT_MAX_PASSWORD_BYTES:
        return False
    try:
        return bcrypt.checkpw(encoded, password_hash.encode("utf-8"))
    except ValueError:
        return False


_DUMMY_HASH: str | None = None


def _dummy_password_check(password: str) -> None:
    """Spend bcrypt time for unknown emails so timing doesn't reveal accounts."""
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = bcrypt.hashpw(
            b"dummy-password", bcrypt.gensalt(rounds=BCRYPT_ROUNDS)
        ).decode("utf-8")
    verify_password(password[:BCRYPT_MAX_PASSWORD_BYTES], _DUMMY_HASH)


def _configured_secret() -> str | None:
    secret = (settings.jwt_secret_key or "").strip()
    if not secret or secret.lower() in PLACEHOLDER_SECRETS:
        return None
    if len(secret) < MIN_SECRET_LENGTH:
        return None
    return secret


def is_jwt_configured() -> bool:
    return _configured_secret() is not None


def _require_secret() -> str:
    secret = _configured_secret()
    if secret is None:
        raise AuthConfigurationError(
            "JWT_SECRET_KEY is not configured (minimum 32 characters)."
        )
    return secret


def create_token(
    user: User,
    token_type: TokenType,
    *,
    now: datetime | None = None,
) -> tuple[str, int]:
    secret = _require_secret()
    issued_at = now or datetime.now(timezone.utc)
    if token_type == "access":
        lifetime = timedelta(minutes=settings.jwt_access_token_expire_minutes)
    else:
        lifetime = timedelta(days=settings.jwt_refresh_token_expire_days)
    payload: dict[str, Any] = {
        "sub": str(user.id),
        "email": user.email,
        "type": token_type,
        "iat": int(issued_at.timestamp()),
        "exp": int((issued_at + lifetime).timestamp()),
        "jti": uuid4().hex,
    }
    token = jwt.encode(payload, secret, algorithm=settings.jwt_algorithm)
    return token, int(lifetime.total_seconds())


def issue_tokens(user: User) -> TokenPair:
    access_token, expires_in = create_token(user, "access")
    refresh_token, refresh_expires_in = create_token(user, "refresh")
    return TokenPair(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=expires_in,
        refresh_expires_in=refresh_expires_in,
    )


def decode_token(token: str, expected_type: TokenType) -> dict[str, Any]:
    secret = _require_secret()
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "sub", "type"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthError("Token has expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthError("Invalid token.") from exc
    if payload.get("type") != expected_type:
        raise AuthError("Invalid token type.")
    return payload


def _load_active_user(db: Session, payload: dict[str, Any]) -> User:
    try:
        user_id = UUID(str(payload["sub"]))
    except (KeyError, ValueError) as exc:
        raise AuthError("Invalid token.") from exc
    user = db.get(User, user_id)
    if user is None:
        raise AuthError("User no longer exists.")
    if not user.is_active:
        raise AuthForbiddenError("This account is disabled.")
    return user


def get_user_from_access_token(db: Session, token: str) -> User:
    return _load_active_user(db, decode_token(token, "access"))


def refresh_tokens(db: Session, refresh_token: str) -> tuple[User, TokenPair]:
    user = _load_active_user(db, decode_token(refresh_token, "refresh"))
    return user, issue_tokens(user)


def signup(
    db: Session,
    *,
    email: str,
    password: str,
    full_name: str | None = None,
) -> User:
    if not settings.auth_signup_enabled:
        raise AuthForbiddenError("Signup is disabled.")
    _require_secret()
    normalized = normalize_email(email)
    existing = db.scalar(select(User.id).where(User.email == normalized))
    if existing is not None:
        raise AuthConflictError()
    user = User(
        email=normalized,
        password_hash=hash_password(password),
        full_name=(full_name or "").strip() or None,
        is_active=True,
    )
    db.add(user)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise AuthConflictError() from exc
    db.refresh(user)
    logger.info("New user signed up: %s", user.id)
    return user


def authenticate(db: Session, *, email: str, password: str) -> User:
    _require_secret()
    try:
        normalized = normalize_email(email)
    except AuthValidationError:
        _dummy_password_check(password)
        raise AuthError("Invalid email or password.")
    user = db.scalar(select(User).where(User.email == normalized))
    if user is None:
        _dummy_password_check(password)
        raise AuthError("Invalid email or password.")
    if not verify_password(password, user.password_hash):
        raise AuthError("Invalid email or password.")
    if not user.is_active:
        raise AuthForbiddenError("This account is disabled.")
    user.last_login_at = utcnow()
    db.commit()
    db.refresh(user)
    return user
