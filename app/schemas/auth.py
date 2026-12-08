from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.services.auth_service import (
    BCRYPT_MAX_PASSWORD_BYTES,
    AuthValidationError,
    normalize_email,
)


def _validate_email(value: str) -> str:
    try:
        return normalize_email(value)
    except AuthValidationError as exc:
        raise ValueError(exc.public_message) from exc


class SignupRequest(BaseModel):
    email: str = Field(max_length=320, examples=["owner@example.com"])
    password: str = Field(
        min_length=8,
        max_length=72,
        description="8-72 characters, with at least one letter and one number.",
    )
    full_name: str | None = Field(default=None, max_length=255)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        return _validate_email(value)

    @field_validator("password")
    @classmethod
    def validate_password(cls, value: str) -> str:
        if len(value.encode("utf-8")) > BCRYPT_MAX_PASSWORD_BYTES:
            raise ValueError("password must be at most 72 bytes")
        if not any(ch.isalpha() for ch in value) or not any(
            ch.isdigit() for ch in value
        ):
            raise ValueError("password must contain at least one letter and one number")
        return value


class LoginRequest(BaseModel):
    email: str = Field(max_length=320, examples=["owner@example.com"])
    password: str = Field(min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1)


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    email: str
    full_name: str | None
    is_active: bool
    created_at: datetime
    last_login_at: datetime | None


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int = Field(description="Access token lifetime in seconds.")
    refresh_expires_in: int = Field(description="Refresh token lifetime in seconds.")
    user: UserRead
