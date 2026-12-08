from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import User
from app.database.session import get_db
from app.services import auth_service

_bearer_scheme = HTTPBearer(
    auto_error=False,
    description=(
        "Paste the access_token from POST /api/auth/login or /api/auth/signup "
        "(or the ADMIN_API_TOKEN for automation)."
    ),
)


@dataclass(frozen=True)
class Principal:
    """The authenticated caller: a signed-in user or the admin API token."""

    kind: Literal["user", "admin_token"]
    user_id: UUID | None = None
    email: str | None = None

    @property
    def actor(self) -> str:
        return self.email or "admin-token"


def _configured_admin_token() -> str | None:
    token = settings.admin_api_token
    if token is None:
        return None
    token = token.strip()
    if not token or token in {"replace_with_a_long_random_token", "changeme"}:
        return None
    return token


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> Principal:
    admin_token = _configured_admin_token()
    jwt_enabled = auth_service.is_jwt_configured()
    if admin_token is None and not jwt_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured.",
        )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized("Authentication required.")

    provided = credentials.credentials.strip()
    if admin_token is not None and hmac.compare_digest(provided, admin_token):
        return Principal(kind="admin_token")

    if not jwt_enabled:
        raise _unauthorized("Invalid token.")

    try:
        user = auth_service.get_user_from_access_token(db, provided)
    except auth_service.AuthForbiddenError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=exc.public_message,
        ) from exc
    except auth_service.AuthConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=exc.public_message,
        ) from exc
    except auth_service.AuthError as exc:
        raise _unauthorized(exc.public_message) from exc
    return Principal(kind="user", user_id=user.id, email=user.email)


def require_user(
    principal: Principal = Depends(require_auth),
    db: Session = Depends(get_db),
) -> User:
    """Require a signed-in user (JWT); the admin token has no user profile."""
    if principal.kind != "user" or principal.user_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This endpoint requires a user access token.",
        )
    user = db.get(User, principal.user_id)
    if user is None:
        raise _unauthorized("User no longer exists.")
    return user


# Backwards-compatible name used by existing routes and scripts.
require_admin_token = require_auth
