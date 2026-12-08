from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.core.security import require_user
from app.database.models import User
from app.database.session import get_db
from app.schemas.auth import (
    LoginRequest,
    RefreshRequest,
    SignupRequest,
    TokenResponse,
    UserRead,
)
from app.services import auth_service

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _token_response(user: User, tokens: auth_service.TokenPair) -> TokenResponse:
    return TokenResponse(
        access_token=tokens.access_token,
        refresh_token=tokens.refresh_token,
        expires_in=tokens.expires_in,
        refresh_expires_in=tokens.refresh_expires_in,
        user=UserRead.model_validate(user),
    )


@router.post(
    "/signup",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an account with any email and get tokens",
)
def signup(payload: SignupRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = auth_service.signup(
        db,
        email=payload.email,
        password=payload.password,
        full_name=payload.full_name,
    )
    return _token_response(user, auth_service.issue_tokens(user))


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Log in with email and password",
)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = auth_service.authenticate(
        db,
        email=payload.email,
        password=payload.password,
    )
    return _token_response(user, auth_service.issue_tokens(user))


@router.post(
    "/refresh",
    response_model=TokenResponse,
    summary="Exchange a refresh token for new tokens",
)
def refresh(payload: RefreshRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user, tokens = auth_service.refresh_tokens(db, payload.refresh_token)
    return _token_response(user, tokens)


@router.get(
    "/me",
    response_model=UserRead,
    summary="Get the signed-in user",
)
def me(user: User = Depends(require_user)) -> User:
    return user
