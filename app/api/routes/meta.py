from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import require_admin_token
from app.database.models import MetaAccount
from app.database.session import get_db
from app.schemas.meta import (
    MetaAccountRead,
    MetaCallbackResponse,
    MetaConnectUrlResponse,
)
from app.services.meta_auth import (
    MetaAuthError,
    MetaAuthService,
    MetaOAuthStateError,
    get_meta_auth_service,
)

router = APIRouter(prefix="/api/meta", tags=["meta"])


def _latest_account(db: Session) -> MetaAccount | None:
    return db.scalar(
        select(MetaAccount).order_by(MetaAccount.connected_at.desc()).limit(1)
    )


def _close_service(service: MetaAuthService) -> None:
    close = getattr(service, "close", None)
    if callable(close):
        close()


@router.get(
    "/connect-url",
    response_model=MetaConnectUrlResponse,
    dependencies=[Depends(require_admin_token)],
)
def get_connect_url(
    service: MetaAuthService = Depends(get_meta_auth_service),
) -> MetaConnectUrlResponse:
    try:
        url, expires_at = service.build_connect_url()
    finally:
        _close_service(service)
    return MetaConnectUrlResponse(
        authorization_url=url,
        state_expires_at=expires_at,
    )


@router.get(
    "/callback",
    response_model=MetaCallbackResponse,
    summary="Meta OAuth redirect callback",
)
def oauth_callback(
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
    db: Session = Depends(get_db),
    service: MetaAuthService = Depends(get_meta_auth_service),
) -> MetaCallbackResponse:
    try:
        if error:
            raise MetaAuthError(
                error_description or "Meta authorization was denied."
            )
        if not code:
            raise MetaOAuthStateError("Meta OAuth code is missing.")
        if not state:
            raise MetaOAuthStateError("Meta OAuth state is missing.")
        service.verify_state(state)
        account = service.connect(db, code)
        account_payload = MetaAccountRead.model_validate(account)
    finally:
        _close_service(service)
    return MetaCallbackResponse(
        connected=True,
        account=account_payload,
    )


@router.get(
    "/account",
    response_model=MetaAccountRead,
    dependencies=[Depends(require_admin_token)],
)
def get_account(db: Session = Depends(get_db)) -> MetaAccount:
    account = _latest_account(db)
    if account is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No Instagram account is connected.",
        )
    return account


@router.delete(
    "/account",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_admin_token)],
)
def disconnect_account(
    db: Session = Depends(get_db),
) -> Response:
    account = _latest_account(db)
    if account is not None:
        db.delete(account)
        db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
