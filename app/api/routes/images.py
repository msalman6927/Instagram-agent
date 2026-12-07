from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import TemporaryImage
from app.database.session import get_db
from app.services.storage import hash_image_token

router = APIRouter(tags=["images"])

TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_-]{32,128}$")


@router.get(
    "/api/images/{token}",
    response_class=Response,
    summary="Serve a temporary generated image by token",
)
def get_temporary_image(
    token: str,
    db: Session = Depends(get_db),
) -> Response:
    if not TOKEN_PATTERN.fullmatch(token):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found.",
        )

    image = db.scalar(
        select(TemporaryImage).where(
            TemporaryImage.token_hash == hash_image_token(token),
            TemporaryImage.status == "active",
            TemporaryImage.image_data.is_not(None),
        )
    )
    if image is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Image not found.",
        )

    return Response(
        content=bytes(image.image_data),
        media_type=image.mime_type,
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
        },
    )
