from __future__ import annotations

import hashlib
import logging
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol
from urllib.parse import urljoin, urlparse
from uuid import uuid4

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import TemporaryImage, utcnow

logger = logging.getLogger(__name__)

MIME_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}

TOKEN_BYTES = 32


class StorageError(RuntimeError):
    http_status = 500
    public_message = "Generated image could not be stored."


class StorageConfigurationError(StorageError):
    http_status = 503
    public_message = "Image storage is not configured."


@dataclass(frozen=True)
class StoredImage:
    path: str
    public_url: str | None
    mime_type: str
    size_bytes: int
    image_id: str | None = None
    storage_backend: str | None = None


class StorageBackend(Protocol):
    def save_image(
        self,
        draft_id: str,
        image_bytes: bytes,
        mime_type: str,
    ) -> StoredImage: ...


def generate_image_token() -> str:
    return secrets.token_urlsafe(TOKEN_BYTES)


def hash_image_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def build_public_image_url(base_url: str | None, token: str) -> str:
    parsed = urlparse(base_url or "")
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise StorageConfigurationError(
            "PUBLIC_BASE_URL must be a public http(s) URL."
        )
    base = (base_url or "").rstrip("/")
    return urljoin(f"{base}/", f"api/images/{token}")


def is_public_https_url(value: str | None) -> bool:
    if not value:
        return False
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def _build_relative_path(draft_id: str, extension: str) -> str:
    safe_draft_id = str(draft_id).replace("/", "").replace("\\", "")
    return f"{safe_draft_id}/{uuid4().hex}{extension}"


class LocalStorageBackend:
    def __init__(self, base_dir: str, public_base_url: str | None = None) -> None:
        self.base_dir = Path(base_dir)
        self.public_base_url = (public_base_url or "").rstrip("/") or None

    def save_image(
        self,
        draft_id: str,
        image_bytes: bytes,
        mime_type: str,
    ) -> StoredImage:
        extension = MIME_EXTENSIONS.get(mime_type)
        if extension is None:
            raise StorageError(f"Unsupported image type: {mime_type}.")

        relative_path = _build_relative_path(draft_id, extension)
        destination = self.base_dir / relative_path
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(image_bytes)
        except OSError as exc:
            logger.error("Local image write failed: %s", type(exc).__name__)
            raise StorageError("Generated image could not be stored.") from exc

        public_url = (
            urljoin(f"{self.public_base_url}/", relative_path)
            if self.public_base_url
            else None
        )
        return StoredImage(
            path=str(destination),
            public_url=public_url,
            mime_type=mime_type,
            size_bytes=len(image_bytes),
        )


class S3StorageBackend:
    def __init__(
        self,
        bucket: str,
        prefix: str = "instagram",
        region: str | None = None,
        endpoint_url: str | None = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
        public_base_url: str | None = None,
    ) -> None:
        if not bucket:
            raise StorageConfigurationError("STORAGE_S3_BUCKET is not configured.")
        self.bucket = bucket
        self.prefix = prefix.strip("/") or "instagram"
        self.region = region
        self.endpoint_url = endpoint_url
        self.access_key_id = access_key_id
        self.secret_access_key = secret_access_key
        self.public_base_url = (public_base_url or "").rstrip("/") or None
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3
        except ImportError as exc:
            raise StorageConfigurationError(
                "boto3 is required for S3 storage."
            ) from exc

        client_kwargs: dict[str, Any] = {}
        if self.region:
            client_kwargs["region_name"] = self.region
        if self.endpoint_url:
            client_kwargs["endpoint_url"] = self.endpoint_url
        if self.access_key_id and self.secret_access_key:
            client_kwargs["aws_access_key_id"] = self.access_key_id
            client_kwargs["aws_secret_access_key"] = self.secret_access_key

        self._client = boto3.client("s3", **client_kwargs)
        return self._client

    def save_image(
        self,
        draft_id: str,
        image_bytes: bytes,
        mime_type: str,
    ) -> StoredImage:
        extension = MIME_EXTENSIONS.get(mime_type)
        if extension is None:
            raise StorageError(f"Unsupported image type: {mime_type}.")

        relative_path = _build_relative_path(draft_id, extension)
        key = f"{self.prefix}/{relative_path}"
        try:
            self._get_client().put_object(
                Bucket=self.bucket,
                Key=key,
                Body=image_bytes,
                ContentType=mime_type,
                CacheControl="public, max-age=31536000, immutable",
            )
        except StorageError:
            raise
        except Exception as exc:
            logger.error("S3 image upload failed: %s", type(exc).__name__)
            raise StorageError("Generated image could not be stored.") from exc

        public_url = (
            urljoin(f"{self.public_base_url}/", key)
            if self.public_base_url
            else None
        )
        return StoredImage(
            path=key,
            public_url=public_url,
            mime_type=mime_type,
            size_bytes=len(image_bytes),
        )


class PostgresStorageBackend:
    def __init__(
        self,
        session_factory: Callable[[], Session],
        public_base_url: str | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.public_base_url = (public_base_url or "").rstrip("/") or None

    def save_image(
        self,
        draft_id: str,
        image_bytes: bytes,
        mime_type: str,
    ) -> StoredImage:
        if mime_type not in MIME_EXTENSIONS:
            raise StorageError(f"Unsupported image type: {mime_type}.")

        token = generate_image_token()
        public_url = build_public_image_url(self.public_base_url, token)
        image_id = uuid4()
        path = f"postgres/{image_id}"
        image = TemporaryImage(
            id=image_id,
            reference_id=str(draft_id)[:128] or None,
            path=path,
            token_hash=hash_image_token(token),
            image_data=image_bytes,
            mime_type=mime_type,
            size_bytes=len(image_bytes),
            status="active",
            created_at=utcnow(),
            updated_at=utcnow(),
        )

        try:
            with self.session_factory() as db:
                db.add(image)
                db.commit()
        except SQLAlchemyError as exc:
            logger.error(
                "PostgreSQL image storage failed: %s",
                type(exc).__name__,
            )
            raise StorageError("Generated image could not be stored.") from exc

        return StoredImage(
            path=path,
            public_url=public_url,
            mime_type=mime_type,
            size_bytes=len(image_bytes),
            image_id=str(image_id),
            storage_backend="postgres",
        )


def get_storage_service() -> StorageBackend:
    public_base_url = settings.effective_public_base_url
    if settings.storage_backend == "postgres":
        from app.database.session import get_session_factory

        return PostgresStorageBackend(
            session_factory=get_session_factory(),
            public_base_url=public_base_url,
        )
    if settings.storage_backend == "s3":
        if not settings.storage_s3_bucket:
            raise StorageConfigurationError(
                "STORAGE_S3_BUCKET is not configured."
            )
        return S3StorageBackend(
            bucket=settings.storage_s3_bucket,
            prefix=settings.storage_s3_prefix,
            region=settings.storage_s3_region,
            endpoint_url=settings.storage_s3_endpoint_url,
            access_key_id=settings.storage_s3_access_key_id,
            secret_access_key=settings.storage_s3_secret_access_key,
            public_base_url=public_base_url,
        )
    return LocalStorageBackend(
        base_dir=settings.storage_local_dir,
        public_base_url=public_base_url,
    )
