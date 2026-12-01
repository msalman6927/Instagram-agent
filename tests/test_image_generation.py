from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

from app.services.gemini_image import (
    GeminiImageService,
    ImageNotConfiguredError,
    ImageResponseError,
)
from app.services.storage import (
    LocalStorageBackend,
    S3StorageBackend,
    StorageError,
    is_public_https_url,
)


class FakeModels:
    def __init__(self, response) -> None:
        self.response = response
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeClient:
    def __init__(self, response) -> None:
        self.models = FakeModels(response)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def response_with_image(data: bytes | str, mime_type: str):
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            inline_data=SimpleNamespace(
                                data=data,
                                mime_type=mime_type,
                            )
                        )
                    ]
                )
            )
        ]
    )


def test_generate_image_returns_bytes() -> None:
    client = FakeClient(response_with_image(b"png-bytes", "image/png"))
    service = GeminiImageService(
        model="gemini-2.5-flash-image",
        client=client,
    )

    image = service.generate_image("A bright library scene.")

    assert image.image_bytes == b"png-bytes"
    assert image.mime_type == "image/png"
    assert image.prompt == "A bright library scene."
    assert client.models.calls[0]["model"] == "gemini-2.5-flash-image"


def test_generate_image_decodes_base64_string() -> None:
    encoded = base64.b64encode(b"jpeg-bytes").decode("ascii")
    client = FakeClient(response_with_image(encoded, "image/jpeg"))
    service = GeminiImageService(client=client)

    image = service.generate_image("A scene.")

    assert image.image_bytes == b"jpeg-bytes"
    assert image.mime_type == "image/jpeg"


def test_generate_image_requires_image_data() -> None:
    client = FakeClient(SimpleNamespace(candidates=[]))
    service = GeminiImageService(client=client)

    with pytest.raises(ImageResponseError):
        service.generate_image("A scene.")


def test_generate_image_rejects_unsupported_mime_type() -> None:
    client = FakeClient(response_with_image(b"data", "image/gif"))
    service = GeminiImageService(client=client)

    with pytest.raises(ImageResponseError):
        service.generate_image("A scene.")


def test_image_service_requires_api_key() -> None:
    with pytest.raises(ImageNotConfiguredError):
        GeminiImageService(api_key="", timeout_seconds=1)


def test_local_storage_writes_file_and_builds_public_url(tmp_path) -> None:
    storage = LocalStorageBackend(
        base_dir=str(tmp_path),
        public_base_url="https://cdn.example.com/media",
    )

    stored = storage.save_image("draft-id", b"image-bytes", "image/png")

    assert stored.public_url.startswith(
        "https://cdn.example.com/media/draft-id/"
    )
    assert stored.public_url.endswith(".png")
    assert stored.size_bytes == len(b"image-bytes")
    assert (tmp_path / "draft-id").exists()


def test_local_storage_rejects_unsupported_type(tmp_path) -> None:
    storage = LocalStorageBackend(base_dir=str(tmp_path))

    with pytest.raises(StorageError):
        storage.save_image("draft-id", b"data", "image/gif")


class FakeS3Client:
    def __init__(self) -> None:
        self.calls = []

    def put_object(self, **kwargs):
        self.calls.append(kwargs)


def test_s3_storage_public_url_includes_configured_prefix() -> None:
    storage = S3StorageBackend(
        bucket="bucket",
        prefix="instagram",
        public_base_url="https://cdn.example.com/media",
    )
    fake_client = FakeS3Client()
    storage._client = fake_client

    stored = storage.save_image("draft-id", b"image-bytes", "image/png")

    assert stored.path.startswith("instagram/draft-id/")
    assert stored.public_url == f"https://cdn.example.com/media/{stored.path}"
    assert fake_client.calls[0]["Key"] == stored.path
    assert fake_client.calls[0]["Bucket"] == "bucket"


def test_is_public_https_url() -> None:
    assert is_public_https_url("https://cdn.example.com/image.png")
    assert not is_public_https_url("http://cdn.example.com/image.png")
    assert not is_public_https_url("file:///tmp/image.png")
    assert not is_public_https_url(None)
