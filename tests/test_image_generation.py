from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from types import SimpleNamespace

import openai
import pytest
from PIL import Image

from app.agents.generation_nodes import make_image_generation_node
from app.schemas.generation import ContentPackage
from app.services.gemini_image import (
    ImageAPIError,
    ImageAuthenticationError,
    ImageBudgetError,
    ImageNotConfiguredError,
    ImageRateLimitError,
    ImageResponseError,
    ImageTimeoutError,
    OpenAIImageService,
)
from app.services.storage import (
    LocalStorageBackend,
    S3StorageBackend,
    StorageError,
    is_public_https_url,
)

def _make_image(size, fmt: str, color=(30, 120, 200)) -> bytes:
    buffer = BytesIO()
    mode = "RGBA" if fmt == "PNG" else "RGB"
    Image.new(mode, size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def _decode(image_bytes: bytes) -> Image.Image:
    image = Image.open(BytesIO(image_bytes))
    image.load()
    return image


PNG_BYTES = _make_image((64, 64), "PNG")
ALT_PNG_BYTES = _make_image((64, 64), "PNG", color=(200, 50, 50))
JPEG_BYTES = _make_image((64, 64), "JPEG")


class FakeImages:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.result


class FakeOpenAIClient:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.images = FakeImages(result=result, error=error)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def image_result(image_bytes: bytes) -> SimpleNamespace:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return SimpleNamespace(data=[SimpleNamespace(b64_json=encoded)])


def status_error(
    error_type,
    status_code: int,
    code: str | None,
    message: str = "OpenAI request failed",
):
    request = SimpleNamespace(
        method="POST",
        url="https://api.openai.com/v1/images/generations",
        headers={},
    )
    response = SimpleNamespace(
        status_code=status_code,
        headers={},
        request=request,
        history=[],
        next_request=None,
    )
    body = {"code": code, "message": message} if code else {"message": message}
    return error_type(message, response=response, body=body)


def test_generate_image_returns_decoded_bytes_and_request_options() -> None:
    client = FakeOpenAIClient(result=image_result(PNG_BYTES))
    service = OpenAIImageService(
        api_key="test-openai-key",
        model="gpt-image-2.6-flare",
        quality="low",
        client=client,
    )

    image = service.generate_image("A bright library scene.")

    assert image.image_bytes.startswith(b"\xff\xd8\xff")
    assert _decode(image.image_bytes).format == "JPEG"
    assert image.mime_type == "image/jpeg"
    assert image.prompt == "A bright library scene."
    assert image.model == "gpt-image-2.6-flare"
    assert client.images.calls[0] == {
        "model": "gpt-image-2.6-flare",
        "prompt": "A bright library scene.",
        "n": 1,
        "size": "1024x1024",
        "quality": "low",
        "output_format": "jpeg",
    }


def test_generate_image_decodes_base64_payload() -> None:
    client = FakeOpenAIClient(result=image_result(ALT_PNG_BYTES))
    service = OpenAIImageService(api_key="test-key", client=client)

    image = service.generate_image("A scene.")

    decoded = _decode(image.image_bytes)
    assert decoded.format == "JPEG"
    assert decoded.size == (64, 64)


def test_generate_image_requires_configured_api_key() -> None:
    with pytest.raises(ImageNotConfiguredError):
        OpenAIImageService(api_key="", timeout_seconds=1)


def test_generate_image_maps_authentication_failure_without_retry() -> None:
    client = FakeOpenAIClient(
        error=status_error(openai.AuthenticationError, 401, "invalid_api_key")
    )
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageAuthenticationError):
        service.generate_image("A scene.")

    assert len(client.images.calls) == 1


def test_generate_image_maps_insufficient_quota() -> None:
    client = FakeOpenAIClient(
        error=status_error(
            openai.RateLimitError,
            429,
            "insufficient_quota",
            "You exceeded your current quota.",
        )
    )
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageBudgetError):
        service.generate_image("A scene.")

    assert len(client.images.calls) == 1


def test_generate_image_maps_rate_limit_without_retry() -> None:
    client = FakeOpenAIClient(
        error=status_error(
            openai.RateLimitError,
            429,
            "rate_limit_exceeded",
            "Slow down",
        )
    )
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageRateLimitError):
        service.generate_image("A scene.")

    assert len(client.images.calls) == 1


def test_generate_image_maps_timeout() -> None:
    request = SimpleNamespace(
        method="POST",
        url="https://api.openai.com/v1/images/generations",
        headers={},
    )
    client = FakeOpenAIClient(error=openai.APITimeoutError(request=request))
    service = OpenAIImageService(
        api_key="test-key",
        timeout_seconds=1,
        client=client,
    )

    with pytest.raises(ImageTimeoutError):
        service.generate_image("A scene.")


def test_generate_image_maps_network_error() -> None:
    request = SimpleNamespace(
        method="POST",
        url="https://api.openai.com/v1/images/generations",
        headers={},
    )
    client = FakeOpenAIClient(
        error=openai.APIConnectionError(message="no route", request=request)
    )
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageAPIError):
        service.generate_image("A scene.")


def test_generate_image_maps_server_error() -> None:
    client = FakeOpenAIClient(
        error=status_error(openai.InternalServerError, 500, "server_error")
    )
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageAPIError):
        service.generate_image("A scene.")


def test_generate_image_rejects_empty_response() -> None:
    client = FakeOpenAIClient(result=SimpleNamespace(data=[]))
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageResponseError):
        service.generate_image("A scene.")


def test_generate_image_rejects_missing_base64() -> None:
    client = FakeOpenAIClient(
        result=SimpleNamespace(data=[SimpleNamespace(b64_json=None)])
    )
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageResponseError):
        service.generate_image("A scene.")


def test_generate_image_rejects_invalid_base64() -> None:
    client = FakeOpenAIClient(
        result=SimpleNamespace(data=[SimpleNamespace(b64_json="not-base64$$$")])
    )
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageResponseError):
        service.generate_image("A scene.")


def test_generate_image_rejects_non_png_bytes() -> None:
    encoded = base64.b64encode(b"not-a-real-png-image").decode("ascii")
    client = FakeOpenAIClient(
        result=SimpleNamespace(data=[SimpleNamespace(b64_json=encoded)])
    )
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageResponseError):
        service.generate_image("A scene.")


def test_openai_image_passes_into_existing_local_storage(tmp_path) -> None:
    client = FakeOpenAIClient(result=image_result(PNG_BYTES))
    service = OpenAIImageService(api_key="test-key", client=client)
    storage = LocalStorageBackend(
        base_dir=str(tmp_path),
        public_base_url="https://cdn.example.com/media",
    )

    image = service.generate_image("A scene.")
    stored = storage.save_image("draft-id", image.image_bytes, image.mime_type)

    assert stored.public_url.startswith(
        "https://cdn.example.com/media/draft-id/"
    )
    assert stored.public_url.endswith(".jpg")
    assert (tmp_path / stored.path).read_bytes() == image.image_bytes


def test_image_generation_node_uses_openai_and_existing_storage(tmp_path) -> None:
    content = ContentPackage(
        caption="A calm morning.",
        hashtags=["#morning"],
        image_prompt="A calm sunrise over a lake.",
        image_alt_text="Sunrise over a lake.",
        content_format="single_image",
    )

    def image_service_factory():
        return OpenAIImageService(
            api_key="test-key",
            client=FakeOpenAIClient(result=image_result(PNG_BYTES)),
        )

    node = make_image_generation_node(
        image_service_factory=image_service_factory,
        storage_factory=lambda: LocalStorageBackend(
            base_dir=str(tmp_path),
            public_base_url="https://cdn.example.com/media",
        ),
    )

    result = asyncio.run(
        node(
            {
                "thread_id": "thread-1",
                "generated_content": content.model_dump(),
            }
        )
    )

    assert result["current_step"] == "image_complete"
    assert result["workflow_status"] == "image_completed"
    assert result["error_code"] is None
    assert result["image_url"].startswith(
        "https://cdn.example.com/media/thread-1/"
    )
    assert result["image_mime_type"] == "image/jpeg"
    assert _decode((tmp_path / result["image_path"]).read_bytes()).format == "JPEG"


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


def test_generate_image_accepts_jpeg_payload() -> None:
    client = FakeOpenAIClient(result=image_result(JPEG_BYTES))
    service = OpenAIImageService(api_key="test-key", client=client)

    image = service.generate_image("A scene.")

    assert _decode(image.image_bytes).format == "JPEG"


def test_generate_image_rejects_undecodable_payload() -> None:
    bogus = b"\x89PNG\r\n\x1a\n" + b"not-a-real-png-payload"
    client = FakeOpenAIClient(result=image_result(bogus))
    service = OpenAIImageService(api_key="test-key", client=client)

    with pytest.raises(ImageResponseError):
        service.generate_image("A scene.")


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((1024, 1536), (1024, 1280)),  # 2:3 portrait -> cropped to 4:5
        ((2000, 500), (955, 500)),  # 4:1 landscape -> cropped to 1.91:1
        ((1024, 1024), (1024, 1024)),  # square is already valid
    ],
)
def test_ensure_instagram_jpeg_crops_to_supported_aspect_ratio(
    size, expected
) -> None:
    from app.services.image_utils import ensure_instagram_jpeg

    result = _decode(ensure_instagram_jpeg(_make_image(size, "PNG")))

    assert result.format == "JPEG"
    assert result.mode == "RGB"
    assert result.size == expected
    assert 0.8 <= result.width / result.height <= 1.91
