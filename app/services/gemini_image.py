from __future__ import annotations

import base64
import binascii
import logging
from dataclasses import dataclass
from typing import Any

import httpx
from google import genai
from google.genai import errors, types

from app.core.config import settings
from app.services.gemini import is_gemini_configured

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_MIME_TYPES = {"image/png", "image/jpeg", "image/webp"}


class ImageGenerationError(RuntimeError):
    http_status = 502
    public_message = "Image generation failed."


class ImageNotConfiguredError(ImageGenerationError):
    http_status = 503
    public_message = "Gemini image generation is not configured."


class ImageRateLimitError(ImageGenerationError):
    http_status = 429
    public_message = "Gemini image rate limit exceeded. Please try again later."


class ImageTimeoutError(ImageGenerationError):
    http_status = 504
    public_message = "Gemini image generation timed out."


class ImageResponseError(ImageGenerationError):
    http_status = 502
    public_message = "Gemini returned an invalid image response."


class ImageAPIError(ImageGenerationError):
    http_status = 502
    public_message = "Gemini image request failed."


@dataclass(frozen=True)
class GeneratedImage:
    image_bytes: bytes
    mime_type: str
    model: str
    prompt: str


class GeminiImageService:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        client: Any | None = None,
    ) -> None:
        self._api_key = settings.gemini_api_key if api_key is None else api_key
        self.model = model or settings.gemini_image_model
        self.timeout_seconds = (
            settings.gemini_image_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self._client = client
        self._owns_client = client is None

        if client is None and not is_gemini_configured(self._api_key):
            raise ImageNotConfiguredError("GEMINI_API_KEY is not configured.")

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    timeout=int(self.timeout_seconds * 1000),
                    retry_options=types.HttpRetryOptions(
                        attempts=2,
                        initial_delay=1.0,
                        max_delay=8.0,
                        http_status_codes=[408, 429, 500, 502, 503, 504],
                    ),
                ),
            )
        return self._client

    def generate_image(self, prompt: str) -> GeneratedImage:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("prompt must not be blank")

        client = self._get_client()
        try:
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE", "TEXT"],
                    ),
                )
            except errors.APIError as exc:
                if exc.code == 429:
                    raise ImageRateLimitError(
                        "Gemini image rate limit exceeded."
                    ) from exc
                if exc.code in {408, 504}:
                    raise ImageTimeoutError(
                        "Gemini image generation timed out."
                    ) from exc
                raise ImageAPIError(
                    f"Gemini image request failed with status {exc.code}."
                ) from exc
            except httpx.TimeoutException as exc:
                raise ImageTimeoutError(
                    "Gemini image generation timed out."
                ) from exc
            except TimeoutError as exc:
                raise ImageTimeoutError(
                    "Gemini image generation timed out."
                ) from exc

            return self._parse_image_response(response, prompt)
        finally:
            if self._owns_client:
                self.close()

    def _parse_image_response(self, response: Any, prompt: str) -> GeneratedImage:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            raise ImageResponseError("Gemini image response has no candidates.")

        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data is None:
                continue
            data = getattr(inline_data, "data", None)
            mime_type = (getattr(inline_data, "mime_type", None) or "").lower()
            if not data:
                continue
            image_bytes = self._coerce_image_bytes(data)
            if not image_bytes:
                continue
            if not mime_type:
                mime_type = "image/png"
            if mime_type == "image/jpg":
                mime_type = "image/jpeg"
            if mime_type not in SUPPORTED_IMAGE_MIME_TYPES:
                raise ImageResponseError(
                    f"Unsupported generated image type: {mime_type}."
                )
            return GeneratedImage(
                image_bytes=image_bytes,
                mime_type=mime_type,
                model=self.model,
                prompt=prompt,
            )

        raise ImageResponseError("Gemini image response contains no image data.")

    @staticmethod
    def _coerce_image_bytes(data: Any) -> bytes:
        if isinstance(data, bytes):
            return data
        if isinstance(data, bytearray):
            return bytes(data)
        if isinstance(data, str):
            try:
                return base64.b64decode(data, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ImageResponseError(
                    "Gemini image data is not valid base64."
                ) from exc
        return b""

    def close(self) -> None:
        if self._client is None:
            return
        close = getattr(self._client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.debug("Failed to close the Gemini image client.")
        self._client = None


def get_gemini_image_service() -> GeminiImageService:
    return GeminiImageService()
