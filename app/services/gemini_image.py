from __future__ import annotations

import base64
import binascii
import logging
from dataclasses import dataclass
from typing import Any

import openai
from openai import OpenAI

from app.core.config import settings
from app.services.image_utils import (
    INSTAGRAM_JPEG_MIME_TYPE,
    InstagramImageError,
    ensure_instagram_jpeg,
    looks_like_supported_image,
)

logger = logging.getLogger(__name__)

OPENAI_IMAGE_ENDPOINT = "https://api.openai.com/v1/images/generations"
# Instagram content publishing accepts only JPEG images with an aspect ratio
# between 4:5 and 1.91:1. The previous 1024x1536 (2:3) PNG was rejected by Meta.
INSTAGRAM_IMAGE_SIZE = "1024x1024"
OPENAI_IMAGE_OUTPUT_FORMAT = "jpeg"
OPENAI_IMAGE_MIME_TYPE = INSTAGRAM_JPEG_MIME_TYPE
PLACEHOLDER_API_KEYS = {
    "",
    "changeme",
    "your-api-key",
    "your_api_key",
    "replace-me",
    "placeholder",
    "your_openai_api_key_here",
}


class ImageGenerationError(RuntimeError):
    public_message = "Image generation failed."


class ImageNotConfiguredError(ImageGenerationError):
    public_message = "OpenAI image generation is not configured."


class ImageRateLimitError(ImageGenerationError):
    public_message = "OpenAI image rate limit exceeded. Please try again later."


class ImageTimeoutError(ImageGenerationError):
    public_message = "OpenAI image generation timed out."


class ImageResponseError(ImageGenerationError):
    public_message = "OpenAI returned an invalid image response."


class ImageAPIError(ImageGenerationError):
    public_message = "OpenAI image request failed."


class ImageAuthenticationError(ImageGenerationError):
    public_message = "OpenAI image authentication or permission failed."


class ImageBudgetError(ImageGenerationError):
    public_message = "OpenAI API quota or billing is insufficient."


@dataclass
class GeneratedImage:
    image_bytes: bytes
    mime_type: str
    model: str
    prompt: str


def is_openai_configured(api_key: str | None) -> bool:
    return bool(api_key and api_key.strip().lower() not in PLACEHOLDER_API_KEYS)


is_gemini_configured = is_openai_configured


def _error_code(exc: BaseException) -> str | None:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code:
        return code

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body_code = body.get("code")
        if isinstance(body_code, str) and body_code:
            return body_code
        error = body.get("error")
        if isinstance(error, dict):
            nested_code = error.get("code")
            if isinstance(nested_code, str) and nested_code:
                return nested_code
    return None


def _is_insufficient_quota(exc: BaseException) -> bool:
    code = _error_code(exc)
    if code in {"insufficient_quota", "billing_hard_limit_reached"}:
        return True
    message = str(getattr(exc, "message", "") or exc).lower()
    return (
        "insufficient quota" in message
        or "exceeded your current quota" in message
        or "billing hard limit" in message
    )


def _is_valid_image(image_bytes: bytes) -> bool:
    return looks_like_supported_image(image_bytes)


def _decode_image(response: Any) -> bytes:
    data = getattr(response, "data", None)
    if not isinstance(data, list) or not data:
        raise ImageResponseError("OpenAI image response contains no image data.")

    encoded = getattr(data[0], "b64_json", None)
    if not isinstance(encoded, str) or not encoded.strip():
        raise ImageResponseError("OpenAI image response contains no base64 data.")

    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageResponseError(
            "OpenAI image response contains invalid base64 data."
        ) from exc

    if not _is_valid_image(image_bytes):
        raise ImageResponseError("OpenAI returned invalid image data.")
    try:
        return ensure_instagram_jpeg(image_bytes)
    except InstagramImageError as exc:
        raise ImageResponseError(
            "OpenAI image could not be converted to an Instagram JPEG."
        ) from exc


class OpenAIImageService:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        quality: str | None = None,
        timeout_seconds: float | None = None,
        client: Any | None = None,
    ) -> None:
        resolved_api_key = settings.openai_api_key if api_key is None else api_key
        if not is_openai_configured(resolved_api_key):
            raise ImageNotConfiguredError("OPENAI_API_KEY is not configured.")

        resolved_model = model or settings.openai_image_model
        if not resolved_model or not resolved_model.strip():
            raise ImageNotConfiguredError("OPENAI_IMAGE_MODEL is not configured.")

        resolved_quality = quality or settings.openai_image_quality
        if not resolved_quality or not resolved_quality.strip():
            raise ImageNotConfiguredError("OPENAI_IMAGE_QUALITY is not configured.")

        resolved_timeout = (
            settings.gemini_image_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        if resolved_timeout <= 0:
            raise ValueError("timeout_seconds must be greater than zero")

        self.api_key = resolved_api_key
        self.model = resolved_model.strip()
        self.quality = resolved_quality.strip()
        self.timeout_seconds = float(resolved_timeout)
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = OpenAI(
                api_key=self.api_key,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
        return self._client

    def generate_image(self, prompt: str) -> GeneratedImage:
        cleaned_prompt = prompt.strip() if isinstance(prompt, str) else ""
        if not cleaned_prompt:
            raise ValueError("image prompt must not be blank")

        try:
            response = self._get_client().images.generate(
                model=self.model,
                prompt=cleaned_prompt,
                n=1,
                size=INSTAGRAM_IMAGE_SIZE,
                quality=self.quality,
                output_format=OPENAI_IMAGE_OUTPUT_FORMAT,
            )
        except openai.AuthenticationError as exc:
            logger.error("OpenAI image authentication failed.")
            raise ImageAuthenticationError(
                "OpenAI image authentication failed."
            ) from exc
        except openai.PermissionDeniedError as exc:
            logger.error("OpenAI image permission denied.")
            raise ImageAuthenticationError(
                "OpenAI image permission denied."
            ) from exc
        except openai.RateLimitError as exc:
            code = _error_code(exc)
            if _is_insufficient_quota(exc):
                logger.error(
                    "OpenAI image quota exhausted code=%s",
                    code or "unknown",
                )
                raise ImageBudgetError(
                    "OpenAI API quota or billing is insufficient."
                ) from exc
            logger.warning(
                "OpenAI image rate limited code=%s",
                code or "unknown",
            )
            raise ImageRateLimitError(
                "OpenAI image rate limit exceeded."
            ) from exc
        except openai.APITimeoutError as exc:
            logger.error("OpenAI image request timed out.")
            raise ImageTimeoutError("OpenAI image request timed out.") from exc
        except openai.APIConnectionError as exc:
            logger.error("OpenAI image connection failed.")
            raise ImageAPIError(
                "Could not reach the OpenAI image API."
            ) from exc
        except openai.APIStatusError as exc:
            code = _error_code(exc)
            if exc.status_code in (401, 403):
                logger.error(
                    "OpenAI image auth error status=%s code=%s",
                    exc.status_code,
                    code or "unknown",
                )
                raise ImageAuthenticationError(
                    "OpenAI image authentication or permission failed."
                ) from exc
            if exc.status_code == 402 or _is_insufficient_quota(exc):
                logger.error(
                    "OpenAI image billing error status=%s code=%s",
                    exc.status_code,
                    code or "unknown",
                )
                raise ImageBudgetError(
                    "OpenAI API quota or billing is insufficient."
                ) from exc
            if exc.status_code == 429:
                logger.warning(
                    "OpenAI image rate limited status=%s code=%s",
                    exc.status_code,
                    code or "unknown",
                )
                raise ImageRateLimitError(
                    "OpenAI image rate limit exceeded."
                ) from exc
            logger.error(
                "OpenAI image API error status=%s code=%s",
                exc.status_code,
                code or "unknown",
            )
            raise ImageAPIError(
                "OpenAI image request failed."
            ) from exc
        except openai.OpenAIError as exc:
            logger.error(
                "OpenAI image SDK error: %s",
                type(exc).__name__,
            )
            raise ImageAPIError("OpenAI image request failed.") from exc

        image_bytes = _decode_image(response)
        return GeneratedImage(
            image_bytes=image_bytes,
            mime_type=OPENAI_IMAGE_MIME_TYPE,
            model=self.model,
            prompt=cleaned_prompt,
        )

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None


GeminiImageService = OpenAIImageService


def get_openai_image_service() -> OpenAIImageService:
    return OpenAIImageService()


get_gemini_image_service = get_openai_image_service
