from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from app.core.config import settings
from app.schemas.content_plan import ContentPlan
from app.schemas.generation import ContentPackage

logger = logging.getLogger(__name__)

PLACEHOLDER_API_KEYS = {
    "your_gemini_api_key_here",
    "replace_me",
    "changeme",
}

_USE_SETTINGS = object()

SYSTEM_INSTRUCTION = (
    "You are a senior Instagram content strategist. Create a concise, "
    "structured content plan for one Instagram post based on the user's prompt. "
    "Do not write the final caption or hashtags. "
    "Return three to seven distinct key points. "
    "Prefer content types such as single_image, carousel, reel, or story. "
    "Every field must be specific, actionable, and safe for a general audience."
)

GENERATION_SYSTEM_INSTRUCTION = (
    "You are a senior Instagram copywriter and art director. Write the final "
    "caption, hashtags, image prompt, and accessible alt text for one Instagram "
    "post using the supplied plan and research findings. Do not invent sources, "
    "statistics, quotes, or claims that are not supported by the findings. "
    "Keep the caption concise, engaging, and safe for a general audience. "
    "The caption must not contain hashtags; put hashtags in the hashtags field. "
    "The image prompt must be visually specific and must not ask for logos, "
    "real people's likenesses, or copyrighted characters."
)

REVISION_SYSTEM_INSTRUCTION = (
    "You are a senior Instagram editor. Revise the supplied Instagram content "
    "package according to the requested changes while preserving factual "
    "accuracy and platform safety. Return the complete revised package. "
    "The caption must not contain hashtags."
)


class GeminiServiceError(RuntimeError):
    http_status = 502
    public_message = "Gemini request failed."


class GeminiNotConfiguredError(GeminiServiceError):
    http_status = 503
    public_message = "Gemini API is not configured."


class GeminiRateLimitError(GeminiServiceError):
    http_status = 429
    public_message = "Gemini rate limit exceeded. Please try again later."


class GeminiTimeoutError(GeminiServiceError):
    http_status = 504
    public_message = "Gemini request timed out."


class GeminiResponseError(GeminiServiceError):
    http_status = 502
    public_message = "Gemini returned an invalid content plan."


class GeminiAPIError(GeminiServiceError):
    http_status = 502
    public_message = "Gemini API request failed."


def is_gemini_configured(api_key: object = _USE_SETTINGS) -> bool:
    key = settings.gemini_api_key if api_key is _USE_SETTINGS else api_key
    if not isinstance(key, str) or not key.strip():
        return False
    return key.strip() not in PLACEHOLDER_API_KEYS


def build_content_generation_prompt(
    user_prompt: str,
    content_plan: dict[str, Any],
    research_results: list[dict[str, Any]] | None = None,
) -> str:
    sources = []
    for result in research_results or []:
        title = str(result.get("title") or "").strip()[:300]
        url = str(result.get("url") or "").strip()[:2048]
        content = str(result.get("content") or "").strip()[:1200]
        sources.append(f"- {title} ({url}): {content}")
    source_block = "\n".join(sources) or "- No research sources were supplied."
    return (
        "Write the final Instagram post package from the request, content "
        "plan, and research findings below.\n\n"
        f"Original request:\n{user_prompt}\n\n"
        f"Content plan (JSON):\n{json.dumps(content_plan, ensure_ascii=False)}\n\n"
        f"Research findings:\n{source_block}\n\n"
        "Requirements:\n"
        "- Return a complete caption, hashtags, image_prompt, image_alt_text, "
        "and content_format.\n"
        "- The caption must not contain hashtags.\n"
        "- Use only claims supported by the research findings.\n"
        "- Hashtags must be relevant and must not contain spaces.\n"
        "- The image prompt must be safe, specific, and free of real people, "
        "logos, and copyrighted characters."
    )


def build_content_revision_prompt(
    user_prompt: str,
    content_plan: dict[str, Any] | None,
    current_content: dict[str, Any],
    instructions: str,
) -> str:
    return (
        "Revise the Instagram content package below according to the "
        "instructions. Return the complete revised package.\n\n"
        f"Original request:\n{user_prompt}\n\n"
        f"Content plan (JSON):\n{json.dumps(content_plan or {}, ensure_ascii=False)}\n\n"
        f"Current content (JSON):\n"
        f"{json.dumps(current_content, ensure_ascii=False)}\n\n"
        f"Revision instructions:\n{instructions}\n\n"
        "Requirements:\n"
        "- Return a complete caption, hashtags, image_prompt, image_alt_text, "
        "and content_format.\n"
        "- The caption must not contain hashtags.\n"
        "- Do not introduce unsupported factual claims.\n"
        "- Keep every field safe for a general audience."
    )


class GeminiService:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        client: Any | None = None,
    ) -> None:
        self._api_key = settings.gemini_api_key if api_key is None else api_key
        self.model = model or settings.gemini_model
        self.timeout_seconds = (
            settings.gemini_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        self._client = client
        self._owns_client = client is None

        if client is None and not is_gemini_configured(self._api_key):
            raise GeminiNotConfiguredError("GEMINI_API_KEY is not configured.")

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    timeout=int(self.timeout_seconds * 1000),
                    retry_options=types.HttpRetryOptions(
                        attempts=3,
                        initial_delay=1.0,
                        max_delay=8.0,
                        http_status_codes=[408, 429, 500, 502, 503, 504],
                    ),
                ),
            )
        return self._client

    def _build_config(self) -> types.GenerateContentConfig:
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.7,
            response_mime_type="application/json",
            response_json_schema=ContentPlan.model_json_schema(),
        )

    def generate_content_plan(self, prompt: str) -> ContentPlan:
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("prompt must not be blank")

        client = self._get_client()

        try:
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=self._build_config(),
                )
            except errors.APIError as exc:
                if exc.code == 429:
                    raise GeminiRateLimitError(
                        "Gemini rate limit exceeded."
                    ) from exc
                if exc.code in {408, 504}:
                    raise GeminiTimeoutError("Gemini request timed out.") from exc
                raise GeminiAPIError(
                    f"Gemini API request failed with status {exc.code}."
                ) from exc
            except httpx.TimeoutException as exc:
                raise GeminiTimeoutError("Gemini request timed out.") from exc
            except TimeoutError as exc:
                raise GeminiTimeoutError("Gemini request timed out.") from exc

            return self._parse_response(response)
        finally:
            if self._owns_client:
                self.close()

    def generate_content_package(
        self,
        user_prompt: str,
        content_plan: dict[str, Any],
        research_results: list[dict[str, Any]] | None = None,
        instructions: str | None = None,
    ) -> ContentPackage:
        user_prompt = user_prompt.strip()
        if not user_prompt:
            raise ValueError("prompt must not be blank")
        if not content_plan:
            raise ValueError("content_plan must not be empty")

        prompt = build_content_generation_prompt(
            user_prompt,
            content_plan,
            research_results,
        )
        if instructions:
            prompt = f"{prompt}\n\nAdditional instructions:\n{instructions.strip()}"

        client = self._get_client()
        try:
            response = self._request_gemini(
                client,
                prompt,
                types.GenerateContentConfig(
                    system_instruction=GENERATION_SYSTEM_INSTRUCTION,
                    temperature=0.7,
                    response_mime_type="application/json",
                    response_json_schema=ContentPackage.model_json_schema(),
                ),
            )
            return self._parse_model_response(response, ContentPackage)
        finally:
            if self._owns_client:
                self.close()

    def revise_content_package(
        self,
        user_prompt: str,
        content_plan: dict[str, Any] | None,
        current_content: ContentPackage | dict[str, Any],
        instructions: str,
    ) -> ContentPackage:
        user_prompt = user_prompt.strip()
        instructions = instructions.strip()
        if not user_prompt:
            raise ValueError("prompt must not be blank")
        if not instructions:
            raise ValueError("instructions must not be blank")

        current_payload = (
            current_content.model_dump(mode="json")
            if isinstance(current_content, ContentPackage)
            else dict(current_content)
        )
        prompt = build_content_revision_prompt(
            user_prompt,
            content_plan,
            current_payload,
            instructions,
        )

        client = self._get_client()
        try:
            response = self._request_gemini(
                client,
                prompt,
                types.GenerateContentConfig(
                    system_instruction=REVISION_SYSTEM_INSTRUCTION,
                    temperature=0.6,
                    response_mime_type="application/json",
                    response_json_schema=ContentPackage.model_json_schema(),
                ),
            )
            return self._parse_model_response(response, ContentPackage)
        finally:
            if self._owns_client:
                self.close()

    def _request_gemini(
        self,
        client: Any,
        prompt: str,
        config: types.GenerateContentConfig,
    ) -> Any:
        try:
            return client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
        except errors.APIError as exc:
            if exc.code == 429:
                raise GeminiRateLimitError("Gemini rate limit exceeded.") from exc
            if exc.code in {408, 504}:
                raise GeminiTimeoutError("Gemini request timed out.") from exc
            raise GeminiAPIError(
                f"Gemini API request failed with status {exc.code}."
            ) from exc
        except httpx.TimeoutException as exc:
            raise GeminiTimeoutError("Gemini request timed out.") from exc
        except TimeoutError as exc:
            raise GeminiTimeoutError("Gemini request timed out.") from exc

    def _parse_model_response(self, response: Any, model: type[Any]) -> Any:
        try:
            text = response.text
        except Exception as exc:
            raise GeminiResponseError("Gemini response has no text.") from exc

        if not text or not text.strip():
            raise GeminiResponseError("Gemini response is empty.")

        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GeminiResponseError("Gemini response is not valid JSON.") from exc

        if not isinstance(payload, dict):
            raise GeminiResponseError("Gemini response is not a JSON object.")

        if set(payload) != set(model.model_fields):
            raise GeminiResponseError(
                "Gemini response is missing fields or contains unexpected fields."
            )

        try:
            return model.model_validate(payload)
        except ValidationError as exc:
            raise GeminiResponseError(
                "Gemini response failed content validation."
            ) from exc

    def close(self) -> None:
        if self._client is None:
            return
        close = getattr(self._client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.debug("Failed to close the Gemini client.")
        self._client = None

    def _parse_response(self, response: Any) -> ContentPlan:
        try:
            text = response.text
        except Exception as exc:
            raise GeminiResponseError("Gemini response has no text.") from exc

        if not text or not text.strip():
            raise GeminiResponseError("Gemini response is empty.")

        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GeminiResponseError("Gemini response is not valid JSON.") from exc

        if not isinstance(payload, dict):
            raise GeminiResponseError("Gemini response is not a JSON object.")

        expected_fields = set(ContentPlan.model_fields)
        if set(payload) != expected_fields:
            raise GeminiResponseError(
                "Gemini response is missing fields or contains unexpected fields."
            )

        try:
            return ContentPlan.model_validate(payload)
        except ValidationError as exc:
            raise GeminiResponseError(
                "Gemini response failed content plan validation."
            ) from exc


def get_gemini_service() -> GeminiService:
    return GeminiService()
