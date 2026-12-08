"""End-to-end publishing tests against a strict fake Meta Graph API.

Real code under test: the LangGraph content workflow, OpenAIImageService (JPEG
conversion), PostgresStorageBackend (temporary images in the DB), the public
/api/images/{token} endpoint, /api/workflows/auto-post, draft approval,
PublishingService + InstagramAPIClient, MetaAuthService token decryption and
the EmbeddedScheduler thread.

Stubbed: Tavily research, Gemini planning/caption generation, the OpenAI HTTP
client (it returns a real 1024x1536 PNG, like the old configuration produced),
and Meta's servers. The fake Meta enforces Meta's real publishing rules: it
downloads image_url over our own HTTP endpoint and rejects non-JPEG images,
unsupported aspect ratios and invalid/expired tokens with Meta-style errors.
"""

from __future__ import annotations

import base64
import threading
import time
from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from io import BytesIO
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.agents.content_workflow import ContentWorkflowRuntime
from app.api.routes.workflows import (
    get_auto_post_service_factory,
    get_workflow_runtime,
)
from app.core.config import settings
from app.database.models import (
    ContentDraft,
    MetaAccount,
    PublishingAttempt,
    ScheduledPost,
)
from app.database.session import get_db
from app.main import app
from app.scheduler.worker import EmbeddedScheduler, process_due_posts
from app.schemas.content_plan import ContentPlan
from app.schemas.generation import ContentPackage
from app.schemas.research import ResearchResult
from app.services.draft_service import approve_draft
from app.services.gemini_image import OpenAIImageService
from app.services.instagram_publisher import (
    InstagramAPIClient,
    PublishingPermanentError,
    PublishingService,
)
from app.services.meta_auth import MetaAuthService, TokenCipher
from app.services.storage import PostgresStorageBackend

PUBLIC_HOST = "agent.example.com"
IG_USER_ID = "17841400000000000"
VALID_PAGE_TOKEN = "long-lived-page-token"
ADMIN_TOKEN = "e2e-admin-token"


# --------------------------------------------------------------------------
# Fake Meta Graph API with Meta's real publishing rules
# --------------------------------------------------------------------------
class FakeMetaGraph:
    def __init__(self, image_client: TestClient) -> None:
        self.image_client = image_client
        self.containers: dict[str, dict] = {}
        self.published: list[dict] = []
        self.rejections: list[str] = []
        self.lock = threading.Lock()

    @staticmethod
    def _error(message: str, code: int, subcode: int | None = None) -> httpx.Response:
        error = {"message": message, "type": "OAuthException", "code": code}
        if subcode is not None:
            error["error_subcode"] = subcode
        return httpx.Response(400, json={"error": error})

    def _reject(self, message: str, code: int, subcode: int | None = None):
        with self.lock:
            self.rejections.append(message)
        return self._error(message, code, subcode)

    def _check_token(self, token: str | None) -> httpx.Response | None:
        if token != VALID_PAGE_TOKEN:
            return self._reject(
                "Error validating access token: Session has expired.", 190
            )
        return None

    def _download_and_validate_image(self, image_url: str) -> httpx.Response | None:
        parsed = urlparse(image_url)
        if parsed.scheme != "https" or parsed.netloc != PUBLIC_HOST:
            return self._reject(
                "Media download has failed. The media URI doesn't meet our "
                "requirements.",
                9004,
                2207052,
            )
        # Meta fetches the image from our public endpoint.
        response = self.image_client.get(parsed.path)
        if response.status_code != 200:
            return self._reject(
                "Media download has failed. The media URI doesn't meet our "
                "requirements.",
                9004,
                2207052,
            )
        content_type = response.headers.get("content-type", "")
        try:
            image = Image.open(BytesIO(response.content))
            image.load()
        except Exception:
            return self._reject(
                "Only photo or video can be accepted as media type.", 9004, 2207026
            )
        if content_type != "image/jpeg" or image.format != "JPEG":
            return self._reject(
                "Only photo or video can be accepted as media type. "
                "Images must be JPEG.",
                9004,
                2207026,
            )
        ratio = image.width / image.height
        if not 0.8 <= ratio <= 1.91:
            return self._reject("The aspect ratio is not supported.", 36003, 2207009)
        return None

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "graph.facebook.com"
        parts = request.url.path.strip("/").split("/")  # [version, ...]
        if request.method == "POST":
            data = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        else:
            data = dict(request.url.params)
        token_error = self._check_token(data.get("access_token"))
        if token_error is not None:
            return token_error

        if request.method == "POST" and parts[1:] == [IG_USER_ID, "media"]:
            caption = data.get("caption", "")
            if len(caption) > 2200:
                return self._reject("Caption is too long.", 100)
            image_error = self._download_and_validate_image(data.get("image_url", ""))
            if image_error is not None:
                return image_error
            container_id = f"container-{uuid4().hex[:8]}"
            with self.lock:
                self.containers[container_id] = {
                    "image_url": data["image_url"],
                    "caption": caption,
                }
            return httpx.Response(200, json={"id": container_id})

        if request.method == "GET" and len(parts) == 2 and parts[1] in self.containers:
            return httpx.Response(
                200, json={"id": parts[1], "status_code": "FINISHED"}
            )

        if request.method == "POST" and parts[1:] == [IG_USER_ID, "media_publish"]:
            container = self.containers.get(data.get("creation_id", ""))
            if container is None:
                return self._reject("Invalid creation_id.", 100)
            media_id = f"media-{uuid4().hex[:8]}"
            with self.lock:
                self.published.append({"media_id": media_id, **container})
            return httpx.Response(200, json={"id": media_id})

        return httpx.Response(404, json={"error": {"message": "Unknown path", "code": 100}})


# --------------------------------------------------------------------------
# Stubs for the text AI services and the OpenAI HTTP client
# --------------------------------------------------------------------------
def _png(size: tuple[int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGBA", size, (40, 110, 200, 255)).save(buffer, format="PNG")
    return buffer.getvalue()


class FakeOpenAIImages:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        # Return a portrait PNG like the old 1024x1536 PNG configuration did,
        # to prove the service converts it into an Instagram-valid JPEG.
        encoded = base64.b64encode(_png((1024, 1536))).decode("ascii")
        return SimpleNamespace(data=[SimpleNamespace(b64_json=encoded)])


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.images = FakeOpenAIImages()

    def close(self) -> None:
        pass


class StubResearch:
    def search(self, query: str, max_results: int | None = None):
        return [
            ResearchResult(
                title="AI study tools",
                url="https://example.com/ai-study-tools",
                content="Students use AI tools to summarize and plan study time.",
                score=0.9,
                published_date="2026-11-01",
            )
        ]

    def close(self) -> None:
        pass


class StubPlanning:
    def generate_content_plan(self, prompt: str) -> ContentPlan:
        return ContentPlan(
            topic="AI study tools",
            target_audience="University students",
            content_angle="Practical study productivity",
            content_type="single_image",
            visual_concept="Bright desk with laptop and notes",
            key_points=["Summaries", "Planning", "Flashcards"],
            suggested_caption_direction="Helpful and upbeat",
            suggested_tone="Friendly",
        )

    def close(self) -> None:
        pass


class StubGeneration:
    def generate_content_package(self, user_prompt, content_plan, research_results=None, instructions=None):
        return ContentPackage(
            caption="5 AI tools that help you study smarter this semester.",
            hashtags=["#AI", "#StudyTips", "#Students"],
            image_prompt="A bright student desk with a laptop showing AI tools.",
            image_alt_text="A student desk with a laptop and notes.",
            content_format="single_image",
        )

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------
@pytest.fixture()
def factory(db_engine) -> sessionmaker:
    return sessionmaker(bind=db_engine, autoflush=False, expire_on_commit=False)


@pytest.fixture()
def cipher() -> TokenCipher:
    return TokenCipher(Fernet.generate_key().decode())


@pytest.fixture()
def e2e(monkeypatch, factory, cipher) -> Generator[dict, None, None]:
    monkeypatch.setattr(settings, "admin_api_token", ADMIN_TOKEN)

    def per_request_db() -> Generator[Session, None, None]:
        with factory() as session:
            yield session

    app.dependency_overrides[get_db] = per_request_db
    image_client = TestClient(app, base_url=f"https://{PUBLIC_HOST}")
    meta = FakeMetaGraph(image_client)
    openai_client = FakeOpenAIClient()

    runtime = ContentWorkflowRuntime(
        InMemorySaver(),
        research_service_factory=StubResearch,
        planning_service_factory=StubPlanning,
        generation_service_factory=StubGeneration,
        image_service_factory=lambda: OpenAIImageService(
            api_key="test-key", client=openai_client
        ),
        storage_service_factory=lambda: PostgresStorageBackend(
            session_factory=factory,
            public_base_url=f"https://{PUBLIC_HOST}",
        ),
        session_factory=factory,
    )

    def make_publishing_service(db: Session) -> PublishingService:
        return PublishingService(
            db,
            publisher=InstagramAPIClient(
                client=httpx.Client(transport=httpx.MockTransport(meta.handler)),
                poll_interval_seconds=0.01,
                poll_attempts=3,
            ),
            meta_auth=MetaAuthService(cipher=cipher),
        )

    app.dependency_overrides[get_workflow_runtime] = lambda: runtime
    app.dependency_overrides[get_auto_post_service_factory] = (
        lambda: make_publishing_service
    )
    with TestClient(app) as api:
        yield {
            "api": api,
            "meta": meta,
            "openai": openai_client,
            "factory": factory,
            "cipher": cipher,
            "service_factory": make_publishing_service,
            "headers": {"Authorization": f"Bearer {ADMIN_TOKEN}"},
        }
    app.dependency_overrides.clear()


def connect_account(factory: sessionmaker, cipher: TokenCipher, token: str) -> None:
    with factory() as db:
        db.add(
            MetaAccount(
                ig_user_id=IG_USER_ID,
                username="study_smart_ai",
                account_type="instagram_business",
                access_token_encrypted=cipher.encrypt(token),
                scopes=["instagram_content_publish"],
            )
        )
        db.commit()


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_prompt_is_published_to_instagram_immediately(e2e) -> None:
    connect_account(e2e["factory"], e2e["cipher"], VALID_PAGE_TOKEN)

    response = e2e["api"].post(
        "/api/workflows/auto-post",
        json={"prompt": "Post about AI tools for students", "confirm": True},
        headers=e2e["headers"],
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["workflow"]["workflow_status"] == "completed"
    assert body["action"] == "published"
    assert body["publish_result"]["publishing_status"] == "published"

    meta = e2e["meta"]
    assert meta.rejections == []
    assert len(meta.published) == 1
    post = meta.published[0]
    assert body["publish_result"]["media_id"] == post["media_id"]
    assert post["image_url"].startswith(f"https://{PUBLIC_HOST}/api/images/")
    assert "5 AI tools" in post["caption"]
    assert "#StudyTips" in post["caption"]
    # OpenAI was asked for a JPEG in an Instagram-valid size.
    call = e2e["openai"].images.calls[0]
    assert call["output_format"] == "jpeg"
    assert call["size"] == "1024x1024"

    with e2e["factory"]() as db:
        scheduled = db.scalar(select(ScheduledPost))
        assert scheduled.publishing_status == "published"
        draft = db.get(ContentDraft, scheduled.draft_id)
        assert draft.status == "approved"


def test_scheduled_prompt_is_published_by_embedded_scheduler(e2e) -> None:
    connect_account(e2e["factory"], e2e["cipher"], VALID_PAGE_TOKEN)
    scheduled_at = datetime.now(timezone.utc) + timedelta(seconds=2)

    response = e2e["api"].post(
        "/api/workflows/auto-post",
        json={
            "prompt": "Post about AI tools for students",
            "confirm": True,
            "scheduled_at": scheduled_at.isoformat(),
        },
        headers=e2e["headers"],
    )
    assert response.status_code == 200, response.text
    assert response.json()["action"] == "scheduled"
    scheduled_id = response.json()["scheduled_post"]["id"]
    assert e2e["meta"].published == []  # nothing published before due time

    scheduler = EmbeddedScheduler(
        poll_interval_seconds=0.2,
        cycle=lambda: process_due_posts(
            e2e["factory"],
            publishing_service_factory=e2e["service_factory"],
            cleanup_images=False,
        ),
    )
    scheduler.start()
    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not e2e["meta"].published:
            time.sleep(0.1)
    finally:
        scheduler.stop(timeout=5)

    assert len(e2e["meta"].published) == 1, e2e["meta"].rejections
    published_at = datetime.now(timezone.utc)
    assert published_at >= scheduled_at
    status = e2e["api"].get(
        f"/api/scheduled-posts/{scheduled_id}", headers=e2e["headers"]
    ).json()
    assert status["publishing_status"] == "published"
    assert status["last_error"] is None


def test_old_png_portrait_image_is_rejected_by_meta_rules(e2e) -> None:
    """Control: the pre-fix image (raw 1024x1536 PNG) fails Meta's checks."""
    connect_account(e2e["factory"], e2e["cipher"], VALID_PAGE_TOKEN)
    storage = PostgresStorageBackend(
        session_factory=e2e["factory"],
        public_base_url=f"https://{PUBLIC_HOST}",
    )
    stored = storage.save_image("legacy", _png((1024, 1536)), "image/png")
    with e2e["factory"]() as db:
        draft = ContentDraft(
            prompt="legacy",
            research_sources=[],
            caption="Legacy PNG post.",
            hashtags=["#AI"],
            image_url=stored.public_url,
            image_path=stored.path,
            content_format="single_image",
            status="draft",
            approval_metadata={},
        )
        db.add(draft)
        db.flush()
        approve_draft(draft, actor="tester")
        db.commit()
        draft_id = draft.id

    with e2e["factory"]() as db:
        service = e2e["service_factory"](db)
        with pytest.raises(PublishingPermanentError):
            service.publish_now(draft_id)

    assert e2e["meta"].published == []
    assert "JPEG" in e2e["meta"].rejections[0]
    with e2e["factory"]() as db:
        scheduled = db.scalar(select(ScheduledPost))
        assert scheduled.publishing_status == "failed"
        assert "Images must be JPEG" in scheduled.last_error


def test_expired_token_marks_post_failed_with_reason(e2e) -> None:
    connect_account(e2e["factory"], e2e["cipher"], "expired-short-lived-token")

    response = e2e["api"].post(
        "/api/workflows/auto-post",
        json={"prompt": "Post about AI tools for students", "confirm": True},
        headers=e2e["headers"],
    )

    assert response.status_code == 503
    body = response.json()
    assert body["draft_id"] is not None
    assert "invalid or expired" in body["error_message"]
    assert e2e["meta"].published == []
    with e2e["factory"]() as db:
        scheduled = db.scalar(select(ScheduledPost))
        assert scheduled.publishing_status == "failed"  # not stuck/uncertain
        assert scheduled.lease_owner is None
        attempt = db.scalar(select(PublishingAttempt))
        assert attempt.status == "failed"


def test_published_image_endpoint_serves_jpeg_to_meta(e2e) -> None:
    connect_account(e2e["factory"], e2e["cipher"], VALID_PAGE_TOKEN)
    e2e["api"].post(
        "/api/workflows/auto-post",
        json={"prompt": "Post about AI tools for students", "confirm": True},
        headers=e2e["headers"],
    )
    image_url = e2e["meta"].published[0]["image_url"]

    response = e2e["meta"].image_client.get(urlparse(image_url).path)

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    image = Image.open(BytesIO(response.content))
    assert image.format == "JPEG"
    assert image.size == (1024, 1280)  # 2:3 PNG cropped to 4:5 JPEG
