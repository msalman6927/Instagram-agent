import pytest
import uuid

from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("bypass_auth")


def test_create_draft_returns_created_draft(client: TestClient) -> None:
    response = client.post(
        "/api/drafts",
        json={"prompt": "Create an Instagram post about 5 AI tools for students."},
    )

    assert response.status_code == 201
    body = response.json()
    assert uuid.UUID(body["id"])
    assert body["prompt"] == "Create an Instagram post about 5 AI tools for students."
    assert body["research_summary"] is None
    assert body["research_sources"] == []
    assert body["content_plan"] is None
    assert body["image_url"] is None
    assert body["caption"] is None
    assert body["hashtags"] is None
    assert body["status"] == "draft"
    assert body["created_at"]
    assert body["updated_at"]


def test_create_draft_trims_prompt_whitespace(client: TestClient) -> None:
    response = client.post(
        "/api/drafts",
        json={"prompt": "   AI study tools for students   "},
    )

    assert response.status_code == 201
    assert response.json()["prompt"] == "AI study tools for students"


def test_create_draft_rejects_blank_prompt(client: TestClient) -> None:
    response = client.post("/api/drafts", json={"prompt": "   "})

    assert response.status_code == 422


def test_list_and_get_drafts(client: TestClient) -> None:
    first = client.post("/api/drafts", json={"prompt": "First draft prompt."}).json()
    second = client.post("/api/drafts", json={"prompt": "Second draft prompt."}).json()

    list_response = client.get("/api/drafts")
    assert list_response.status_code == 200
    drafts = list_response.json()
    assert {draft["id"] for draft in drafts} == {first["id"], second["id"]}

    detail_response = client.get(f"/api/drafts/{first['id']}")
    assert detail_response.status_code == 200
    assert detail_response.json()["id"] == first["id"]


def test_get_missing_draft_returns_404(client: TestClient) -> None:
    response = client.get(f"/api/drafts/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"detail": "Draft not found."}


def test_get_draft_with_invalid_uuid_returns_422(client: TestClient) -> None:
    response = client.get("/api/drafts/not-a-uuid")

    assert response.status_code == 422
