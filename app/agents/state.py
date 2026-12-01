from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

WorkflowStatus = Literal[
    "pending",
    "researching",
    "research_completed",
    "planning",
    "planning_completed",
    "generation_completed",
    "image_completed",
    "completed",
    "no_research_results",
    "research_failed",
    "planning_failed",
    "generation_failed",
    "image_failed",
    "draft_save_failed",
]

WorkflowStep = Literal[
    "initialized",
    "research",
    "research_complete",
    "content_planning",
    "planning_complete",
    "content_generation",
    "generation_complete",
    "image_generation",
    "image_complete",
    "draft_save",
    "draft_saved",
    "completed",
    "no_research_results",
    "research_failed",
    "planning_failed",
    "generation_failed",
    "image_failed",
    "draft_save_failed",
]

MAX_RESEARCH_QUERY_LENGTH = 2000


class ContentWorkflowState(TypedDict, total=False):
    thread_id: str
    workflow_kind: str
    user_prompt: str
    research_query: str
    research_results: list[dict[str, Any]]
    content_plan: dict[str, Any] | None
    generated_content: dict[str, Any] | None
    image_path: str | None
    image_url: str | None
    image_mime_type: str | None
    draft_id: str | None
    content_hash: str | None
    current_step: WorkflowStep
    workflow_status: WorkflowStatus
    error_message: str | None
    error_code: str | None


def build_research_query(user_prompt: str) -> str:
    normalized = re.sub(r"\s+", " ", user_prompt).strip()
    return normalized[:MAX_RESEARCH_QUERY_LENGTH].strip()


def create_initial_state(
    thread_id: str,
    user_prompt: str,
    workflow_kind: str = "planning",
) -> ContentWorkflowState:
    return ContentWorkflowState(
        thread_id=thread_id,
        workflow_kind=workflow_kind,
        user_prompt=user_prompt,
        research_query=build_research_query(user_prompt),
        research_results=[],
        content_plan=None,
        generated_content=None,
        image_path=None,
        image_url=None,
        image_mime_type=None,
        draft_id=None,
        content_hash=None,
        current_step="initialized",
        workflow_status="pending",
        error_message=None,
        error_code=None,
    )
