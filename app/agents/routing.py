from __future__ import annotations

from langgraph.graph import END

from app.agents.state import ContentWorkflowState


def route_after_research(state: ContentWorkflowState) -> str:
    if (
        state.get("workflow_status") == "research_completed"
        and state.get("research_results")
    ):
        return "content_planning"
    return END


def route_after_planning(state: ContentWorkflowState) -> str:
    if state.get("workflow_status") == "planning_completed":
        return "content_generation"
    return END


def route_after_generation(state: ContentWorkflowState) -> str:
    if (
        state.get("workflow_status") == "generation_completed"
        and state.get("generated_content")
    ):
        return "image_generation"
    return END


def route_after_image(state: ContentWorkflowState) -> str:
    if (
        state.get("workflow_status") == "image_completed"
        and state.get("image_path")
    ):
        return "draft_persistence"
    return END
