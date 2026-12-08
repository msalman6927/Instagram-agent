from fastapi import APIRouter, Depends

from app.core.security import require_auth

from app.schemas.content_plan import ContentPlan, ContentPlanRequest
from app.services.gemini import GeminiService, get_gemini_service

router = APIRouter(
    prefix="/api/ai",
    tags=["ai"],
    dependencies=[Depends(require_auth)],
)


@router.post(
    "/content-plan",
    response_model=ContentPlan,
    summary="Generate a structured Instagram content plan",
)
def create_content_plan(
    request: ContentPlanRequest,
    service: GeminiService = Depends(get_gemini_service),
) -> ContentPlan:
    return service.generate_content_plan(request.prompt)
