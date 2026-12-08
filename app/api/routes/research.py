from fastapi import APIRouter, Depends

from app.core.security import require_auth

from app.schemas.research import ResearchRequest, ResearchResponse
from app.services.tavily_research import (
    TavilyResearchService,
    get_tavily_research_service,
)

router = APIRouter(
    prefix="/api/research",
    tags=["research"],
    dependencies=[Depends(require_auth)],
)


@router.post(
    "/search",
    response_model=ResearchResponse,
    summary="Search the web for source material",
)
def search_web(
    request: ResearchRequest,
    service: TavilyResearchService = Depends(get_tavily_research_service),
) -> ResearchResponse:
    results = service.search(request.query, max_results=request.max_results)
    return ResearchResponse(
        query=request.query,
        results=results,
        total_results=len(results),
    )
