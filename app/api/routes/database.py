import logging

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from app.database.session import check_database_connection, get_optional_engine
from app.schemas.database import DatabaseHealthResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/database", tags=["database"])


@router.get(
    "/health",
    response_model=DatabaseHealthResponse,
    summary="Check the configured database connection",
)
def database_health(
    response: Response,
    engine: Engine | None = Depends(get_optional_engine),
) -> DatabaseHealthResponse:
    if engine is None:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return DatabaseHealthResponse(status="unhealthy", database="not_configured")

    try:
        check_database_connection(engine)
    except SQLAlchemyError as exc:
        logger.error("Database health check failed: %s", type(exc).__name__)
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return DatabaseHealthResponse(status="unhealthy", database="unavailable")

    return DatabaseHealthResponse(status="healthy", database="connected")
