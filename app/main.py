import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.agents.content_workflow import ContentWorkflowRuntime, WorkflowError
from app.api.routes import (
    ai,
    auth,
    database,
    drafts,
    health,
    images,
    meta,
    publishing,
    research,
    workflows,
)
from app.core.config import settings
from app.core.event_loop import configure_windows_event_loop
from app.database.checkpoint import WorkflowCheckpointManager
from app.database.session import DatabaseConfigurationError, get_session_factory
from app.scheduler.worker import EmbeddedScheduler
from app.services.auth_service import AuthError
from app.services.draft_service import DraftDomainError
from app.services.gemini import GeminiServiceError, get_gemini_service
from app.services.gemini_image import ImageGenerationError, get_gemini_image_service
from app.services.instagram_publisher import PublishingError
from app.services.meta_auth import MetaError
from app.services.storage import StorageError, get_storage_service
from app.services.tavily_research import TavilyResearchError

logger = logging.getLogger(__name__)

configure_windows_event_loop()


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        checkpoint_manager: WorkflowCheckpointManager | None = None
        application.state.workflow_runtime = None
        application.state.workflow_checkpoint_manager = None

        if settings.workflow_checkpoint_enabled:
            if settings.database_url and settings.database_url.strip():
                try:
                    checkpoint_manager = await WorkflowCheckpointManager.open(
                        settings.database_url,
                        min_size=settings.workflow_checkpoint_pool_min_size,
                        max_size=settings.workflow_checkpoint_pool_max_size,
                        timeout_seconds=(
                            settings.workflow_checkpoint_pool_timeout_seconds
                        ),
                    )
                    application.state.workflow_runtime = ContentWorkflowRuntime(
                        checkpoint_manager.checkpointer,
                        generation_service_factory=get_gemini_service,
                        image_service_factory=get_gemini_image_service,
                        storage_service_factory=get_storage_service,
                        session_factory=get_session_factory(),
                    )
                    application.state.workflow_checkpoint_manager = (
                        checkpoint_manager
                    )
                except Exception as exc:
                    logger.error(
                        "Workflow checkpoint startup failed: %s",
                        type(exc).__name__,
                    )
                    if checkpoint_manager is not None:
                        try:
                            await checkpoint_manager.close()
                        except Exception as close_exc:
                            logger.error(
                                "Workflow checkpoint cleanup failed: %s",
                                type(close_exc).__name__,
                            )
                        checkpoint_manager = None
            else:
                logger.warning(
                    "Workflow checkpointing is enabled but DATABASE_URL is not set."
                )

        scheduler: EmbeddedScheduler | None = None
        application.state.scheduler = None
        if settings.scheduler_embedded_enabled:
            if settings.database_url and settings.database_url.strip():
                try:
                    scheduler = EmbeddedScheduler()
                    scheduler.start()
                    application.state.scheduler = scheduler
                except Exception as exc:
                    logger.error(
                        "Embedded scheduler startup failed: %s",
                        type(exc).__name__,
                    )
                    scheduler = None
            else:
                logger.warning(
                    "Embedded scheduler is enabled but DATABASE_URL is not set."
                )

        try:
            yield
        finally:
            if scheduler is not None:
                try:
                    scheduler.stop()
                except Exception as exc:
                    logger.error(
                        "Embedded scheduler shutdown failed: %s",
                        type(exc).__name__,
                    )
            application.state.scheduler = None
            application.state.workflow_runtime = None
            if checkpoint_manager is not None:
                try:
                    await checkpoint_manager.close()
                except Exception as exc:
                    logger.error(
                        "Workflow checkpoint shutdown failed: %s",
                        type(exc).__name__,
                    )

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(DatabaseConfigurationError)
    async def handle_database_configuration_error(
        request: Request, exc: DatabaseConfigurationError
    ) -> JSONResponse:
        logger.error("Database configuration error.")
        return JSONResponse(
            status_code=503,
            content={"detail": "Database is not configured."},
        )

    @application.exception_handler(SQLAlchemyError)
    async def handle_database_error(
        request: Request, exc: SQLAlchemyError
    ) -> JSONResponse:
        logger.error("Database operation failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=503,
            content={"detail": "Database operation failed."},
        )

    @application.exception_handler(GeminiServiceError)
    async def handle_gemini_error(
        request: Request, exc: GeminiServiceError
    ) -> JSONResponse:
        logger.error("Gemini request failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": exc.public_message},
        )

    @application.exception_handler(TavilyResearchError)
    async def handle_tavily_error(
        request: Request, exc: TavilyResearchError
    ) -> JSONResponse:
        logger.error("Tavily research failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": exc.public_message},
        )

    @application.exception_handler(WorkflowError)
    async def handle_workflow_error(
        request: Request, exc: WorkflowError
    ) -> JSONResponse:
        logger.error("Workflow request failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": exc.public_message},
        )

    @application.exception_handler(DraftDomainError)
    async def handle_draft_error(
        request: Request, exc: DraftDomainError
    ) -> JSONResponse:
        logger.error("Draft operation failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": exc.public_message},
        )

    @application.exception_handler(ImageGenerationError)
    async def handle_image_error(
        request: Request, exc: ImageGenerationError
    ) -> JSONResponse:
        logger.error("Image generation failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": exc.public_message},
        )

    @application.exception_handler(StorageError)
    async def handle_storage_error(
        request: Request, exc: StorageError
    ) -> JSONResponse:
        logger.error("Image storage failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": exc.public_message},
        )

    @application.exception_handler(MetaError)
    async def handle_meta_error(
        request: Request, exc: MetaError
    ) -> JSONResponse:
        logger.error("Meta integration failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": exc.public_message},
        )

    @application.exception_handler(AuthError)
    async def handle_auth_error(
        request: Request, exc: AuthError
    ) -> JSONResponse:
        headers = (
            {"WWW-Authenticate": "Bearer"}
            if exc.http_status == 401
            else None
        )
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": exc.public_message},
            headers=headers,
        )

    @application.exception_handler(PublishingError)
    async def handle_publishing_error(
        request: Request, exc: PublishingError
    ) -> JSONResponse:
        logger.error("Publishing failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=exc.http_status,
            content={"detail": exc.public_message},
        )

    application.include_router(health.router)
    application.include_router(auth.router)
    application.include_router(database.router)
    application.include_router(drafts.router)
    application.include_router(images.router)
    application.include_router(ai.router)
    application.include_router(research.router)
    application.include_router(workflows.router)
    application.include_router(meta.router)
    application.include_router(publishing.router)

    return application


app = create_app()
