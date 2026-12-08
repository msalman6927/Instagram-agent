from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Instagram AI Agent"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = False

    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    database_url: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash"
    gemini_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    tavily_api_key: str | None = None
    tavily_search_depth: Literal["basic", "advanced"] = "basic"
    tavily_max_results: int = Field(default=5, ge=1, le=10)
    tavily_timeout_seconds: float = Field(default=20.0, ge=1, le=120)

    workflow_checkpoint_enabled: bool = True
    workflow_checkpoint_pool_min_size: int = Field(default=1, ge=1, le=10)
    workflow_checkpoint_pool_max_size: int = Field(default=5, ge=1, le=20)
    workflow_checkpoint_pool_timeout_seconds: float = Field(
        default=10.0, gt=0, le=60
    )

    admin_api_token: str | None = None

    # JWT user authentication (signup/login). JWT_SECRET_KEY must be a long
    # random value (at least 32 characters).
    jwt_secret_key: str | None = None
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=60, ge=5, le=1440)
    jwt_refresh_token_expire_days: int = Field(default=7, ge=1, le=90)
    auth_signup_enabled: bool = True

    gemini_image_model: str = "gemini-2.5-flash-image"
    gemini_image_timeout_seconds: float = Field(default=90.0, gt=0, le=600)

    openai_api_key: str | None = None
    openai_image_model: str = "gpt-image-2.6-flare"
    openai_image_quality: Literal["low", "medium", "high", "auto"] = "low"

    caption_max_length: int = Field(default=2200, ge=100, le=2200)
    hashtag_max_count: int = Field(default=30, ge=1, le=30)

    storage_backend: Literal["postgres", "local", "s3"] = "postgres"
    storage_local_dir: str = "media"
    storage_public_base_url: str | None = None
    public_base_url: str | None = None
    storage_s3_bucket: str | None = None
    storage_s3_region: str | None = None
    storage_s3_endpoint_url: str | None = None
    storage_s3_access_key_id: str | None = None
    storage_s3_secret_access_key: str | None = None
    storage_s3_prefix: str = "instagram"

    temporary_image_published_grace_seconds: int = Field(
        default=3600, ge=0, le=604800
    )
    temporary_image_rejected_grace_seconds: int = Field(
        default=0, ge=0, le=604800
    )
    temporary_image_replaced_grace_seconds: int = Field(
        default=0, ge=0, le=604800
    )
    temporary_image_draft_ttl_seconds: int = Field(
        default=604800, ge=3600, le=2592000
    )
    temporary_image_orphan_ttl_seconds: int = Field(
        default=86400, ge=3600, le=2592000
    )
    temporary_image_cleanup_batch_size: int = Field(default=20, ge=1, le=100)

    meta_app_id: str | None = None
    meta_app_secret: str | None = None
    meta_redirect_uri: str | None = None
    meta_api_version: str = "v26.0"
    meta_graph_host: str = "graph.facebook.com"
    meta_token_encryption_key: str | None = None
    meta_oauth_state_ttl_seconds: int = Field(default=600, ge=60, le=3600)
    meta_oauth_scopes: str = (
        "instagram_basic,instagram_content_publish,pages_show_list,"
        "pages_read_engagement,business_management"
    )
    meta_publish_poll_interval_seconds: float = Field(default=2.0, gt=0, le=30)
    meta_publish_poll_attempts: int = Field(default=15, ge=1, le=60)

    # Run the publishing worker inside the FastAPI process. Set to false if
    # the worker runs as a separate process (python -m app.scheduler.worker).
    scheduler_embedded_enabled: bool = True
    scheduler_poll_interval_seconds: float = Field(default=30.0, gt=0)
    scheduler_lease_seconds: int = Field(default=300, ge=30, le=3600)
    scheduler_max_attempts: int = Field(default=3, ge=1, le=10)
    scheduler_batch_size: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def validate_checkpoint_pool_sizes(self) -> "Settings":
        if self.workflow_checkpoint_pool_max_size < (
            self.workflow_checkpoint_pool_min_size
        ):
            raise ValueError(
                "workflow_checkpoint_pool_max_size must be greater than or equal "
                "to workflow_checkpoint_pool_min_size"
            )
        return self

    @field_validator("meta_api_version")
    @classmethod
    def validate_meta_api_version(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("META_API_VERSION must not be blank")
        return value

    @field_validator("meta_graph_host")
    @classmethod
    def validate_meta_graph_host(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("META_GRAPH_HOST must not be blank")
        if "/" in value or ":" in value:
            raise ValueError("META_GRAPH_HOST must be a hostname only")
        return value

    @property
    def cors_origins_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    @property
    def meta_oauth_scopes_list(self) -> list[str]:
        return [
            scope.strip()
            for scope in self.meta_oauth_scopes.split(",")
            if scope.strip()
        ]

    @property
    def meta_graph_base_url(self) -> str:
        return f"https://{self.meta_graph_host}/{self.meta_api_version}"

    @property
    def effective_public_base_url(self) -> str | None:
        value = (self.public_base_url or self.storage_public_base_url or "").strip()
        return value.rstrip("/") or None


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
