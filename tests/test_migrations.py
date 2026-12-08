from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_alembic_upgrade_and_downgrade(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    database_path = tmp_path / "migrations.db"
    database_url = f"sqlite:///{database_path}"
    monkeypatch.setenv("DATABASE_URL", database_url)

    alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
    command.upgrade(alembic_config, "head")

    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())

        assert {
            "alembic_version",
            "content_drafts",
            "scheduled_posts",
            "publishing_logs",
            "chat_messages",
            "meta_accounts",
            "draft_revisions",
            "approval_events",
            "publishing_attempts",
            "temporary_images",
            "users",
        } <= tables

        scheduled_post_fks = inspector.get_foreign_keys("scheduled_posts")
        publishing_log_fks = inspector.get_foreign_keys("publishing_logs")
        publishing_attempt_fks = inspector.get_foreign_keys(
            "publishing_attempts"
        )

        assert any(
            fk["referred_table"] == "content_drafts" for fk in scheduled_post_fks
        )
        assert any(
            fk["referred_table"] == "meta_accounts" for fk in scheduled_post_fks
        )
        assert any(
            fk["referred_table"] == "scheduled_posts"
            for fk in publishing_log_fks
        )
        assert any(
            fk["referred_table"] == "publishing_attempts"
            for fk in publishing_log_fks
        )
        assert any(
            fk["referred_table"] == "scheduled_posts"
            for fk in publishing_attempt_fks
        )

        draft_columns = {
            column["name"]
            for column in inspector.get_columns("content_drafts")
        }
        assert {
            "thread_id",
            "content_hash",
            "approved_content_hash",
            "revision_count",
        } <= draft_columns

        scheduled_columns = {
            column["name"]
            for column in inspector.get_columns("scheduled_posts")
        }
        assert {
            "idempotency_key",
            "lease_expires_at",
            "attempt_count",
            "max_attempts",
        } <= scheduled_columns

        temporary_image_columns = {
            column["name"]
            for column in inspector.get_columns("temporary_images")
        }
        assert {
            "draft_id",
            "reference_id",
            "path",
            "token_hash",
            "image_data",
            "mime_type",
            "status",
            "cleanup_eligible_at",
        } <= temporary_image_columns
    finally:
        engine.dispose()

    command.downgrade(alembic_config, "base")

    engine = create_engine(database_url)
    try:
        remaining_tables = set(inspect(engine).get_table_names())
        assert "content_drafts" not in remaining_tables
        assert "scheduled_posts" not in remaining_tables
        assert "publishing_logs" not in remaining_tables
        assert "temporary_images" not in remaining_tables
        assert "chat_messages" not in remaining_tables
        assert "users" not in remaining_tables
    finally:
        engine.dispose()
