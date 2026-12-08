# Instagram AI Agent

Agentic AI backend for generating, reviewing, scheduling and publishing Instagram content. Phases 1 through 9 are implemented: the FastAPI foundation, Neon PostgreSQL data layer, Gemini content generation, Tavily research, LangGraph orchestration with persistent checkpoints, Gemini image generation, image storage, draft approval/revision, Meta OAuth, Instagram publishing and a database-backed scheduling worker.

## Requirements

- Python 3.12+ (developed and tested with Python 3.12.10)
- Neon PostgreSQL database for the live backend; automated tests use SQLite
- Google Gemini API key for text and image generation
- Tavily API key for live web research
- A Meta app with Instagram Graph API permissions for OAuth and publishing
- An HTTPS-reachable image URL for real Instagram publishing

## Project structure

```text
instagram_ai_agent/
|-- app/
|   |-- main.py                  # FastAPI app factory, CORS, routers, error handlers
|   |-- core/
|   |   |-- config.py            # Pydantic settings loaded from .env
|   |   |-- security.py          # Admin bearer-token dependency
|   |   `-- event_loop.py        # Windows-compatible selector event loop
|   |-- api/routes/
|   |   |-- health.py            # GET /health
|   |   |-- database.py          # GET /api/database/health
|   |   |-- drafts.py            # Draft CRUD, approval, revision, regeneration
|   |   |-- ai.py                # POST /api/ai/content-plan
|   |   |-- research.py          # POST /api/research/search
|   |   |-- workflows.py         # Planning and full generation workflows
|   |   |-- meta.py              # Meta OAuth connect/callback/account
|   |   `-- publishing.py        # Scheduling, cancel, publish-now, attempts
|   |-- schemas/                 # Pydantic request/response models
|   |-- services/
|   |   |-- gemini.py            # Gemini content planning/generation/revision
|   |   |-- gemini_image.py      # Gemini image generation
|   |   |-- storage.py           # Local and S3-compatible image storage
|   |   |-- meta_auth.py         # OAuth state, token encryption, account storage
|   |   |-- instagram_publisher.py # Meta publishing and idempotent attempts
|   |   |-- draft_service.py     # Content hashing, approval, revisions
|   |   `-- tavily_research.py   # Tavily client and validation
|   |-- agents/
|   |   |-- state.py             # Typed LangGraph state and statuses
|   |   |-- nodes.py             # Research and planning nodes
|   |   |-- generation_nodes.py  # Generation, image and draft persistence nodes
|   |   |-- routing.py           # Conditional stage routing
|   |   `-- content_workflow.py  # Graph construction, runtime and resume
|   |-- database/
|   |   |-- base.py
|   |   |-- models.py
|   |   |-- checkpoint.py        # LangGraph PostgreSQL checkpointer manager
|   |   `-- session.py
|   `-- scheduler/
|       `-- worker.py            # Publishing worker (embedded in FastAPI or standalone)
|-- alembic/versions/            # Initial and Phase 6-9 migrations
|-- scripts/check_database.py
|-- tests/
|-- .env.example
`-- requirements.txt
```

## Setup (Windows PowerShell)

```powershell
cd instagram_ai_agent

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

Copy-Item .env.example .env
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

`.env` is ignored by Git and must never contain committed secrets. The example file contains placeholders only.

## Configuration

### Database and admin authentication

```dotenv
DATABASE_URL=postgresql://USER:PASSWORD@HOST/DBNAME?sslmode=require
ADMIN_API_TOKEN=replace_with_a_long_random_token
```

- Plain `postgres://` and `postgresql://` URLs are converted to the `postgresql+psycopg://` driver.
- Neon hosts receive `sslmode=require` automatically when no SSL mode is set.
- `ADMIN_API_TOKEN` protects every write, approval, regeneration, scheduling, publishing and Meta-account endpoint. Send it as `Authorization: Bearer <token>`.
- If `ADMIN_API_TOKEN` is missing, protected endpoints return HTTP 503. A missing or wrong token returns HTTP 401.

### User accounts (JWT signup / login)

```dotenv
JWT_SECRET_KEY=generate_a_random_value_of_at_least_32_characters
JWT_ACCESS_TOKEN_EXPIRE_MINUTES=60
JWT_REFRESH_TOKEN_EXPIRE_DAYS=7
AUTH_SIGNUP_ENABLED=true
```

Generate a secret with `python -c "import secrets; print(secrets.token_urlsafe(48))"` and run `alembic upgrade head` to create the `users` table.

| Endpoint | Purpose |
|---|---|
| `POST /api/auth/signup` | Create an account with any email + password (8-72 chars, a letter and a number). Returns tokens. |
| `POST /api/auth/login` | Email + password, returns `access_token` and `refresh_token`. |
| `POST /api/auth/refresh` | Exchange a refresh token for new tokens. |
| `GET /api/auth/me` | The signed-in user. |

```powershell
$login = Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/auth/login `
  -ContentType "application/json" -Body '{"email":"owner@example.com","password":"MyPassw0rd"}'
$headers = @{ Authorization = "Bearer $($login.access_token)" }
```

In Swagger (`/docs`), click **Authorize** and paste the `access_token`.

Every API endpoint requires `Authorization: Bearer <token>` except `/health`, `/api/database/health`, `/api/auth/signup|login|refresh`, the Meta OAuth callback and `/api/images/{token}` (Meta must reach those two without a login). The token can be a user's access token or `ADMIN_API_TOKEN` (kept for scripts and automation). Passwords are hashed with bcrypt; tokens are signed HS256 JWTs. Set `AUTH_SIGNUP_ENABLED=false` once your accounts exist to stop new signups. All signed-in users share the one connected Instagram account.

### Gemini text and image generation

```dotenv
GEMINI_API_KEY=your_real_key
GEMINI_MODEL=gemini-3.5-flash
GEMINI_TIMEOUT_SECONDS=30
GEMINI_IMAGE_MODEL=gemini-2.5-flash-image
GEMINI_IMAGE_TIMEOUT_SECONDS=90
CAPTION_MAX_LENGTH=2200
HASHTAG_MAX_COUNT=30
```

`GEMINI_IMAGE_MODEL` is configurable. The default `gemini-2.5-flash-image` is a stable image model; newer image models can be selected by name without code changes. The image service uses Gemini's inline image response and validates the MIME type (`image/png`, `image/jpeg` or `image/webp`).

### Tavily

```dotenv
TAVILY_API_KEY=your_real_key
TAVILY_SEARCH_DEPTH=basic
TAVILY_MAX_RESULTS=5
TAVILY_TIMEOUT_SECONDS=20
```

### LangGraph checkpointing

```dotenv
WORKFLOW_CHECKPOINT_ENABLED=true
WORKFLOW_CHECKPOINT_POOL_MIN_SIZE=1
WORKFLOW_CHECKPOINT_POOL_MAX_SIZE=5
WORKFLOW_CHECKPOINT_POOL_TIMEOUT_SECONDS=10
```

Checkpoints use the official `langgraph-checkpoint-postgres` tables in the same Neon database and are created at startup with `AsyncPostgresSaver.setup()`. Tests disable checkpointing automatically and use an in-memory saver.

### Image storage

Generated images are temporarily stored as `BYTEA` in the configured PostgreSQL database and served through a tokenized public endpoint:

```dotenv
STORAGE_BACKEND=postgres
PUBLIC_BASE_URL=https://your-domain.example
```

`PUBLIC_BASE_URL` must be a public HTTP(S) origin reachable by Meta. The generated URL points to `/api/images/{token}` and never assumes `localhost` is reachable. The token is stored hashed; only the URL returned to the workflow contains it.

Local and S3-compatible backends remain available for development or legacy deployments:

```dotenv
STORAGE_BACKEND=local
STORAGE_LOCAL_DIR=media
STORAGE_PUBLIC_BASE_URL=
```

```dotenv
STORAGE_BACKEND=s3
STORAGE_S3_BUCKET=your-bucket
STORAGE_S3_REGION=your-region
STORAGE_S3_ENDPOINT_URL=
STORAGE_S3_ACCESS_KEY_ID=
STORAGE_S3_SECRET_ACCESS_KEY=
STORAGE_S3_PREFIX=instagram
STORAGE_PUBLIC_BASE_URL=https://cdn.example.com
```

The scheduler worker runs lifecycle cleanup for temporary database images. Pending/approved drafts, active publications, and failed or uncertain publishing attempts retain their images. Rejected drafts, replaced images, successfully published images after a grace period, and expired/orphaned drafts are eligible for deletion. Cleanup wipes the stored bytes and marks the row `deleted`, so the public endpoint returns `404` and repeated cleanup remains idempotent.

```dotenv
TEMPORARY_IMAGE_PUBLISHED_GRACE_SECONDS=3600
TEMPORARY_IMAGE_REJECTED_GRACE_SECONDS=0
TEMPORARY_IMAGE_REPLACED_GRACE_SECONDS=0
TEMPORARY_IMAGE_DRAFT_TTL_SECONDS=604800
TEMPORARY_IMAGE_ORPHAN_TTL_SECONDS=86400
TEMPORARY_IMAGE_CLEANUP_BATCH_SIZE=20
```

`boto3` is optional and only required for `STORAGE_BACKEND=s3`; the S3 adapter imports it lazily. Publishing rejects non-HTTPS image URLs.

### Meta / Instagram

```dotenv
META_APP_ID=
META_APP_SECRET=
META_REDIRECT_URI=https://your-domain.example/api/meta/callback
META_API_VERSION=v26.0
META_GRAPH_HOST=graph.facebook.com
META_TOKEN_ENCRYPTION_KEY=
META_OAUTH_STATE_TTL_SECONDS=600
META_OAUTH_SCOPES=instagram_basic,instagram_content_publish,pages_show_list,pages_read_engagement,business_management
META_PUBLISH_POLL_INTERVAL_SECONDS=2
META_PUBLISH_POLL_ATTEMPTS=15
```

Generate the token-encryption key once:

```powershell
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

The OAuth callback uses a signed, expiring state value. Stored Meta access tokens are encrypted with Fernet and are never returned by the API or written to logs. The default integration uses Facebook Login for Business (`graph.facebook.com`) and stores the Instagram business account ID plus the page access token used for publishing. `META_API_VERSION` is configurable because Meta rotates Graph API versions.

### Scheduler worker

```dotenv
SCHEDULER_EMBEDDED_ENABLED=true
SCHEDULER_POLL_INTERVAL_SECONDS=30
SCHEDULER_LEASE_SECONDS=300
SCHEDULER_MAX_ATTEMPTS=3
SCHEDULER_BATCH_SIZE=10
```

## Database migrations

```powershell
alembic current
alembic upgrade head
```

The second migration adds generation/approval fields, `draft_revisions`, `approval_events`, `meta_accounts`, `publishing_attempts`, scheduling leases/retry fields and the `uncertain` publishing status. Review migrations before applying them and do not use `Base.metadata.create_all()` in production.

## Run the backend

```powershell
uvicorn app.main:app --reload --loop app.core.event_loop:selector_loop_factory --host 127.0.0.1 --port 8000
```

The explicit `--loop` factory is required on Windows because psycopg's async mode does not support the default `ProactorEventLoop`. API documentation is available at <http://127.0.0.1:8000/docs>.

## Run the publishing worker

By default the worker runs **inside the FastAPI process** as a background thread (`SCHEDULER_EMBEDDED_ENABLED=true`), so scheduled posts are published wherever uvicorn runs: locally or on Azure App Service. Check it with:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/scheduler/status -Headers $headers
```

On Azure App Service, enable **Configuration → General settings → Always On**, otherwise the app idles and the embedded scheduler stops polling.

To run the worker as a separate process instead, set `SCHEDULER_EMBEDDED_ENABLED=false` and start:

```powershell
python -m app.scheduler.worker
```

Running both at once is safe (rows are claimed with leases and `FOR UPDATE SKIP LOCKED`).

Process one batch and exit:

```powershell
python -m app.scheduler.worker --once
```

The worker polls PostgreSQL with `FOR UPDATE SKIP LOCKED`, claims rows with leases, retries transient failures up to `SCHEDULER_MAX_ATTEMPTS`, and never publishes before `scheduled_at`. A worker crash leaves a lease; expired `publishing` leases are marked `uncertain` for manual review instead of being blindly republished.

## Workflow endpoints

### Research to content plan

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/workflows/content-plan `
  -ContentType "application/json" `
  -Body '{"prompt":"Create an Instagram content plan about AI in university education."}'
```

This preserves the Phase 5 behavior and ends with `workflow_status: "completed"` after content planning.

### Full generation to draft

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/workflows/content `
  -ContentType "application/json" `
  -Body '{"prompt":"Create an Instagram post about 5 AI tools for students."}'
```

Stages: research -> content planning -> final content package -> image generation -> draft persistence. The response includes `generated_content`, `image_url`, `image_path`, `draft_id`, `content_hash` and `workflow_status`.

Full workflow statuses include:

- `completed`: draft saved with `pending_approval` status
- `research_failed`, `planning_failed`, `generation_failed`, `image_failed`, `draft_save_failed`
- `no_research_results`

Retrieve and resume:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/workflows/<thread-id>
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/workflows/<thread-id>/resume
```

Resume preserves completed stage outputs. A planning failure reuses research, a generation failure reuses the content plan, an image failure reuses generated content, and a draft-save failure reuses the generated image. Completed workflows are not rerun.

## Draft, approval and revision endpoints

Public draft creation/listing remains available for compatibility:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/drafts `
  -ContentType "application/json" `
  -Body '{"prompt":"Create an Instagram post about AI study tools."}'
```

Protected endpoints require the admin bearer token:

```powershell
$headers = @{ Authorization = "Bearer $env:ADMIN_API_TOKEN" }
```

- `PATCH /api/drafts/{draft_id}`: edit caption, hashtags, image prompt, alt text, image URL or content format.
- `POST /api/drafts/{draft_id}/approve`: approve the exact current content.
- `POST /api/drafts/{draft_id}/reject`: reject with a required reason.
- `POST /api/drafts/{draft_id}/regenerate`: regenerate content and/or image with Gemini.
- `GET /api/drafts/{draft_id}/revisions`: revision history.
- `GET /api/drafts/{draft_id}/approval-events`: approval/rejection/revocation audit trail.

Approval is bound to a SHA-256 hash of the caption, hashtags, image URL/path and content format. Editing content after approval or regenerating it clears the approval, records an `approval_revoked` event and returns the draft to `pending_approval`. Supplying `expected_content_hash` to the approval endpoint prevents approving a stale version.

Example approval:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/drafts/<draft-id>/approve `
  -Headers $headers `
  -ContentType "application/json" `
  -Body '{"expected_content_hash":"<hash>","actor":"admin"}'
```

## Meta OAuth endpoints

1. Start OAuth (admin):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/meta/connect-url -Headers $headers
```

Open the returned `authorization_url` in a browser. The callback is `GET /api/meta/callback`; it validates the signed state, exchanges the code, upgrades it to a **long-lived** user token, finds the first Instagram business account linked to a page, encrypts the (non-expiring) page token and stores the account.

> Accounts connected before this change hold a short-lived token (about 1 hour) and must be reconnected once, otherwise scheduled posts fail with Meta error 190.

2. Inspect or disconnect (admin):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/meta/account -Headers $headers
Invoke-RestMethod -Method Delete http://127.0.0.1:8000/api/meta/account -Headers $headers
```

Repository tests use mocked HTTP transports and do not perform real OAuth.

## Scheduling and publishing endpoints

All endpoints below require the admin token.

### Prompt to Instagram in one call (auto-post)

```powershell
# Publish immediately
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/workflows/auto-post `
  -Headers $headers `
  -ContentType "application/json" `
  -Body '{"prompt":"Create an Instagram post about 5 AI tools for students.","confirm":true}'

# Or schedule it
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/workflows/auto-post `
  -Headers $headers `
  -ContentType "application/json" `
  -Body '{"prompt":"...","confirm":true,"scheduled_at":"2026-12-09T15:00:00+05:00"}'
```

Runs the full workflow, **auto-approves** the generated draft (recorded as an approval event with actor `auto-post`), then publishes now or schedules it. If publishing fails, the response still includes `draft_id` and a specific `error_message`.

Images are generated as **JPEG** and cropped to an Instagram-supported aspect ratio (4:5 to 1.91:1), because the Graph API rejects PNG and 2:3 images. `PUBLIC_BASE_URL` must be a public HTTPS origin Meta can fetch from (for local testing use a tunnel such as ngrok or cloudflared).

### Retry a failed post

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/scheduled-posts/<id>/retry -Headers $headers
```

Re-queues a `failed` or `uncertain` post (optionally with a new `scheduled_at` in the JSON body). Retry an `uncertain` post only after confirming on Instagram that it was not published.

### Schedule an approved draft

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/scheduled-posts `
  -Headers $headers `
  -ContentType "application/json" `
  -Body '{"draft_id":"<draft-id>","scheduled_at":"2026-11-08T15:00:00+00:00"}'
```

- `scheduled_at` must include a timezone offset and be in the future.
- The draft must be approved and its content hash must still match its approval.
- `auto_publish_without_approval` defaults to `false` and does not bypass content approval; the worker always verifies the approved hash.

### List, inspect and cancel

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/scheduled-posts -Headers $headers
Invoke-RestMethod http://127.0.0.1:8000/api/scheduled-posts/<id> -Headers $headers
Invoke-RestMethod http://127.0.0.1:8000/api/scheduled-posts/<id>/attempts -Headers $headers
Invoke-RestMethod -Method Post "http://127.0.0.1:8000/api/scheduled-posts/<id>/cancel?reason=Changed+plans" -Headers $headers
```

### Publish immediately

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/api/publish `
  -Headers $headers `
  -ContentType "application/json" `
  -Body '{"draft_id":"<draft-id>","confirm":true}'
```

`confirm` must be `true`. Publishing is idempotent per draft content hash: repeating the request after success returns the existing published result instead of creating another post.

Publishing behavior:

- Requires an approved draft whose approved hash still matches the current content.
- Requires a public HTTPS `image_url`.
- Creates a Meta media container, polls its status, then calls `media_publish`.
- Stores the container ID and media ID on the attempt.
- Transient/rate-limit failures retry up to the configured limit.
- Permanent failures are marked `failed`.
- Network failures after a request may have been accepted are marked `uncertain`; those are never automatically retried to avoid duplicate posts.
- Expired worker leases are also marked `uncertain` for manual review.

## Tests

```powershell
python -m pytest -q
```

Automated tests use temporary SQLite databases, mock Gemini, Tavily, Meta HTTP, image generation and publishing clients, and use an in-memory LangGraph checkpointer. They do not call external APIs, do not publish to Instagram, do not write to Neon and do not require real credentials.

Live Gemini tests are excluded by default:

```powershell
python -m pytest -m live -q
```

PostgreSQL checkpoint integration tests are skipped by default:

```powershell
$env:WORKFLOW_CHECKPOINT_LIVE = "1"
python -m pytest -m integration -q
Remove-Item Env:WORKFLOW_CHECKPOINT_LIVE
```

There are no automated live Meta or Tavily tests because they require real accounts, public media hosting and/or paid credits.

## Data model

- `content_drafts`: prompt, research, content plan, generated caption/hashtags/image, topic, workflow thread, content hash, approval hash/metadata, rejection reason and revision count.
- `draft_revisions`: immutable snapshots of each generated or edited content version.
- `approval_events`: approved, rejected and approval-revoked audit events.
- `meta_accounts`: Instagram business account ID, username, encrypted page token, scopes and expiry metadata.
- `scheduled_posts`: draft link, account, schedule, approval/publishing status, idempotency key, lease, attempt limits and error state.
- `publishing_attempts`: per-attempt container/media IDs, status, errors and response metadata.
- `publishing_logs`: legacy-compatible publication logs linked to attempts.
- `temporary_images`: tokenized generated image bytes (`BYTEA`) with draft/thread association, lifecycle status, cleanup eligibility and retry metadata.
- `chat_messages`: conversation history.

All primary keys are UUIDs. Timestamps are UTC-aware in PostgreSQL. Foreign keys use explicit delete behavior, and indexes cover hashes, statuses, scheduled-time lookups, idempotency keys and worker leases.

## Scope and limitations

Implemented: Phases 1 through 9, including full content/image generation, approval-bound revisions, Meta OAuth, idempotent Instagram publishing, a one-shot prompt-to-post endpoint and a PostgreSQL scheduling worker that runs embedded in FastAPI or standalone.

Not implemented: frontend, Redis, Celery, RabbitMQ/Kafka, ChromaDB/RAG, OpenAI, MCP, LangSmith, automatic Meta token refresh, multi-tenant admin accounts, media hosting/CDN provisioning and live publishing tests. Instagram username/password automation is intentionally unsupported; publishing uses the official Meta Graph API. Real publishing requires valid Meta credentials, an Instagram business account, an HTTPS image host and a public callback URL.
