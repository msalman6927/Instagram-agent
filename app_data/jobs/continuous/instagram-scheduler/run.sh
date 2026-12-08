#!/usr/bin/env bash
set -euo pipefail

APP_ROOT="/home/site/wwwroot"
cd "$APP_ROOT"

echo "Instagram scheduler starting"
echo "Application path: $APP_ROOT"
echo "Python executable: $(command -v python)"

python -c "import fastapi, sqlalchemy; print('Python dependencies verified')"

exec python -m app.scheduler.worker
