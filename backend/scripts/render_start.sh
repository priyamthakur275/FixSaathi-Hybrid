#!/bin/sh
# Render start command for the API (run from backend/). Safe to run on every start:
# - migrations only ever upgrade, and do nothing when the schema is current;
# - the 377 processed repair records are upserted by record_id (no duplicates, nothing deleted);
set -e
alembic upgrade head
python scripts/ingest_knowledge.py --if-present
# Optional, set in the Render Dashboard: promote one already-registered account to manager (the free plan has no shell).
if [ -n "$BOOTSTRAP_MANAGER_EMAIL" ]; then
  python scripts/create_user.py --email "$BOOTSTRAP_MANAGER_EMAIL" --role manager --if-exists || true
fi
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8080}" --proxy-headers --forwarded-allow-ips='*'
