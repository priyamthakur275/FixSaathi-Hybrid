from fastapi import APIRouter
from . import auth, evaluation, hybrid, lookup, receipts, records, sessions, workflow

api = APIRouter(prefix='/api/v1')
for r in (auth.router, auth.users, sessions.router, workflow.router, records.router, receipts.router, hybrid.router, lookup.router, evaluation.router):
    api.include_router(r)
