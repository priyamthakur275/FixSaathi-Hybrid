# What was built during the hackathon (11 Nov to 30 Nov 2026)

## Existing code, disclosed

FixSaathi began as the author's earlier entry to another Google hackathon (Gemini 4 Sprints). That version called Gemini from its own server. It is a separate repository and is unchanged. This repository started from a copy of it. The following pre-existing parts are reused: the React UI shell and screens, the FastAPI/PostgreSQL backend structure (sessions, auth, reports, receipts, dashboard), the 377-record knowledge base and its ingestion, the safety-lock rules (`power_rules`, `safety`), the prompts and output schemas, and the translations.

## Built for this hackathon

- Removed every server-side model call. The server no longer holds a model key, calls no model API, and uses no embeddings.
- New hybrid layer in the browser (`frontend/src/services/ai.ts`): Firebase AI Logic hybrid inference (Gemini Nano on-device, Gemini cloud), App Check, JSON retry in the cloud, automatic cloud routing for languages the on-device model does not write well, and a user setting for Auto / On-device only / Cloud only.
- New prepare/commit API (`backend/app/api/v1/hybrid.py`, `services/ai.py`): the server builds the grounded prompt, then treats the model's output as untrusted: schema validation with trimming, citation deletion against the retrieved set, safety screening, the safety lock, persistence.
- On-device model download and status UI; per-answer On-device / Cloud labels.
- Removed features that needed server-side models: live voice relay, generated step images, component locator, scripted demo mode.
- New tests for the hybrid contract; the existing suite was ported to run against the real prepare/commit endpoints with a scripted stand-in for the browser's model.
