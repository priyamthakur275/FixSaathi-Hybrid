# FixSaathi Hybrid

**An AI repair copilot for appliance technicians in India. The AI runs in the browser with Firebase AI Logic: on the device with Gemini Nano when it can, in the cloud with Gemini when it cannot. The server checks every answer and enforces the safety lock.**

Built for the #BuildHybridAI 2026 hackathon. Live app: **{LIVE_URL}** · Demo video: **{VIDEO_URL}** · [Architecture](docs/ARCHITECTURE.md) · [What was built during the hackathon](docs/BUILT_DURING_HACKATHON.md) · [License: MIT](LICENSE)

## The problem

Most AC, fridge and washing-machine repairs in India are done by independent technicians working alone in customers' homes, often with poor mobile data and no service manual. They diagnose by trial and error, which wastes parts and time, and they sometimes open appliances that are still live. A copilot that only works with a strong connection, or that sends every customer photo to a cloud model, does not fit that job.

## What it does

- **Hybrid AI.** Every model call goes through the Firebase AI Logic web SDK in hybrid mode. Chrome's on-device Gemini Nano answers when the device can run it; otherwise, or when the on-device answer is not usable, Gemini in the cloud answers. Each answer is labelled *On-device* or *Cloud*. The technician can choose Auto, On-device only, or Cloud only.
- **Grounded diagnosis.** The server retrieves repair records for the question (377 sourced records: manufacturer documentation, an error-code dataset, curated guidance) and puts them in the prompt. Any citation the model makes that was not retrieved is deleted. A fault with no supporting record is marked unverified.
- **Red-team Challenger.** After a diagnosis, a second pass argues against it using only the retrieved records. If it disagrees, repair steps stay hidden until the technician reviews the objections.
- **Safety lock the model cannot unlock.** Steps that need the power off are sent without their instructions until the technician records "switched off at the MCB" and "checked with my own tester". Chat replies are screened sentence by sentence on the server before anyone sees them. Microwave internals are always handed to authorised service. This holds in every AI mode, because the check runs on the server, after the model.
- **Photos.** A photo of a rating label or error display is read by the model (on-device when possible) to fill brand, model and error code.
- **Fault finder, report PDF, customer safety receipt, manager dashboard, English / Hindi / Kannada UI.**

## How the hybrid flow works

```
Browser                                   FixSaathi server (no model)
-------                                   ---------------------------
1. ask to prepare a task  ───────────────▶  retrieve records, wrap untrusted input,
                                            build the prompt
2. run the model  ◀──────────────────────  (returns system prompt + parts)
   Firebase AI Logic hybrid:
   Gemini Nano on-device, else Gemini cloud
   (every request carries an App Check token)
3. send the raw output back  ─────────────▶  validate against a schema, delete citations
                                            that were not retrieved, screen for unsafe
                                            instructions, apply the safety lock, store
4. show the checked answer  ◀─────────────  (+ which model wrote it)
```

If the on-device model returns something that is not valid JSON, or the server rejects it, the browser retries once in the cloud. Hindi and other languages Gemini Nano does not write well go to the cloud automatically in Auto mode. Raw model text is never shown: only what the server returns.

## Run it

Requirements: Python 3.12+, Node 22+, PostgreSQL 16, Chrome (desktop, version 139 or later) for the on-device model.

```bash
# 1. Firebase: create a project, add a web app, enable AI Logic (Gemini Developer API) and App Check.
# 2. Backend
cd backend && cp .env.example .env     # set SECRET_KEY and DATABASE_URL
pip install -r requirements.txt
alembic upgrade head && python scripts/ingest_knowledge.py
uvicorn app.main:app --port 8000
# 3. Frontend
cd frontend && cp .env.example .env    # paste the Firebase web config
npm ci && npm run dev                  # http://localhost:5173
```

On localhost the app uses an App Check debug token: open the browser console, copy the token it prints, and register it under Firebase console → App Check → Apps → Manage debug tokens.

To use the on-device model, open `chrome://flags/#prompt-api-for-gemini-nano-multimodal-input`, enable it, restart Chrome, then press **Download the on-device model** in the app (Chrome requires a click to start the download, about 2 GB, once).

Tests: `cd backend && pytest` (257 tests, real migrations on PostgreSQL, the browser's model replaced by a scripted stand-in) and `cd frontend && npm test` (98 tests).

## Tech

React 19, TypeScript, Vite, Tailwind · Firebase AI Logic (`firebase/ai`, hybrid inference) and Firebase App Check · FastAPI, SQLAlchemy 2, Alembic, PostgreSQL 16 (full-text retrieval, no embeddings).

## Licence and data

MIT. Repair records and their sources are listed in [docs/SOURCE_ATTRIBUTION.md](docs/SOURCE_ATTRIBUTION.md). FixSaathi is a reference aid. It does not replace a qualified electrician's judgement, and it never asks anyone to work on a live appliance.
