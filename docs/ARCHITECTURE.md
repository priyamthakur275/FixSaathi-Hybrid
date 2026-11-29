# Architecture

**AI in the browser through Firebase AI Logic. Trust on the server.**

| Layer | Does | Never does |
|---|---|---|
| Browser (`frontend/src/services/ai.ts`) | Runs the model: Gemini Nano on-device, else Gemini cloud, via the Firebase AI Logic hybrid SDK with App Check. Retries once in the cloud when the on-device output is unusable. | Show raw model text. Decide anything about safety. |
| Server (`backend/app/api/v1/hybrid.py`, `services/ai.py`) | Retrieves repair records, builds the prompt, validates the model's output, deletes citations that were not retrieved, screens text for unsafe instructions, enforces the power-isolation lock, stores results. | Call any model API or hold a model key. |

## Tasks

Each AI task has two endpoints under `/api/v1/sessions/{id}/ai/{task}`:

- `prepare` returns `{system, parts, json}`: the prompt with retrieved records and wrapped (untrusted) technician input.
- `commit` takes `{output | text, model_label, inference_source, latency_ms}`. The server re-runs retrieval itself, so the client cannot widen what a model may cite.

Tasks: `chat`, `diagnosis`, `challenger`, `steps`, `nameplate`.

## Why this split

An on-device model is private and works with poor connectivity, but it is small, so its output is treated as a suggestion. Safety does not depend on which model answered: the lock is applied after the model, on the server, in every mode. A malformed on-device answer costs one cloud retry, not a wrong instruction.

## Retrieval

PostgreSQL full-text search over 377 sourced records, ranked by error code, brand and model filters, then keyword rank. No embeddings; nothing leaves the server for retrieval. See `RAG_PIPELINE.md` for the dataset pipeline.
