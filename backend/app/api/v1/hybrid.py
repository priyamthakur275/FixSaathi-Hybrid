"""Prepare/commit endpoints for hybrid (on-device + cloud) AI.

The browser runs the model through Firebase AI Logic. The server never calls a model: `prepare` builds the grounded prompt,
`commit` takes the model output as untrusted data and validates, cites, screens and stores it."""
import uuid
from typing import Any
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session
from ...core.exceptions import AppError, NotFound
from ...db.models import Conversation, User
from ...db.session import get_db
from ...dependencies import current_user
from ...schemas.repair import ChatResult, DiagnosisOut, MessageIn, MessageOut
from ...services import ai, safety
from ...services.access import get_owned_session
from ...services.sessions import add_message, ensure_open
from .serializers import step_out
from .sessions import PDF_REPLY, _prepare_user_message, wants_pdf

router = APIRouter(tags=['hybrid-ai'])


class Reported(BaseModel):
    """What the client says about the run. Used for labels and usage logs only, never for trust decisions."""
    model_label: str | None = Field(default=None, max_length=80)
    inference_source: str | None = Field(default=None, max_length=20)
    latency_ms: int | None = Field(default=None, ge=0, le=600_000)

    def meta(self) -> ai.Meta:
        return ai.Meta.of(self.model_label, self.latency_ms, self.inference_source)


class ChatPrepareOut(BaseModel):
    user_message: MessageOut
    assistant_message: MessageOut | None = None  # set when the server answered itself (PDF request): no model needed
    task: dict | None = None


class ChatCommitIn(Reported):
    user_message_id: uuid.UUID
    text: str = Field(max_length=12000)


class JsonCommitIn(Reported):
    output: dict[str, Any] | None = None
    error_code: str | None = Field(default=None, max_length=40)  # challenger only: client could not get an answer
    media_id: uuid.UUID | None = None
    media_ids: list[uuid.UUID] = Field(default_factory=list, max_length=6)


class PrepareIn(BaseModel):
    media_id: uuid.UUID | None = None
    media_ids: list[uuid.UUID] = Field(default_factory=list, max_length=6)


@router.post('/sessions/{session_id}/ai/chat/prepare', response_model=ChatPrepareOut)
async def chat_prepare(session_id: uuid.UUID, body: MessageIn, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    s, um = _prepare_user_message(db, u, session_id, body)
    if wants_pdf(body.text):
        am = add_message(db, s, 'assistant', PDF_REPLY, meta={'channel': body.channel, 'ai_generated': False, 'demo': False, 'action': 'pdf_report'})
        return ChatPrepareOut(user_message=MessageOut.model_validate(um), assistant_message=MessageOut.model_validate(am))
    task = await ai.prepare_chat(db, s, u, body.text, list((um.meta or {}).get('media_ids', [])), exclude_id=um.id, channel=body.channel)
    return ChatPrepareOut(user_message=MessageOut.model_validate(um), task=task)


@router.post('/sessions/{session_id}/ai/chat/commit', response_model=MessageOut)
async def chat_commit(session_id: uuid.UUID, body: ChatCommitIn, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    s = get_owned_session(db, u, session_id, lock=True); ensure_open(s)
    um = db.scalar(select(Conversation).where(Conversation.id == body.user_message_id, Conversation.session_id == s.id, Conversation.role == 'user'))
    if um is None:
        raise NotFound('Message not found.')
    am = await ai.commit_chat(db, s, u, um, body.text, body.meta())
    return MessageOut.model_validate(am)


@router.post('/sessions/{session_id}/ai/diagnosis/prepare')
async def diagnosis_prepare(session_id: uuid.UUID, body: PrepareIn, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    s = get_owned_session(db, u, session_id)
    return await ai.prepare_diagnose(db, s, body.media_ids or None)


@router.post('/sessions/{session_id}/ai/diagnosis/commit', response_model=DiagnosisOut)
async def diagnosis_commit(session_id: uuid.UUID, body: JsonCommitIn, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    s = get_owned_session(db, u, session_id, lock=True)
    if body.output is None:
        raise AppError('No model output supplied.', code='AI_OUTPUT_INVALID', status=422)
    return DiagnosisOut.model_validate(await ai.commit_diagnose(db, s, body.output, body.meta(), body.media_ids or None))


@router.post('/sessions/{session_id}/ai/challenger/prepare')
async def challenger_prepare(session_id: uuid.UUID, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    return await ai.prepare_challenger(db, get_owned_session(db, u, session_id))


@router.post('/sessions/{session_id}/ai/challenger/commit', response_model=DiagnosisOut)
async def challenger_commit(session_id: uuid.UUID, body: JsonCommitIn, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    s = get_owned_session(db, u, session_id, lock=True)
    return DiagnosisOut.model_validate(await ai.commit_challenger(db, s, body.output, body.meta(), body.error_code))


@router.post('/sessions/{session_id}/ai/steps/prepare')
async def steps_prepare(session_id: uuid.UUID, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    return await ai.prepare_steps(db, get_owned_session(db, u, session_id))


@router.post('/sessions/{session_id}/ai/steps/commit')
async def steps_commit(session_id: uuid.UUID, body: JsonCommitIn, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    s = get_owned_session(db, u, session_id, lock=True)
    if body.output is None:
        raise AppError('No model output supplied.', code='AI_OUTPUT_INVALID', status=422)
    steps = await ai.commit_steps(db, s, body.output, body.meta())
    unlocked = safety.current_state(db, s).unlocked
    return [step_out(x, unlocked) for x in steps]


@router.post('/sessions/{session_id}/ai/nameplate/prepare')
def nameplate_prepare(session_id: uuid.UUID, body: PrepareIn, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    if body.media_id is None:
        raise AppError('media_id is required.', code='VALIDATION_ERROR', status=422)
    return ai.prepare_nameplate(db, get_owned_session(db, u, session_id), body.media_id)


@router.post('/sessions/{session_id}/ai/nameplate/commit')
async def nameplate_commit(session_id: uuid.UUID, body: JsonCommitIn, u: User = Depends(current_user), db: Session = Depends(get_db, scope='function')):
    s = get_owned_session(db, u, session_id, lock=True)
    if body.output is None or body.media_id is None:
        raise AppError('media_id and model output are required.', code='AI_OUTPUT_INVALID', status=422)
    return await ai.commit_nameplate(db, s, body.media_id, body.output, body.meta())
