import re, uuid
from fastapi import APIRouter, Depends, File, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy import exists, func, or_, select
from sqlalchemy.orm import Session
from ...core.exceptions import AppError, NotFound
from ...db.base import utcnow
from ...db.models import Conversation, Media, RepairSession, User
from ...db.session import get_db
from ...dependencies import current_user
from ...integrations.storage.local import get_storage
from ...schemas.repair import AnswerFeedbackIn, MediaOut, MessageIn, MessageOut, Page, SessionCreate, SessionOut, SessionPatch
from ...services.access import get_owned_session, get_readable_session, session_scope
from ...services.sessions import TERMINAL, add_message, chat_title, create_session, ensure_open, retitle_from, transition
from .serializers import media_out, session_out

router = APIRouter(tags=['sessions'])

_PDF_ASK = r'(?:generate|create|make|prepare|export|download|give|send|share|want|need|get)'
_PDF_INTENT = [re.compile(r'\bpdf\b.{0,40}\b(?:banao|bana do|banado|chahiye|do)\b', re.I),
               re.compile(rf'\b{_PDF_ASK}\b.{{0,50}}\bpdf\b', re.I),
               re.compile(r'\b(?:generate|create|make|prepare)\b.{0,40}\breport\b', re.I),
               re.compile(r'\b(?:download|export|save|print)\b.{0,40}\b(?:report|diagnosis|summary|instructions|steps|this|chat|conversation)\b', re.I),
               re.compile(r'\b(?:report|summary)\b.{0,20}\b(?:banao|bana do|banado|chahiye)\b', re.I)]
PDF_REPLY = ('Your repair report for this conversation is ready. It is built only from what is recorded in this session: the reported problem, '
             'diagnosis, repair steps, safety statements and escalations. Use **Download PDF** below.')


def wants_pdf(text: str) -> bool:
    """True when the technician asks for a report or PDF of this conversation, e.g. 'Generate a repair report PDF' or 'Download this diagnosis'."""
    t = ' '.join(text.split())
    return 0 < len(t) <= 200 and any(p.search(t) for p in _PDF_INTENT)


@router.post('/sessions', response_model=SessionOut, status_code=201)
def create(body: SessionCreate, u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    return session_out(db, create_session(db, u, body.appliance_type, body.issue_description, body.title))


@router.get('/sessions', response_model=Page)
def list_sessions(status: str | None = None, appliance_type: str | None = None, limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
                  q: str | None = Query(None, max_length=120, description='Search titles, issue text and messages'),
                  mine: bool = Query(False, description="Only the caller's own conversations (chat history), not the team's"),
                  u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    """Conversations the technician deleted from their chat history are not listed; the records themselves are kept."""
    query = session_scope(u).where(RepairSession.hidden_at.is_(None))
    if mine:
        query = query.where(RepairSession.technician_id == u.id)
    if q and q.strip():
        like = '%' + re.sub(r'([%_\\])', r'\\\1', q.strip()) + '%'
        in_messages = exists().where(Conversation.session_id == RepairSession.id, Conversation.message.ilike(like, escape='\\'))
        query = query.where(or_(RepairSession.title.ilike(like, escape='\\'), RepairSession.issue_description.ilike(like, escape='\\'), in_messages))
    if status:
        query = query.where(RepairSession.status.in_(status.split(',')))
    if appliance_type:
        query = query.where(RepairSession.appliance_type == appliance_type)
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.scalars(query.order_by(RepairSession.created_at.desc()).limit(limit).offset(offset)).unique().all()
    return Page(items=[session_out(db, s) for s in rows], total=total or 0, limit=limit, offset=offset)


@router.get('/sessions/{session_id}', response_model=SessionOut)
def get_session(session_id: uuid.UUID, u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    return session_out(db, _open_chat(db, u, session_id))


def _open_chat(db: Session, u: User, session_id: uuid.UUID) -> RepairSession:
    """A deleted chat cannot be opened as a chat by anyone. Its work records (escalations, history, service reports) are kept."""
    s = get_readable_session(db, u, session_id)
    if s.hidden_at is not None:
        raise NotFound('Chat not found.')
    return s


@router.patch('/sessions/{session_id}', response_model=SessionOut)
def patch_session(session_id: uuid.UUID, body: SessionPatch, u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    s = get_owned_session(db, u, session_id, lock=True)
    data = body.model_dump(exclude_none=True)
    if set(data) != {'title'}:  # renaming a conversation is allowed after it is closed; nothing else is
        ensure_open(s)
    if 'title' in data:
        data['title'] = ' '.join(data['title'].split()) or s.title
        s.appliance_details = {**(s.appliance_details or {}), 'title_auto': False}
    if 'status' in data:
        transition(s, data.pop('status'))
    for k, v in data.items():
        setattr(s, k, v)
    db.flush()
    return session_out(db, s)


@router.delete('/sessions/{session_id}', status_code=204)
def delete_conversation(session_id: uuid.UUID, u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    """Removes the conversation from the technician's chat history. Nothing is erased: service reports, the safety log and
    manager analytics keep their records. An open session is cancelled so it does not stay 'active' forever."""
    s = get_owned_session(db, u, session_id, lock=True)
    if s.status not in TERMINAL:
        transition(s, 'cancelled')
    s.hidden_at = s.hidden_at or utcnow()
    return Response(status_code=204)


@router.get('/sessions/{session_id}/report.pdf')
def report_pdf(session_id: uuid.UUID, u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    """A PDF of what is recorded for this conversation. Power-sensitive step instructions stay hidden unless the safety statements are recorded."""
    from urllib.parse import quote
    from ...services.pdf_report import render_session_pdf
    s = get_readable_session(db, u, session_id)
    data = render_session_pdf(db, s, u)
    name = f'FixSaathi-{s.reference}-repair-report.pdf'
    return Response(data, media_type='application/pdf', headers={'Content-Disposition': f"attachment; filename*=UTF-8''{quote(name)}",
                                                                 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'})


@router.post('/sessions/{session_id}/cancel', response_model=SessionOut)
def cancel(session_id: uuid.UUID, u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    s = get_owned_session(db, u, session_id, lock=True); transition(s, 'cancelled')
    return session_out(db, s)


@router.get('/sessions/{session_id}/messages', response_model=Page)
def messages(session_id: uuid.UUID, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0), u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    s = _open_chat(db, u, session_id)
    q = select(Conversation).where(Conversation.session_id == s.id)
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = db.scalars(q.order_by(Conversation.created_at).limit(limit).offset(offset)).all()
    return Page(items=[MessageOut.model_validate(r) for r in rows], total=total or 0, limit=limit, offset=offset)


def _prepare_user_message(db: Session, u: User, session_id: uuid.UUID, body: MessageIn) -> tuple[RepairSession, Conversation]:
    s = get_owned_session(db, u, session_id); ensure_open(s)
    if not body.text.strip() and not body.media_ids:
        raise AppError('Message is empty.', code='EMPTY_MESSAGE')
    files = []
    if body.media_ids:
        rows = {m.id: m for m in db.scalars(select(Media).where(Media.id.in_(body.media_ids), Media.session_id == s.id, Media.kind != 'generated'))}
        if set(rows) != set(body.media_ids):
            raise NotFound('One or more files do not belong to this session.')
        files = [{'id': str(i), 'kind': 'document' if rows[i].kind == 'document' else 'image', 'mime': rows[i].mime_type, 'size': rows[i].size_bytes,
                  'name': (rows[i].meta or {}).get('filename'), 'pages': (rows[i].meta or {}).get('pages')} for i in dict.fromkeys(body.media_ids)]
    mtype = ('image' if all(f['kind'] == 'image' for f in files) else 'file') if files and not body.text.strip() else 'text'
    um = add_message(db, s, 'user', body.text.strip(), mtype, {'media_ids': [str(i) for i in dict.fromkeys(body.media_ids)], 'attachments': files, 'channel': body.channel})
    if not s.issue_description and body.text.strip():
        s.issue_description = body.text.strip()[:2000]
        if (s.appliance_details or {}).get('title_auto'):  # e.g. a photo-only first message: name the chat after the first description
            s.title = chat_title(s.issue_description, s.appliance_type)
    elif body.text.strip():
        retitle_from(s, body.text)
    return s, um


@router.put('/sessions/{session_id}/messages/{message_id}/feedback', response_model=MessageOut)
def answer_feedback(session_id: uuid.UUID, message_id: uuid.UUID, body: AnswerFeedbackIn, u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    """The technician marks one AI answer as helpful or not, with an optional note on what was wrong. Stored on the message
    itself, so it stays with the conversation; the manager dashboard counts it. Sending helpful=null removes the rating."""
    s = get_owned_session(db, u, session_id)
    m = db.scalar(select(Conversation).where(Conversation.id == message_id, Conversation.session_id == s.id, Conversation.role == 'assistant'))
    if m is None:
        raise NotFound('Message not found.')
    meta = dict(m.meta or {})
    if body.helpful is None:
        meta.pop('feedback', None)
    else:
        note = (body.comment or '').strip() or None
        meta['feedback'] = {'helpful': body.helpful, 'comment': note, 'at': utcnow().isoformat()}
    m.meta = meta
    db.flush()
    return MessageOut.model_validate(m)


@router.get('/voice/status')
def voice_status(u: User = Depends(current_user)):
    """Spoken replies use the browser's own voice. No server-side speech model runs in this build."""
    return {'preferred': 'device', 'strict': False}


async def _store_upload(db: Session, u: User, session_id: uuid.UUID, file: UploadFile, source: str, images_only: bool) -> MediaOut:
    from ...config import get_settings
    from ...integrations.storage.files import process_image, process_upload, safe_name
    from ...integrations.storage.local import InvalidUpload
    st = get_settings()
    s = get_owned_session(db, u, session_id); ensure_open(s)
    count = db.scalar(select(func.count()).select_from(Media).where(Media.session_id == s.id, Media.kind != 'generated')) or 0
    if count >= st.max_files_per_session:
        raise InvalidUpload(f'This session already has {count} files. Start a new session for more.', code='TOO_MANY_FILES', status=409)
    limit = max(st.max_upload_size_mb, st.max_document_size_mb) * 1024 * 1024
    data = await file.read(limit + 1)
    if images_only:
        p = process_image(data)
    else:
        p = process_upload(data, file.filename)
    if p.kind == 'image' and source == 'document':
        source = 'upload'
    kind = 'document' if p.kind == 'document' else source
    meta = dict(p.meta)
    if p.kind == 'image':
        meta.setdefault('filename', safe_name(file.filename, 'camera-photo.jpg' if source == 'capture' else 'photo'))
    key = get_storage().put(p.data, p.ext, f'sessions/{s.id}')
    m = Media(session_id=s.id, uploaded_by=u.id, kind=kind, storage_key=key, mime_type=p.mime, size_bytes=len(p.data), width=p.width, height=p.height, meta=meta)
    db.add(m); db.flush()
    return media_out(m)


@router.post('/sessions/{session_id}/images', response_model=MediaOut, status_code=201)
async def upload(session_id: uuid.UUID, file: UploadFile = File(...), source: str = Query('upload', pattern='^(upload|capture)$'),
                 u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    """Images only (kept for older clients). Photos are re-encoded without EXIF/GPS metadata."""
    return await _store_upload(db, u, session_id, file, source, images_only=True)


@router.post('/sessions/{session_id}/files', response_model=MediaOut, status_code=201)
async def upload_file(session_id: uuid.UUID, file: UploadFile = File(...), source: str = Query('upload', pattern='^(upload|capture)$'),
                      u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    """Images, PDFs, Word (.docx) and text files. Validated by content; see integrations/storage/files.py."""
    return await _store_upload(db, u, session_id, file, source, images_only=False)


@router.get('/sessions/{session_id}/images', response_model=list[MediaOut])
def list_images(session_id: uuid.UUID, u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    s = get_readable_session(db, u, session_id)
    return [media_out(m) for m in db.scalars(select(Media).where(Media.session_id == s.id).order_by(Media.created_at))]


@router.get('/media/{media_id}')
def get_media(media_id: uuid.UUID, u: User = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    m = db.get(Media, media_id)
    if not m:
        raise NotFound('File not found.')
    s = get_readable_session(db, u, m.session_id)  # authorisation through the owning session
    headers = {'Cache-Control': 'private, max-age=300', 'X-Content-Type-Options': 'nosniff'}
    if m.kind == 'document':
        from urllib.parse import quote
        name = (m.meta or {}).get('filename') or f'document.{m.storage_key.rsplit(".", 1)[-1]}'
        inline = m.mime_type in ('application/pdf', 'text/plain', 'text/csv', 'text/markdown')
        headers['Content-Disposition'] = f"{'inline' if inline else 'attachment'}; filename*=UTF-8''{quote(name)}"
        headers['Content-Security-Policy'] = "default-src 'none'; sandbox"  # nothing in a document can run scripts
    media_type = f'{m.mime_type}; charset=utf-8' if m.mime_type.startswith('text/') else m.mime_type
    data = get_storage().get(m.storage_key)
    return Response(data, media_type=media_type, headers=headers)


@router.get('/samples/nameplate')
def sample_nameplate():
    """Serves the bundled synthetic AC rating-label diagram so anyone can run live Vision without hunting for a photo."""
    from pathlib import Path
    for p in (
        Path(__file__).resolve().parents[4] / 'docs' / 'samples' / 'sample_nameplate.png',
        Path('/app/docs/samples/sample_nameplate.png'),
    ):
        if p.is_file():
            return Response(p.read_bytes(), media_type='image/png', headers={'Cache-Control': 'public, max-age=3600'})
    raise NotFound('Sample nameplate image not found.')
