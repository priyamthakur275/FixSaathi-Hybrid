"""Business logic around the AI tasks. The server runs NO model.

Inference happens in the browser through Firebase AI Logic (on-device Gemini Nano with cloud fallback). For each task the server
does two things, and only these two:

  prepare_*  build the prompt: it retrieves the repair records, wraps untrusted text, and returns system + parts for the client to run.
  commit_*   take the model's raw output back as UNTRUSTED data: validate it against a schema, check every citation against the
             records that were actually retrieved, screen it with the safety lock, and only then store or return it.

Nothing the model wrote reaches the technician, or the database, without passing through commit_*.
"""
import base64, logging, re, time
from dataclasses import dataclass
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session
from ..agents import prompts
from ..agents.schemas import ChallengerOutput, DiagnosisOutput, GuidanceOutput, NameplateOut
from ..config import get_settings
from ..core.exceptions import AppError, Conflict, NotFound
from ..core.logging import log
from ..core.power_rules import MICROWAVE_ESCALATION, MICROWAVE_INTERNAL, step_needs_power_off
from ..datasets import normalize as _norm
from ..db.models import AIUsage, Conversation, DiagnosisResult, Media, RepairSession, RepairStep, User
from ..integrations.storage.local import get_storage
from . import knowledge_base as kb, safety
from .retrieval import record_title
from .sessions import add_message, ensure_open, transition

logger = logging.getLogger('ai')

SOURCES = ('on_device', 'cloud', 'unknown')


@dataclass
class Meta:
    """Where and how an answer was produced. Reported by the client; used for labels and usage logs, never for trust decisions."""
    model: str = 'unknown'
    latency_ms: int = 0
    source: str = 'unknown'  # on_device | cloud

    @classmethod
    def of(cls, model: str | None, latency_ms: int | None, source: str | None) -> 'Meta':
        return cls(model=(model or 'unknown')[:80], latency_ms=max(0, min(int(latency_ms or 0), 600_000)), source=source if source in SOURCES else 'unknown')


def record_usage(db: Session, s: RepairSession | None, op: str, meta: Meta | None, ok: bool = True, code: str | None = None) -> None:
    db.add(AIUsage(session_id=s.id if s else None, operation=op, model_identifier=(f'{meta.source}:{meta.model}' if meta else 'unknown')[:80],
                   latency_ms=meta.latency_ms if meta else 0, ok=ok, error_code=code))


# --------------------------------------------------------------------------- helpers

def _history(db: Session, s: RepairSession, limit: int = 16) -> str:
    rows = list(db.scalars(select(Conversation).where(Conversation.session_id == s.id).order_by(Conversation.created_at.desc()).limit(limit)))[::-1]
    return '\n'.join(f'{r.role}: {r.message}' for r in rows if r.message)


def _image_part(m: Media) -> dict:
    return {'type': 'image', 'mime': m.mime_type, 'data': base64.b64encode(get_storage().get(m.storage_key)).decode()}


def _images(db: Session, s: RepairSession, ids: list | None, limit: int = 3) -> list[dict]:
    """Photos only (never documents or generated pictures)."""
    q = select(Media).where(Media.session_id == s.id, Media.kind.in_(('capture', 'upload')), Media.mime_type.like('image/%'))
    if ids:
        q = q.where(Media.id.in_(ids))
    return [_image_part(m) for m in db.scalars(q.order_by(Media.created_at.desc()).limit(limit)).all()]


def _attachments(db: Session, s: RepairSession, ids: list) -> tuple[list[dict], str]:
    """Everything attached to this message as prompt parts. Photos go as images; documents go as their extracted text, wrapped as data
    (the on-device model reads text and JPEG/PNG only). Returns the parts and a short text for retrieval."""
    rows = db.scalars(select(Media).where(Media.session_id == s.id, Media.id.in_(ids), Media.kind != 'generated')).all()
    parts: list[dict] = []; search = []
    for m in rows:
        meta = m.meta or {}
        if m.mime_type.startswith('image/'):
            parts.append(_image_part(m)); continue
        name = meta.get('filename', 'document')
        text = meta.get('text') or ''
        search.append(text[:600])
        note = ' (truncated)' if meta.get('text_truncated') else ''
        parts.append({'type': 'text', 'text': prompts.wrap('document', f'File "{name}"{note}:\n{text[:6000] or "(no readable text in this file)"}')})
    return parts, ' '.join(search)


CITE = re.compile(r'\[([a-z]+:[^\]\n]{1,400})\]')


def _clean_citations(text: str, allowed: set[str]) -> tuple[str, list[str], list[str]]:
    """Keep citations to retrieved records; strip any id the model made up. A bracket listing several ids
    ('[a:1, b:2]') is checked id by id and rewritten as '[a:1] [b:2]'."""
    used, invented = [], []
    def sub(m):
        keep = []
        for rid in (x.strip() for x in re.split(r'[,;]|\s+and\s+', m.group(1)) if x.strip()):
            if rid in allowed:
                used.append(rid); keep.append(f'[{rid}]')
            else:
                invented.append(rid)
        return ' '.join(keep)
    out = CITE.sub(sub, text)
    out = re.sub(r'[ \t]+([.,;:!?)])', r'\1', out)  # no stray space where a removed citation was
    out = re.sub(r'[ \t]{2,}', ' ', out)
    return out.strip(), list(dict.fromkeys(used)), invented


def _turns_text(db: Session, s: RepairSession, exclude_id=None, limit: int = 12) -> str:
    """Earlier conversation as plain text. The on-device model is single-turn, so the thread travels inside the prompt."""
    q = select(Conversation).where(Conversation.session_id == s.id, Conversation.role.in_(('user', 'assistant')))
    if exclude_id is not None:
        q = q.where(Conversation.id != exclude_id)
    rows = list(db.scalars(q.order_by(Conversation.created_at.desc()).limit(limit)))[::-1]
    lines = []
    for r in rows:
        txt = (r.message or '').strip()
        if r.role == 'user' and (r.meta or {}).get('media_ids'):
            txt = f'{txt} [shared a photo]'.strip()
        if txt:
            lines.append(f"{'Technician' if r.role == 'user' else 'FixSaathi'}: {txt[:1200]}")
    return '\n'.join(lines)


def _recent_user_text(db: Session, s: RepairSession, exclude_id=None, n: int = 2) -> str:
    q = select(Conversation.message).where(Conversation.session_id == s.id, Conversation.role == 'user')
    if exclude_id is not None:
        q = q.where(Conversation.id != exclude_id)
    return ' '.join(m for m in db.scalars(q.order_by(Conversation.created_at.desc()).limit(n)) if m)


def _nameplate_search_parts(s: RepairSession) -> tuple[str | None, list[str] | None, str]:
    np = (s.appliance_details or {}).get('nameplate') or {}
    brand = _norm.brand(np.get('brand'))
    model = _norm.clean(np.get('model'))
    code = _norm.error_code(np.get('error_code'))
    extra = ' '.join(x for x in (brand, model, code) if x)
    return brand, ([code] if code else None), extra


async def _retrieve(db: Session, s: RepairSession, text: str, exclude_id=None, extra: str = '') -> dict:
    # Follow-ups ("what about the capacitor?") keep the original problem, nameplate details, and the last turns in the search.
    np_brand, np_codes, np_text = _nameplate_search_parts(s)
    q = ' '.join(dict.fromkeys(p for p in (s.issue_description, np_text, _recent_user_text(db, s, exclude_id), text, extra[:800]) if p)).strip()
    codes = list(dict.fromkeys((np_codes or []) + _norm.extract_codes(q))) or None
    return await kb.retrieve(db, q, category=s.appliance_type, brand=np_brand, error_codes=codes)


def fit(model_cls, raw):
    """Validate untrusted model JSON. Over-long strings and lists are trimmed to the schema's limits (a small on-device model rarely
    counts characters); anything else that does not match raises AI_OUTPUT_INVALID so the client can ask the cloud model instead."""
    if not isinstance(raw, dict):
        raise AppError('The model did not return a JSON object.', code='AI_OUTPUT_INVALID', status=422)
    for _ in range(40):
        try:
            return model_cls.model_validate(raw)
        except ValidationError as e:
            fixed = False
            for err in e.errors():
                t, loc, mx = err.get('type'), list(err.get('loc', ())), (err.get('ctx') or {}).get('max_length')
                if t not in ('string_too_long', 'too_long') or mx is None or not loc:
                    continue
                node = raw
                for k in loc[:-1]:
                    node = node[k]
                if node[loc[-1]] is not None:
                    node[loc[-1]] = node[loc[-1]][:mx]; fixed = True
            if not fixed:
                raise AppError('The model output did not match the expected format.', code='AI_OUTPUT_INVALID', status=422,
                               details={'fields': [str(x['loc'][-1]) for x in e.errors()][:6]}) from None
    raise AppError('The model output did not match the expected format.', code='AI_OUTPUT_INVALID', status=422)


def reply_language(db: Session, s: RepairSession, preferred: str) -> str:
    """The language the AI may answer in. Safety screening reads English, Hinglish and Hindi only, so while the power is
    locked (and always for microwaves) other languages are answered in English instead of being withheld whole."""
    from ..core.power_rules import SCREENED_LANGUAGES
    if preferred in SCREENED_LANGUAGES:
        return preferred
    if s.appliance_type == 'microwave_oven' or not safety.current_state(db, s).unlocked:
        return 'English (only for now: safety screening for ' + preferred + ' is not available, so use English until the technician records power isolation, even if they write in ' + preferred + ')'
    return preferred


def _task(task: str, system: str, parts: list[dict], *, json_shape: str | None = None, temperature: float | None = None, extra: dict | None = None) -> dict:
    """What the client sends to Firebase AI Logic. The system text is returned separately; the client puts it first in the prompt."""
    if json_shape:
        system = f'{system}\n\nReturn ONLY one JSON object, no Markdown fences, in exactly this shape (use null or [] when unknown):\n{json_shape}'
    return {'task': task, 'system': system, 'parts': parts, 'json': bool(json_shape), 'temperature': temperature, **(extra or {})}


# --------------------------------------------------------------------------- chat

PHOTO_REF = re.compile(r'\b(photo|image|picture|pic|pics|snap|this|that|these|those|mark|marks|see|seen|visible|look|looks|shown|colour|color|dikh\w*|tasveer|foto)\b', re.I)
PHOTO_FOLLOW_UPS = 2


def _photo_still_relevant(db: Session, s: RepairSession, text: str, exclude_id=None) -> bool:
    q = select(Conversation).where(Conversation.session_id == s.id, Conversation.role == 'user')
    if exclude_id is not None:
        q = q.where(Conversation.id != exclude_id)
    recent = list(db.scalars(q.order_by(Conversation.created_at.desc()).limit(PHOTO_FOLLOW_UPS)))
    if any((m.meta or {}).get('media_ids') for m in recent):
        return True
    return bool(PHOTO_REF.search(text or ''))


async def prepare_chat(db: Session, s: RepairSession, user: User, text: str, media_ids: list, exclude_id=None, channel: str = 'text') -> dict:
    attached, doc_text = _attachments(db, s, media_ids) if media_ids else ([], '')
    res = await _retrieve(db, s, text, exclude_id, doc_text)
    parts: list[dict] = []
    thread = _turns_text(db, s, exclude_id)
    if thread:
        parts.append({'type': 'text', 'text': 'Conversation so far (earlier turns):\n' + thread})
    parts += [{'type': 'text', 'text': prompts.wrap('knowledge', kb.context_block(res))},
              {'type': 'text', 'text': f'Appliance (from session): {s.appliance_type}'},
              {'type': 'text', 'text': prompts.wrap('technician_input', text or '(technician shared a file)')}]
    if media_ids:
        parts += attached
    elif _photo_still_relevant(db, s, text, exclude_id):
        earlier = _images(db, s, None, limit=1)
        if earlier:
            parts += [{'type': 'text', 'text': 'Most recent photo from earlier in this session, for reference:'}, *earlier]
    if channel == 'voice':
        parts.append({'type': 'text', 'text': prompts.VOICE_CHANNEL_NOTE})
    system = prompts.CHAT_SYSTEM.format(language=reply_language(db, s, user.preferred_language))
    return _task('chat', system, parts, extra={'allowed_ids': [h.record_id for h in res['hits']], 'coverage': res['coverage'], 'language': user.preferred_language})


async def commit_chat(db: Session, s: RepairSession, user: User, um: Conversation, reply: str, meta: Meta) -> Conversation:
    """The model's reply is untrusted text: citations are checked, then the safety screen decides what the technician may read."""
    reply = (reply or '').strip()
    if not reply:
        raise AppError('The model returned an empty reply.', code='AI_OUTPUT_INVALID', status=422)
    channel = (um.meta or {}).get('channel', 'text')
    media_ids = [m for m in (um.meta or {}).get('media_ids', [])]
    _, _, doc_text = (None, None, '')
    if media_ids:
        _, doc_text = _attachments(db, s, media_ids)
    res = await _retrieve(db, s, um.message or '', um.id, doc_text)
    allowed = {h.record_id for h in res['hits']}
    reply, used, invented = _clean_citations(reply, allowed)
    sc = safety.screen_text(db, s, user, reply, actor='chat', voice=channel == 'voice')  # enforced here, not left to the prompt
    sources = [h.citation() for h in res['hits'] if h.record_id in used]
    record_usage(db, s, 'chat', meta)
    return add_message(db, s, 'assistant', sc.text, meta={
        'channel': channel, 'model': meta.model, 'inference_source': meta.source, 'latency_ms': meta.latency_ms, 'ai_generated': True, 'demo': False,
        'sources': sources, 'knowledge_coverage': res['coverage'], 'removed_invalid_citations': len(invented),
        'safety_withheld': sc.withheld, 'safety_reason': sc.reason, 'microwave_escalated': sc.microwave_escalated})


# --------------------------------------------------------------------------- diagnosis

DIAGNOSIS_SHAPE = ('{"appliance_type":"ceiling_fan|split_ac|washing_machine|refrigerator|mcb_electrical|rooftop_solar|microwave_oven|water_purifier|unknown",'
                   '"problem_summary":"one sentence","possible_faults":[{"fault":"short name","explanation":"why","confidence":0.0,'
                   '"evidence":[{"source":"observed_in_image|technician_statement|ai_inference|unknown","detail":"..."}],'
                   '"status":"supported_by_records|possible_cause|unverified_hypothesis","record_ids":["only ids shown in <knowledge>"]}],'
                   '"recommended_checks":["..."],"follow_up_questions":["..."],"safety_requirements":["..."],"requires_escalation":false,'
                   '"confirmed_findings":["..."],"missing_information":["..."],"required_tools":["..."],"escalation_reason":null}')


async def prepare_diagnose(db: Session, s: RepairSession, media_ids: list | None = None) -> dict:
    ensure_open(s)
    note = prompts.APPLIANCE_NOTES.get(s.appliance_type, prompts.APPLIANCE_NOTES['unknown'])
    prev = db.scalars(select(DiagnosisResult).where(DiagnosisResult.session_id == s.id).order_by(DiagnosisResult.created_at.desc()).limit(1)).first()
    np_brand, np_codes, np_text = _nameplate_search_parts(s)
    q_diag = f'{s.issue_description} {np_text} {_history(db, s, 6)}'.strip()
    codes = list(dict.fromkeys((np_codes or []) + _norm.extract_codes(q_diag))) or None
    res = await kb.retrieve(db, q_diag, category=s.appliance_type, brand=np_brand, error_codes=codes)
    parts: list[dict] = [{'type': 'text', 'text': f'Appliance type: {s.appliance_type}. Notes: {note}'}, {'type': 'text', 'text': prompts.wrap('knowledge', kb.context_block(res))},
                         {'type': 'text', 'text': prompts.wrap('history', _history(db, s))},
                         {'type': 'text', 'text': prompts.wrap('technician_input', s.issue_description or '(no description yet)')}]
    if np_text:
        parts.append({'type': 'text', 'text': f'Saved nameplate/display details: {np_text}'})
    if prev:
        parts.append({'type': 'text', 'text': f'Previous diagnosis summary: {prev.problem_summary}'})
    imgs = _images(db, s, media_ids)
    parts += imgs or [{'type': 'text', 'text': 'No images supplied: do not use observed_in_image evidence.'}]
    return _task('diagnosis', prompts.DIAGNOSIS_SYSTEM, parts, json_shape=DIAGNOSIS_SHAPE, extra={'has_images': bool(imgs), 'coverage': res['coverage']})


async def commit_diagnose(db: Session, s: RepairSession, raw: dict, meta: Meta, media_ids: list | None = None) -> DiagnosisResult:
    ensure_open(s)
    out: DiagnosisOutput = fit(DiagnosisOutput, raw)
    # Retrieval is repeated here, on the server, so the client can never widen the set of records a model may cite.
    note_np = _nameplate_search_parts(s)
    q_diag = f'{s.issue_description} {note_np[2]} {_history(db, s, 6)}'.strip()
    codes = list(dict.fromkeys((note_np[1] or []) + _norm.extract_codes(q_diag))) or None
    res = await kb.retrieve(db, q_diag, category=s.appliance_type, brand=note_np[0], error_codes=codes)
    had_images = bool(_images(db, s, media_ids))
    if not had_images:  # never keep image evidence the model could not have seen
        for f in out.possible_faults:
            f.evidence = [ev for ev in f.evidence if ev.source != 'observed_in_image']
    allowed = {h.record_id for h in res['hits']}
    for f in out.possible_faults:  # citations are checked by the server, not trusted
        f.record_ids = [r for r in f.record_ids if r in allowed]
        if f.status == 'supported_by_records' and not f.record_ids:
            f.status = 'unverified_hypothesis'
        if res['coverage'] == 'none':
            f.status = 'unverified_hypothesis'
    if res['coverage'] == 'none':
        out.missing_information = (out.missing_information or []) + ['No matching repair record was found in the FixSaathi knowledge base.']
        if not out.follow_up_questions:
            out.follow_up_questions = ['What is the brand and model number on the rating label?']
    if res['error_codes_unknown']:
        out.missing_information.append(f"No record for error code(s) {', '.join(res['error_codes_unknown'])}. Check the model's manual or ask a senior technician.")
    out.possible_faults.sort(key=lambda f: -f.confidence)
    used = {r for f in out.possible_faults for r in f.record_ids}
    d = DiagnosisResult(session_id=s.id, problem_summary=out.problem_summary, faults=[f.model_dump() for f in out.possible_faults],
                        recommended_checks=out.recommended_checks, follow_up_questions=out.follow_up_questions, safety_requirements=out.safety_requirements,
                        requires_escalation=out.requires_escalation, confirmed_findings=out.confirmed_findings, missing_information=out.missing_information,
                        required_tools=out.required_tools, escalation_reason=out.escalation_reason if out.requires_escalation else None,
                        knowledge_coverage=res['coverage'], sources=[h.citation() for h in res['hits'] if h.record_id in used],
                        model_identifier=f'{meta.source}:{meta.model}'[:80], latency_ms=meta.latency_ms)
    if s.appliance_type == 'unknown' and out.appliance_type != 'unknown':
        s.appliance_type = out.appliance_type
    if s.status != 'diagnosing':
        transition(s, 'diagnosing')
    transition(s, 'active')
    db.add(d); record_usage(db, s, 'diagnosis', meta); db.flush()
    d.challenger = None
    d.challenger_checked_at = None
    return d


# --------------------------------------------------------------------------- challenger (second opinion)

CHALLENGER_SHAPE = ('{"agrees":true,"objections":[{"claim":"...","claim_hi":"Hindi (Devanagari)","why":"...","why_hi":"Hindi (Devanagari)","evidence_id":"record id from <knowledge> or technician_input"}],'
                    '"missed_checks":["..."],"safety_concerns":["..."],"revised_confidence":0.0}')


def _latest_diagnosis(db: Session, s: RepairSession) -> DiagnosisResult:
    d = db.scalars(select(DiagnosisResult).where(DiagnosisResult.session_id == s.id).order_by(DiagnosisResult.created_at.desc()).limit(1)).first()
    if not d:
        raise NotFound('No diagnosis found for this session.')
    return d


async def _challenger_res(db: Session, s: RepairSession) -> tuple[dict, str]:
    np_brand, np_codes, np_text = _nameplate_search_parts(s)
    q = f'{s.issue_description} {np_text} {_history(db, s, 6)}'.strip()
    codes = list(dict.fromkeys((np_codes or []) + _norm.extract_codes(q))) or None
    return await kb.retrieve(db, q, category=s.appliance_type, brand=np_brand, error_codes=codes), np_text


async def prepare_challenger(db: Session, s: RepairSession) -> dict:
    ensure_open(s)
    d = _latest_diagnosis(db, s)
    res, np_text = await _challenger_res(db, s)
    proposed = {
        'appliance_type': s.appliance_type, 'problem_summary': d.problem_summary,
        'possible_faults': [{'fault': f.get('fault'), 'confidence': f.get('confidence'), 'status': f.get('status'), 'record_ids': f.get('record_ids', [])} for f in (d.faults or [])[:4]],
        'recommended_checks': (d.recommended_checks or [])[:5], 'safety_requirements': (d.safety_requirements or [])[:5],
    }
    import json
    parts = [{'type': 'text', 'text': f'Appliance: {s.appliance_type}. Nameplate: {np_text or "none"}'},
             {'type': 'text', 'text': prompts.wrap('technician_input', s.issue_description or '(none)')},
             {'type': 'text', 'text': prompts.wrap('knowledge', kb.context_block(res))},
             {'type': 'text', 'text': prompts.wrap('proposed_diagnosis', json.dumps(proposed, ensure_ascii=False))}]
    return _task('challenger', prompts.CHALLENGER_SYSTEM, parts, json_shape=CHALLENGER_SHAPE, temperature=0.1)


async def commit_challenger(db: Session, s: RepairSession, raw: dict | None, meta: Meta, error_code: str | None = None) -> DiagnosisResult:
    """Adversarial second opinion on the stored diagnosis. Any failure fails open with status='unavailable' (it must never block a diagnosis)."""
    ensure_open(s)
    d = _latest_diagnosis(db, s)
    conf_before = round(float(d.faults[0]['confidence']), 3) if d.faults else None
    if raw is None:
        record_usage(db, s, 'challenger', None, ok=False, code=(error_code or 'CHALLENGER_UNAVAILABLE')[:40])
        d.challenger = {'status': 'unavailable', 'agrees': None, 'objections': [], 'missed_checks': [], 'safety_concerns': [], 'revised_confidence': None,
                        'confidence_before': conf_before, 'model_identifier': None, 'latency_ms': meta.latency_ms, 'error_code': (error_code or 'CHALLENGER_UNAVAILABLE')[:40]}
        d.challenger_checked_at = None
        db.flush()
        return d
    out: ChallengerOutput = fit(ChallengerOutput, raw)
    res, _ = await _challenger_res(db, s)
    allowed = {h.record_id for h in res['hits']}
    objections = []
    for o in out.objections:
        ev = o.evidence_id if (o.evidence_id in allowed or o.evidence_id == 'technician_input') else None
        objections.append({'claim': o.claim, 'claim_hi': o.claim_hi, 'why': o.why, 'why_hi': o.why_hi, 'evidence_id': ev})
    agrees = bool(out.agrees)
    if not agrees and not objections and not out.missed_checks and not out.safety_concerns:
        agrees = True  # never invent a disagreement without a concrete reason
    record_usage(db, s, 'challenger', meta)
    d.challenger = {'status': 'ok', 'agrees': agrees, 'objections': objections, 'missed_checks': list(out.missed_checks), 'safety_concerns': list(out.safety_concerns),
                    'revised_confidence': round(float(out.revised_confidence), 3), 'confidence_before': conf_before,
                    'model_identifier': f'{meta.source}:{meta.model}'[:80], 'latency_ms': meta.latency_ms, 'inference_source': meta.source}
    d.challenger_checked_at = None
    if d.challenger['safety_concerns']:
        d.safety_requirements = list(dict.fromkeys(list(d.safety_requirements or []) + list(d.challenger['safety_concerns'])))
        safety.force_relock(db, s, reason='CHALLENGER_SAFETY_CONCERN', details={'concerns': d.challenger['safety_concerns']})
    db.flush()
    return d


def acknowledge_challenger(db: Session, s: RepairSession) -> DiagnosisResult:
    from ..db.base import utcnow
    ensure_open(s)
    d = _latest_diagnosis(db, s)
    d.challenger_checked_at = utcnow()
    db.flush()
    return d


# --------------------------------------------------------------------------- repair steps

GUIDANCE_SHAPE = ('{"steps":[{"title":"short","instruction":"one clear instruction","kind":"observation|diagnostic_check|safe_action|power_sensitive|escalation","requires_power_off":false}],'
                  '"escalation_recommendation":null,"record_ids":["only ids shown in <knowledge>"]}')


async def _steps_context(db: Session, s: RepairSession) -> tuple[DiagnosisResult, dict, str]:
    d = _latest_diagnosis(db, s)
    top = d.faults[0]['fault'] if d.faults else d.problem_summary
    np_brand, np_codes, np_text = _nameplate_search_parts(s)
    q_steps = f'{s.issue_description} {np_text} {top}'.strip()
    codes = list(dict.fromkeys((np_codes or []) + _norm.extract_codes(q_steps))) or None
    return d, await kb.retrieve(db, q_steps, category=s.appliance_type, brand=np_brand, error_codes=codes), top


def _steps_gate(db: Session, s: RepairSession, d: DiagnosisResult) -> list[RepairStep]:
    existing = db.scalars(select(RepairStep).where(RepairStep.session_id == s.id)).all()
    if any(x.status == 'completed' for x in existing):
        raise Conflict('Steps already in progress. Steps that were done are kept and are not regenerated.', code='STEPS_IN_PROGRESS')
    if d.challenger and d.challenger.get('status') == 'ok' and d.challenger.get('agrees') is False and d.challenger_checked_at is None:
        raise Conflict('Review the Challenger objections and tap "I checked this" before generating repair steps.', code='CHALLENGER_CHECK_REQUIRED')
    return list(existing)


async def prepare_steps(db: Session, s: RepairSession) -> dict:
    ensure_open(s)
    try:
        d, res, top = await _steps_context(db, s)
    except NotFound:
        raise Conflict('Run a diagnosis before generating repair steps.', code='DIAGNOSIS_REQUIRED') from None
    _steps_gate(db, s, d)
    parts = [{'type': 'text', 'text': f'Appliance type: {s.appliance_type}'}, {'type': 'text', 'text': f'Most likely fault (model estimate): {top}'},
             {'type': 'text', 'text': prompts.wrap('knowledge', kb.context_block(res))},
             {'type': 'text', 'text': f'Safety requirements from diagnosis: {d.safety_requirements}'}, {'type': 'text', 'text': f'Escalation suggested: {d.requires_escalation}'}]
    return _task('guidance', prompts.GUIDANCE_SYSTEM, parts, json_shape=GUIDANCE_SHAPE)


async def commit_steps(db: Session, s: RepairSession, raw: dict, meta: Meta) -> list[RepairStep]:
    ensure_open(s)
    try:
        d, res, _ = await _steps_context(db, s)
    except NotFound:
        raise Conflict('Run a diagnosis before generating repair steps.', code='DIAGNOSIS_REQUIRED') from None
    existing = _steps_gate(db, s, d)
    out: GuidanceOutput = fit(GuidanceOutput, raw)
    for x in existing:
        db.delete(x)
    db.flush()
    cited = [r for r in out.record_ids if r in {h.record_id for h in res['hits']}]
    # The server re-checks power sensitivity; source steps from unverified records never relax it.
    handover: set[int] = set()
    if s.appliance_type == 'microwave_oven':  # enforced here, not left to the prompt
        for i, o in enumerate(out.steps):
            if MICROWAVE_INTERNAL.search(f'{o.title} {o.instruction}'):
                o.kind, o.requires_power_off, o.title, o.instruction = 'escalation', False, 'Hand over to authorised service', MICROWAVE_ESCALATION
                handover.add(i)  # describes no work, so it stays readable; the unsafe instruction it replaced is gone
    steps = [RepairStep(session_id=s.id, step_number=i + 1, title=o.title, instruction=o.instruction, kind=o.kind,
                        requires_power_off=i not in handover and (o.requires_power_off or o.kind == 'power_sensitive' or step_needs_power_off(f'{o.title} {o.instruction}')),
                        source_record_ids=cited)
             for i, o in enumerate(out.steps)]
    db.add_all(steps); record_usage(db, s, 'guidance', meta)
    transition(s, 'guidance_in_progress'); db.flush()
    return steps


# --------------------------------------------------------------------------- nameplate

NAMEPLATE_SHAPE = ('{"readable":true,"appliance_type":"ceiling_fan|split_ac|washing_machine|refrigerator|mcb_electrical|rooftop_solar|microwave_oven|water_purifier|null",'
                   '"brand":null,"model":null,"error_code":null,"serial_number":null,"raw_text":"text you can read","confidence":0.0,"notes":null}')
NAMEPLATE_ALLOWED_MIMES = frozenset({'image/jpeg', 'image/png', 'image/webp'})
NAMEPLATE_MAX_BYTES = 8 * 1024 * 1024


def _nameplate_media(db: Session, s: RepairSession, media_id) -> Media:
    ensure_open(s)
    m = db.get(Media, media_id)
    if not m or m.session_id != s.id or m.kind == 'generated':
        raise NotFound('Image not found in this session.')
    if not m.mime_type.startswith('image/'):
        raise AppError('Nameplate reading works on photos, not documents.', code='NOT_AN_IMAGE', status=400)
    if m.mime_type not in NAMEPLATE_ALLOWED_MIMES:
        raise AppError('Only JPEG, PNG or WebP images are accepted for nameplate reading.', code='UNSUPPORTED_MEDIA_TYPE', status=415)
    if (m.size_bytes or 0) > min(NAMEPLATE_MAX_BYTES, get_settings().max_upload_size_mb * 1024 * 1024):
        raise AppError('Image is larger than 8 MB. Upload a smaller photo.', code='UPLOAD_TOO_LARGE', status=413)
    return m


def prepare_nameplate(db: Session, s: RepairSession, media_id) -> dict:
    m = _nameplate_media(db, s, media_id)
    ask = (f'Session appliance (may be unknown): {s.appliance_type}. Read any clearly visible rating label (nameplate) or digital error display in this photo.')
    return _task('nameplate', prompts.NAMEPLATE_SYSTEM, [{'type': 'text', 'text': ask}, _image_part(m)], json_shape=NAMEPLATE_SHAPE, temperature=0.1)


async def _nameplate_retrieval(db: Session, s: RepairSession, np: dict) -> dict:
    brand = _norm.brand(np.get('brand'))
    model = _norm.clean(np.get('model'))
    code = _norm.error_code(np.get('error_code'))
    q = ' '.join(dict.fromkeys(p for p in (brand, model, code, _norm.clean(s.issue_description)) if p))
    cat = np.get('appliance_type')
    if not cat or cat == 'unknown':
        cat = None if s.appliance_type == 'unknown' else s.appliance_type
    if not q and not brand and not code:
        return {'coverage': 'none', 'error_codes_found': [], 'error_codes_unknown': [], 'hits': []}
    res = await kb.retrieve(db, q, category=cat, brand=brand, error_codes=[code] if code else None, k=5)
    hits = []
    for h in res['hits']:
        r = h.record
        hits.append({'record_id': h.record_id, 'title': record_title(r), 'appliance_type': r['appliance_category'], 'brand': r.get('appliance_brand'), 'model': r.get('appliance_model'),
                     'error_code': r.get('error_code'), 'symptoms': (r.get('reported_symptoms') or [])[:3], 'possible_faults': (r.get('possible_faults') or [])[:3],
                     'source_name': r['source_name'], 'verification_status': r['verification_status'], 'match': h.match, 'related_category': h.related})
    return {'coverage': res['coverage'], 'error_codes_found': res['error_codes_found'], 'error_codes_unknown': res['error_codes_unknown'], 'hits': hits}


async def commit_nameplate(db: Session, s: RepairSession, media_id, raw: dict, meta: Meta) -> dict:
    m = _nameplate_media(db, s, media_id)
    out: NameplateOut = fit(NameplateOut, raw)
    record_usage(db, s, 'nameplate', meta)
    log(logger, 'nameplate_read', session=str(s.id), media_id=str(m.id), mime=m.mime_type, readable=bool(out.readable), source=meta.source)
    extracted = {'media_id': str(m.id), 'readable': bool(out.readable), 'appliance_type': out.appliance_type, 'brand': _norm.brand(out.brand), 'model': _norm.clean(out.model),
                 'error_code': _norm.error_code(out.error_code), 'serial_number': _norm.clean(out.serial_number), 'raw_text': (out.raw_text or '').strip(),
                 'confidence': out.confidence, 'notes': _norm.clean(out.notes), 'verified_by_technician': False,
                 'source': 'on_device_vision' if meta.source == 'on_device' else 'cloud_vision', 'model_identifier': f'{meta.source}:{meta.model}'[:80]}
    s.appliance_details = {**(s.appliance_details or {}), 'nameplate': extracted}
    if s.appliance_type == 'unknown' and extracted['appliance_type']:
        s.appliance_type = extracted['appliance_type']
    ret = await _nameplate_retrieval(db, s, extracted)
    db.flush()
    return {'status': 'ok', 'ai_error': None, 'extracted': extracted, 'retrieval': ret}


async def update_nameplate(db: Session, s: RepairSession, patch) -> dict:
    ensure_open(s)
    existing = dict((s.appliance_details or {}).get('nameplate') or {})
    fset = getattr(patch, 'model_fields_set', set())
    app_val = (None if patch.appliance_type == 'unknown' else patch.appliance_type) if 'appliance_type' in fset else existing.get('appliance_type')
    updated = {
        'media_id': existing.get('media_id'), 'readable': True, 'appliance_type': app_val,
        'brand': _norm.brand(patch.brand) if 'brand' in fset else existing.get('brand'),
        'model': _norm.clean(patch.model) if 'model' in fset else existing.get('model'),
        'error_code': _norm.error_code(patch.error_code) if 'error_code' in fset else existing.get('error_code'),
        'serial_number': _norm.clean(patch.serial_number) if 'serial_number' in fset else existing.get('serial_number'),
        'raw_text': existing.get('raw_text') or '', 'confidence': existing.get('confidence', 1.0), 'notes': existing.get('notes'),
        'verified_by_technician': True, 'source': existing.get('source') or 'technician_manual', 'model_identifier': existing.get('model_identifier'),
    }
    s.appliance_details = {**(s.appliance_details or {}), 'nameplate': updated}
    if updated['appliance_type']:
        s.appliance_type = updated['appliance_type']
    ret = await _nameplate_retrieval(db, s, updated)
    db.flush()
    return {'status': 'ok', 'ai_error': None, 'extracted': updated, 'retrieval': ret}
