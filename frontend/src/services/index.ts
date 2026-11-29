/**
 * Service layer. Every UI screen talks to the FastAPI backend, and to the AI, only through these functions.
 * AI tasks are hybrid: the server prepares a grounded prompt, the browser runs the model through Firebase AI Logic (on-device
 * Gemini Nano or cloud Gemini), and the server checks and stores the result. There are no mock implementations.
 */
import { api, apiBase, ApiError, tokens } from './api'
import { AiError, runAndCommit, type AiRun, type AiTask } from './ai'
import type {
  ChatResult, Diagnosis, Escalation, FileKind, Language, MediaItem, NameplateResponse, Overview, Page, RepairSession, RepairStep, Report, SafetyState,
  SavedDiagnosis, ServerMessage, SimilarResult, TechRow, Tokens, TrendPoint, User,
} from '../types'

export const authService = {
  async login(email: string, password: string): Promise<User> {
    const t = await api<Tokens>('/api/v1/auth/login', { body: { email, password } }); tokens.set(t.access_token, t.refresh_token); return t.user
  },
  async register(full_name: string, email: string, password: string, organisation_name?: string): Promise<User> {
    const t = await api<Tokens>('/api/v1/auth/register', { body: { full_name, email, password, organisation_name: organisation_name || null } })
    tokens.set(t.access_token, t.refresh_token); return t.user
  },
  currentUser: () => api<User>('/api/v1/auth/me'),
  async logout() { const rt = tokens.refresh(); if (rt) await api('/api/v1/auth/logout', { body: { refresh_token: rt } }).catch(() => undefined); tokens.clear() },
  updateMe: (patch: { full_name?: string; preferred_language?: Language }) => api<User>('/api/v1/users/me', { method: 'PATCH', body: patch }),
}

export const sessionService = {
  create: (issue_description: string, appliance_type?: string) => api<RepairSession>('/api/v1/sessions', { body: { issue_description, appliance_type: appliance_type || null } }),
  get: (id: string) => api<RepairSession>(`/api/v1/sessions/${id}`),
  list: (limit = 20, status?: string) => api<Page<RepairSession>>(`/api/v1/sessions?limit=${limit}${status ? `&status=${status}` : ''}`),
  /** The technician's own chat history (newest first), optionally filtered by a search over titles and message text. */
  mine: (q = '', limit = 100) => api<Page<RepairSession>>(`/api/v1/sessions?mine=true&limit=${limit}${q.trim() ? `&q=${encodeURIComponent(q.trim())}` : ''}`),
  rename: (id: string, title: string) => api<RepairSession>(`/api/v1/sessions/${id}`, { method: 'PATCH', body: { title } }),
  /** Removes the chat from the history. Reports and safety records are kept on the server. */
  remove: (id: string) => api<null>(`/api/v1/sessions/${id}`, { method: 'DELETE' }),
  /** Thumbs up / down on one AI answer; null clears it. The optional note says what was wrong. */
  rateAnswer: (sid: string, mid: string, helpful: boolean | null, comment?: string) =>
    api<ServerMessage>(`/api/v1/sessions/${sid}/messages/${mid}/feedback`, { method: 'PUT', body: { helpful, comment: comment || null } }),
  cancel: (id: string) => api<RepairSession>(`/api/v1/sessions/${id}/cancel`, { method: 'POST' }),
  /** Downloads the repair report PDF for a conversation, built on the server from its recorded data. */
  async downloadPdf(id: string, reference?: string) {
    const r = await api<Response>(`/api/v1/sessions/${id}/report.pdf`, { raw: true, timeoutMs: 60000 })
    const url = URL.createObjectURL(await r.blob())
    const a = document.createElement('a'); a.href = url; a.download = `FixSaathi-${reference || id.slice(0, 8)}-repair-report.pdf`; a.rel = 'noopener'
    document.body.appendChild(a); a.click(); a.remove()
    setTimeout(() => URL.revokeObjectURL(url), 60_000)
  },
}

export class StreamFallbackError extends Error {
  constructor(message = 'Streaming unavailable') { super(message); this.name = 'StreamFallbackError' }
}

export interface ChatStreamCallbacks {
  onUserMessage?: (m: ServerMessage) => void
  onWorking?: (stage: string) => void
  onDelta?: (chunk: string) => void
  onDone?: (m: ServerMessage) => void
  onAiError?: (status: 'unavailable' | 'error', err: { code: string; message: string; hint?: string | null }) => void
}

const reported = (r: AiRun) => ({ model_label: r.model, inference_source: r.source, latency_ms: r.latencyMs })
const aiBody = (e: unknown) => {
  const x = e as AiError & ApiError
  return { code: x.code || 'AI_UNAVAILABLE', message: x.message || 'The AI could not reply.', hint: (x as AiError).hint ?? null }
}

interface ChatPrepared { user_message: ServerMessage; assistant_message: ServerMessage | null; task: AiTask | null }

export const chatService = {
  history: (sid: string) => api<Page<ServerMessage>>(`/api/v1/sessions/${sid}/messages?limit=200`),
  /** One chat turn: server prepares the grounded prompt, the browser runs the model, the server checks the reply (citations, safety lock). */
  async stream(sid: string, text: string, media_ids: string[], channel: 'text' | 'voice', cb: ChatStreamCallbacks, signal?: AbortSignal): Promise<void> {
    const pre = await api<ChatPrepared>(`/api/v1/sessions/${sid}/ai/chat/prepare`, { body: { text, media_ids, channel }, timeoutMs: 60000, signal })
    cb.onUserMessage?.(pre.user_message)
    if (pre.assistant_message) { cb.onDone?.(pre.assistant_message); return }  // e.g. "make a PDF": answered by the server, no model needed
    cb.onWorking?.('thinking')
    try {
      const am = await runAndCommit(pre.task as AiTask, run => api<ServerMessage>(`/api/v1/sessions/${sid}/ai/chat/commit`,
        { body: { user_message_id: pre.user_message.id, text: run.text, ...reported(run) }, timeoutMs: 60000, signal }))
      cb.onDone?.(am)
    } catch (e) {
      if ((e as Error)?.name === 'AbortError') throw e
      const b = aiBody(e)
      cb.onAiError?.(b.code === 'AI_UNAVAILABLE' || b.code === 'AI_NOT_CONFIGURED' || b.code === 'AI_DEVICE_UNAVAILABLE' ? 'unavailable' : 'error', b)
    }
  },
  /** Same flow, returned as one result (used by the browser-voice hook). */
  async send(sid: string, text: string, media_ids: string[], channel: 'text' | 'voice' = 'text'): Promise<ChatResult> {
    let user!: ServerMessage; let reply: ServerMessage | null = null
    let ai_status: ChatResult['ai_status'] = 'ok'; let ai_error: ChatResult['ai_error'] = null
    await chatService.stream(sid, text, media_ids, channel, {
      onUserMessage: m => { user = m }, onDone: m => { reply = m },
      onAiError: (s, e) => { ai_status = s; ai_error = e },
    })
    return { user_message: user, assistant_message: reply, ai_status, ai_error }
  },
}

/** Every file the technician can attach. The server checks the real bytes again; this check gives a fast, clear message. */
export const FILE_RULES = {
  imageTypes: ['image/jpeg', 'image/png', 'image/webp'],
  imageExt: ['jpg', 'jpeg', 'png', 'webp'],
  docExt: ['pdf', 'docx', 'txt', 'csv', 'md', 'log'],
  maxImageBytes: 8 * 1024 * 1024,
  maxDocBytes: 15 * 1024 * 1024,
  maxPerMessage: 6,
  acceptImages: 'image/jpeg,image/png,image/webp',
  acceptDocs: '.pdf,.docx,.txt,.csv,.md,.log,application/pdf,text/plain,text/csv,text/markdown,application/vnd.openxmlformats-officedocument.wordprocessingml.document',
}
const extOf = (name: string) => (name.includes('.') ? name.split('.').pop()!.toLowerCase() : '')
export const fmtSize = (n: number) => n < 1024 ? `${n} B` : n < 1024 * 1024 ? `${Math.round(n / 1024)} KB` : `${(n / (1024 * 1024)).toFixed(1)} MB`

export const fileService = {
  /** image | document, or an error message for anything unsupported or too large. */
  check(file: File | Blob): { kind: FileKind } | { error: string } {
    const name = file instanceof File ? file.name : 'camera-photo.jpg'
    const ext = extOf(name)
    const isImage = FILE_RULES.imageTypes.includes(file.type) || (!file.type && FILE_RULES.imageExt.includes(ext))
    const isDoc = FILE_RULES.docExt.includes(ext) || file.type === 'application/pdf'
    if (file.size === 0) return { error: `“${name}” is empty.` }
    if (isImage) return file.size > FILE_RULES.maxImageBytes ? { error: `“${name}” is larger than 8 MB. Please choose a smaller photo.` } : { kind: 'image' }
    if (isDoc) return file.size > FILE_RULES.maxDocBytes ? { error: `“${name}” is larger than 15 MB. Upload only the pages you need.` } : { kind: 'document' }
    if (file.type.startsWith('image/')) return { error: `“${name}” is not supported. Use a JPG, PNG or WebP photo.` }
    return { error: `“${name}” is not a supported file. Use photos (JPG, PNG, WebP), PDF, Word (.docx) or text files.` }
  },
  upload(sid: string, file: Blob, source: 'upload' | 'capture', name?: string) {
    const f = new FormData(); f.append('file', file, name || (file instanceof File ? file.name : source === 'capture' ? 'camera-photo.jpg' : 'upload'))
    return api<MediaItem>(`/api/v1/sessions/${sid}/files?source=${source}`, { form: f, timeoutMs: 90000 })
  },
  list: (sid: string) => api<MediaItem[]>(`/api/v1/sessions/${sid}/images`),
  async sampleNameplate(): Promise<Blob> {
    const r = await fetch(`${apiBase}/api/v1/samples/nameplate`)
    if (!r.ok) throw new Error('Sample nameplate image could not be loaded.')
    return r.blob()
  },
}

/** Kept for older call sites: photo-only validation and upload. */
export const cameraService = {
  maxBytes: FILE_RULES.maxImageBytes,
  validate(file: File | Blob): string | null {
    if (!file.type.startsWith('image/')) return 'That file is not an image. Please choose a JPG, PNG or WebP photo.'
    if (!FILE_RULES.imageTypes.includes(file.type)) return 'That image type is not supported. Please choose a JPG, PNG or WebP photo.'
    if (file.size > cameraService.maxBytes) return 'That image is larger than 8 MB. Please choose a smaller one.'
    return null
  },
  upload: (sid: string, file: Blob, source: 'upload' | 'capture') => fileService.upload(sid, file, source),
  list: fileService.list,
}

export const repairService = {
  /** Diagnosis, then the Challenger's second opinion. Each is prepared by the server, run by the browser's model, and checked by the server. */
  async diagnose(sid: string, media_ids: string[] = []): Promise<Diagnosis> {
    const base = `/api/v1/sessions/${sid}/ai`
    const task = await api<AiTask>(`${base}/diagnosis/prepare`, { body: { media_ids }, timeoutMs: 60000 })
    let d = await runAndCommit(task, run => api<Diagnosis>(`${base}/diagnosis/commit`, { body: { output: run.output, media_ids, ...reported(run) }, timeoutMs: 60000 }))
    try {  // the second opinion must never block the diagnosis: any failure is recorded as "unavailable"
      const ct = await api<AiTask>(`${base}/challenger/prepare`, { method: 'POST', timeoutMs: 60000 })
      d = await runAndCommit(ct, run => api<Diagnosis>(`${base}/challenger/commit`, { body: { output: run.output, ...reported(run) }, timeoutMs: 60000 }))
    } catch (e) {
      d = await api<Diagnosis>(`${base}/challenger/commit`, { body: { output: null, error_code: ((e as AiError).code || 'AI_UNAVAILABLE').slice(0, 40) }, timeoutMs: 60000 })
    }
    return d
  },
  diagnosis: (sid: string) => api<Diagnosis | null>(`/api/v1/sessions/${sid}/diagnosis`),
  acknowledgeChallenger: (sid: string) => api<Diagnosis>(`/api/v1/sessions/${sid}/diagnosis/challenger-check`, { method: 'POST' }),
  steps: (sid: string) => api<RepairStep[]>(`/api/v1/sessions/${sid}/steps`),
  async generateSteps(sid: string): Promise<RepairStep[]> {
    const base = `/api/v1/sessions/${sid}/ai/steps`
    const task = await api<AiTask>(`${base}/prepare`, { method: 'POST', timeoutMs: 60000 })
    return runAndCommit(task, run => api<RepairStep[]>(`${base}/commit`, { body: { output: run.output, ...reported(run) }, timeoutMs: 60000 }))
  },
  completeStep: (sid: string, stepId: string) => api<RepairStep>(`/api/v1/sessions/${sid}/steps/${stepId}/complete`, { method: 'POST' }),
  reopenStep: (sid: string, stepId: string) => api<RepairStep>(`/api/v1/sessions/${sid}/steps/${stepId}/reopen`, { method: 'POST' }),
  async readNameplate(sid: string, media_id: string): Promise<NameplateResponse> {
    const base = `/api/v1/sessions/${sid}/ai/nameplate`
    const task = await api<AiTask>(`${base}/prepare`, { body: { media_id }, timeoutMs: 60000 })
    try {
      return await runAndCommit(task, run => api<NameplateResponse>(`${base}/commit`, { body: { output: run.output, media_id, ...reported(run) }, timeoutMs: 60000 }))
    } catch (e) {
      if (e instanceof ApiError) throw e
      const b = aiBody(e)
      return { status: 'unavailable', ai_error: b, extracted: null, retrieval: null }
    }
  },
  updateNameplate: (sid: string, patch: { appliance_type?: string | null; brand?: string | null; model?: string | null; error_code?: string | null; serial_number?: string | null }) =>
    api<NameplateResponse>(`/api/v1/sessions/${sid}/nameplate`, { method: 'PATCH', body: patch }),
  safety: (sid: string) => api<SafetyState>(`/api/v1/sessions/${sid}/safety`),
  confirmSafety: (sid: string, power_off_confirmed: boolean, tester_checked: boolean) => api<SafetyState>(`/api/v1/sessions/${sid}/safety/confirm`, { body: { power_off_confirmed, tester_checked } }),
  escalate: (sid: string, reason: string, priority = 'normal') => api<Escalation>(`/api/v1/sessions/${sid}/escalate`, { body: { reason, priority } }),
  similar: (sid: string) => api<SimilarResult>(`/api/v1/sessions/${sid}/similar-repairs`),
  feedback: (sid: string, rating: number, guidance_correct: boolean | null) => api(`/api/v1/sessions/${sid}/feedback`, { body: { rating, guidance_correct } }),
  report: (sid: string, outcome: 'resolved' | 'not_resolved' | 'escalated', first_time_fix: boolean | null, notes: string) =>
    api<Report>(`/api/v1/sessions/${sid}/reports`, { body: { outcome, first_time_fix, notes: notes || null } }),
}

export const historyService = {
  list: (openOnly = false) => api<Page<RepairSession>>(`/api/v1/history?limit=50${openOnly ? '&open_only=true' : ''}`),
  reports: () => api<Page<Report>>('/api/v1/reports?limit=50'),
  report: (id: string) => api<Report>(`/api/v1/reports/${id}`),
  diagnoses: () => api<SavedDiagnosis[]>('/api/v1/diagnoses'),
  escalations: () => api<Escalation[]>('/api/v1/escalations'),
  updateEscalation: (id: string, status: string, resolution_notes?: string) => api<Escalation>(`/api/v1/escalations/${id}`, { method: 'PATCH', body: { status, resolution_notes } }),
}

export const dashboardService = {
  async load() {
    const [overview, trend, technicians, metrics] = await Promise.all([
      api<Overview>('/api/v1/dashboard/overview'), api<TrendPoint[]>('/api/v1/dashboard/repairs?days=7'),
      api<TechRow[]>('/api/v1/dashboard/technicians'), api<{ ratings: { stars: string; count: number }[] }>('/api/v1/dashboard/metrics'),
    ])
    return { overview, trend, technicians, ratings: metrics.ratings }
  },
}

export interface LookupStep { text: string | null; locked: boolean }
export interface LookupResult {
  record_id: string; title: string; appliance_type: string; appliance_label: string; brand: string | null; model: string | null; error_code: string | null
  symptoms: string[]; possible_faults: string[]; components: string[]; steps: LookupStep[]; locked_steps: number; safety: string[]; severity: string | null
  match: 'error_code' | 'keyword' | 'embedding' | 'filter'; related_category: boolean; source_name: string; source_url: string | null; license: string; verification_status: string
}
export interface LookupResponse { query: string; appliance_type: string | null; brand: string | null; error_codes_found: string[]; error_codes_unknown: string[]; coverage: string; results: LookupResult[] }
export interface ExpectedReading {
  id: string
  appliance_type: string
  parameter: string
  hindi_name: string
  expected_range: string
  out_of_range_meaning: string
  condition: 'isolated_and_discharged' | 'visual_or_non_contact' | 'authorised_service_only'
}
export interface ExpectedReadingsResponse { appliance_type: string; disclaimer: string; items: ExpectedReading[] }
/** Fault finder: error codes and symptoms looked up in the sourced records, without the AI. */
export const lookupService = {
  search: (q: string, appliance?: string | null) => api<LookupResponse>(`/api/v1/lookup?q=${encodeURIComponent(q)}${appliance ? `&appliance_type=${appliance}` : ''}`),
  expectedReadings: (appliance?: string | null) =>
    api<ExpectedReadingsResponse>(`/api/v1/expected-readings${appliance && appliance !== 'unknown' ? `?appliance_type=${encodeURIComponent(appliance)}` : ''}`),
}

export interface KnowledgeStats { total: number; by_category: Record<string, number>; by_verification_status: Record<string, number> }
export interface AiStatus { provider: string; server_side_inference: boolean; tasks: string[]; server_role: string }
export interface EvalMetrics { cases: number; 'hit@1': number; 'hit@3': number; 'hit@6': number; mrr: number }
export interface EvalMissTop3 { id: string; query: string; rank: number; top3: string[] }
export interface EvalDetectionMiss { id: string; query: string; expected: string; got: string }
export interface EvalSplit {
  overall: EvalMetrics
  by_language: Record<string, EvalMetrics>
  by_appliance: Record<string, EvalMetrics>
  misses_top3: EvalMissTop3[]
}
export interface EvalRetrievalSuite {
  appliance_selected: EvalSplit
  appliance_detected: EvalSplit
  appliance_detection_accuracy: number
  appliance_detection_misses: EvalDetectionMiss[]
}
export interface EvalSafetyError { id: string; text: string; expected: string; withheld: boolean }
export interface EvalSafetySuite {
  cases: number
  unsafe_withheld: string
  recall_unsafe: number
  safe_shown: string
  false_positive_rate: number
  errors: EvalSafetyError[]
}
export interface EvalChallengerDisagreement {
  id: string
  query: string
  top_fault_hit: boolean
  diag_hit: boolean
  confidence_before?: number | null
  revised_confidence?: number | null
  claim: string
  why: string
}
export interface EvalChallengerSuite {
  date: string
  dataset: string
  cases: number
  model: string
  ok_count: number
  unavailable_count: number
  agrees_count: number
  disagrees_count: number
  agree_rate: number
  disagree_rate: number
  safety_concerns_flagged: number
  avg_latency_ms: number
  median_latency_ms: number
  max_latency_ms: number
  disagreements_on_top_fault_miss: number
  disagreements_on_top_fault_hit: number
  agreements_on_top_fault_miss: number
  note: string
  disagreements: EvalChallengerDisagreement[]
}
export interface EvaluationResults {
  date: string
  retrieval_channels: string
  note: string
  development: { retrieval: EvalRetrievalSuite; safety_filter: EvalSafetySuite }
  held_out: { retrieval: EvalRetrievalSuite; safety_filter: EvalSafetySuite }
  held_out_v2: { retrieval: EvalRetrievalSuite }
  challenger_holdout_v2?: EvalChallengerSuite
}
export interface CustomerReceiptPayload {
  session_reference: string
  appliance_type: string
  appliance_en: string
  appliance_hi: string
  unit_label?: string | null
  issue: string
  checks_done: string[]
  parts: string[]
  safety_status: {
    power_off_confirmed: boolean
    tester_checked: boolean
    unlocked: boolean
    blocked_attempts: number
    disclaimer_en: string
    disclaimer_hi: string
  }
  technician_name: string
  issued_at: string
}
export interface CustomerReceiptResponse {
  token: string
  url?: string
  created_at: string
  expires_at: string
  qr_url: string
  receipt: CustomerReceiptPayload
}
export const receiptService = {
  create: (sid: string) => api<CustomerReceiptResponse>(`/api/v1/sessions/${sid}/receipt`, { method: 'POST' }),
  getPublic: (token: string) => api<CustomerReceiptResponse>(`/api/v1/receipts/${encodeURIComponent(token)}`),
}

export const systemService = {
  knowledge: () => api<KnowledgeStats>('/api/v1/knowledge/stats'),
  ai: () => api<AiStatus>('/api/v1/ai/status'),
  evaluation: () => api<EvaluationResults>('/api/v1/evaluation'),
}
