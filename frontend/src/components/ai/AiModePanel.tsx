import { useCallback, useEffect, useState } from 'react'
import { Cloud, Cpu, Download, Loader2, ShieldCheck } from 'lucide-react'
import { aiConfigured, deviceState, getPreference, prepareDeviceModel, setPreference, type AiPreference, type DeviceState } from '../../services/ai'

const STATE_TEXT: Record<DeviceState, string> = {
  ready: 'Gemini Nano is ready on this device.',
  downloadable: 'Gemini Nano can be downloaded to this device (about 2 GB, once).',
  downloading: 'Gemini Nano is downloading…',
  unavailable: 'This device cannot run Gemini Nano. Answers come from the cloud.',
  unsupported: 'This browser has no on-device model. Use Chrome on a laptop or desktop. Answers come from the cloud.',
}

const CHOICES: { v: AiPreference; label: string; hint: string }[] = [
  { v: 'auto', label: 'Auto', hint: 'On this device when it can, cloud when it cannot.' },
  { v: 'device', label: 'On-device only', hint: 'Photos and questions are never sent to a model API. Needs the model downloaded.' },
  { v: 'cloud', label: 'Cloud only', hint: 'Gemini in the cloud for every answer.' },
]

/** Where the model runs. The on-device model downloads on a click, because Chrome requires a user gesture for it. */
export function AiModePanel({ compact = false }: { compact?: boolean }) {
  const [state, setState] = useState<DeviceState | null>(null)
  const [pref, setPref] = useState<AiPreference>(getPreference())
  const [progress, setProgress] = useState<number | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const refresh = useCallback(() => { void deviceState().then(setState) }, [])
  useEffect(refresh, [refresh])

  const choose = (v: AiPreference) => { setPreference(v); setPref(v) }
  const download = async () => {
    setErr(null); setProgress(0)
    try { setState(await prepareDeviceModel(f => setProgress(f))) }
    catch (e) { setErr((e as Error).message || 'The download did not finish. Try again.') }
    finally { setProgress(null); refresh() }
  }

  if (!aiConfigured()) return <p role="status" className="text-sm text-ink-2">The AI is not set up in this build.</p>
  const onDevice = state === 'ready'
  return (
    <div className="space-y-3 text-sm">
      <div className="flex items-start gap-2.5">
        {onDevice ? <Cpu size={18} className="mt-0.5 shrink-0 text-accent" aria-hidden /> : <Cloud size={18} className="mt-0.5 shrink-0 text-ink-2" aria-hidden />}
        <div>
          <p className="font-medium">{pref === 'cloud' ? 'Cloud Gemini' : onDevice ? 'On-device Gemini Nano' : 'Cloud Gemini'}{pref === 'auto' && onDevice ? ', with cloud as backup' : ''}</p>
          <p className="text-ink-2" aria-live="polite">{state ? STATE_TEXT[state] : 'Checking this device…'}</p>
        </div>
      </div>
      {(state === 'downloadable' || state === 'downloading') && (
        <button type="button" onClick={() => void download()} disabled={progress !== null} className="btn btn-sm">
          {progress !== null ? <Loader2 size={14} className="animate-spin" /> : <Download size={14} />}
          {progress !== null ? `Downloading ${Math.round(progress * 100)}%` : 'Download the on-device model'}
        </button>
      )}
      {err && <p role="alert" className="text-xs text-crit">{err}</p>}
      <div role="radiogroup" aria-label="Where the AI runs" className="flex flex-wrap gap-1.5">
        {CHOICES.map(c => (
          <button key={c.v} role="radio" aria-checked={pref === c.v} onClick={() => choose(c.v)} title={c.hint}
            className={`min-h-[40px] rounded-full border px-3.5 text-xs font-medium transition-colors ${pref === c.v ? 'border-accent/50 bg-accent/10 text-accent' : 'border-line text-ink-2 hover:bg-surface-2'}`}>{c.label}</button>
        ))}
      </div>
      {!compact && (
        <p className="flex items-start gap-2 text-xs text-ink-3"><ShieldCheck size={14} className="mt-0.5 shrink-0" aria-hidden />
          {CHOICES.find(c => c.v === pref)?.hint} The power-isolation safety lock is checked by the server in every mode, so a model can never unlock it.</p>
      )}
    </div>
  )
}

/** Small label under an answer: where it was produced. */
export function SourceBadge({ source }: { source?: string }) {
  if (source !== 'on_device' && source !== 'cloud') return null
  const dev = source === 'on_device'
  return (
    <span title={dev ? 'Written by Gemini Nano inside your browser' : 'Written by Gemini in the cloud'}
      className={`ml-1.5 inline-flex items-center gap-1 rounded-full border px-2 py-px text-[11.5px] font-medium ${dev ? 'border-accent/40 bg-accent/[0.07] text-accent' : 'border-line text-ink-3'}`}>
      {dev ? <Cpu size={11} aria-hidden /> : <Cloud size={11} aria-hidden />}{dev ? 'On-device' : 'Cloud'}
    </span>
  )
}
