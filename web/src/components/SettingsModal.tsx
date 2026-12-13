import { useEffect, useState } from 'react'
import { api } from '../api'

// Model-server settings: the URL and key printed by notebooks/legalmind_server_kaggle.ipynb.
export default function SettingsModal({ onClose, onSaved }: { onClose: () => void; onSaved: () => void }) {
  const [url, setUrl] = useState('')
  const [key, setKey] = useState('')
  const [keySet, setKeySet] = useState(false)
  const [busy, setBusy] = useState(false)
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null)

  useEffect(() => {
    api.getConfig().then((c) => { setUrl(c.url); setKeySet(c.key_set) }).catch(() => {})
  }, [])

  async function save() {
    setBusy(true)
    setMsg(null)
    try {
      const r = await api.putConfig(url, key)
      setMsg(r.model.online
        ? { ok: true, text: `Connected. Models: ${(r.model.models ?? []).join(', ')}` }
        : { ok: false, text: url ? `Saved, but the server did not answer (${r.model.error ?? 'offline'}).` : 'Cleared: the app now uses the offline mock.' })
      onSaved()
    } catch (e) {
      setMsg({ ok: false, text: String(e) })
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="modal-wrap" onClick={onClose}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="settings-title" onClick={(e) => e.stopPropagation()}>
        <h3 id="settings-title">Model server</h3>
        <p className="small muted" style={{ margin: 0 }}>
          Start <code>legalmind_server_kaggle.ipynb</code> on Kaggle (GPU T4 x2, Internet on), then paste the URL and key it prints.
          The link changes every time the server restarts.
        </p>
        <label className="field">
          Server URL
          <input type="text" placeholder="https://….trycloudflare.com/v1" value={url} onChange={(e) => setUrl(e.target.value)} />
        </label>
        <label className="field">
          API key {keySet && <span>(saved; leave empty to keep it)</span>}
          <input type="password" placeholder="lm-…" value={key} onChange={(e) => setKey(e.target.value)} autoComplete="off" />
        </label>
        {msg && <div className={`banner ${msg.ok ? 'info' : 'warn'}`}>{msg.text}</div>}
        <div className="row">
          <button className="btn ghost" onClick={onClose}>Close</button>
          <button className="btn primary" onClick={save} disabled={busy}>{busy ? 'Connecting…' : 'Save & connect'}</button>
        </div>
      </div>
    </div>
  )
}
