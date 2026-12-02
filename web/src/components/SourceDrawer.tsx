import { useEffect, useState } from 'react'
import { api, DOC_LABEL, type SourceDoc } from '../api'

// Side panel showing the full text of a source document; the retrieved passage is highlighted.
export default function SourceDrawer({ chunkId, onClose }: { chunkId: string; onClose: () => void }) {
  const [doc, setDoc] = useState<SourceDoc | null>(null)
  const [err, setErr] = useState('')

  useEffect(() => {
    setDoc(null)
    setErr('')
    api.source(chunkId).then(setDoc).catch((e) => setErr(String(e)))
  }, [chunkId])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  useEffect(() => {
    document.getElementById('hit')?.scrollIntoView({ block: 'center' })
  }, [doc])

  return (
    <div className="overlay" onClick={onClose}>
      <aside className="drawer" role="dialog" aria-modal="true" aria-label="Source document" onClick={(e) => e.stopPropagation()}>
        <div className="row" style={{ justifyContent: 'space-between' }}>
          {doc ? <span className={`badge ${doc.doc_type}`}>{DOC_LABEL[doc.doc_type]}</span> : <span />}
          <button className="btn ghost" onClick={onClose} aria-label="Close">✕ Close</button>
        </div>
        {err && <div className="banner danger">Could not load the source: {err}</div>}
        {!doc && !err && <div className="thinking"><span className="spinner" /> Loading…</div>}
        {doc && (
          <>
            <h3>{doc.header}</h3>
            {doc.title && <div className="muted">{doc.title}</div>}
            {doc.source_url && (
              <p className="small">
                <a href={doc.source_url} target="_blank" rel="noreferrer">Open the official source ↗</a>
              </p>
            )}
            <div className="doc-text">
              {doc.parts.map((p) => (
                <p key={p.chunk_id} id={p.chunk_id === chunkId ? 'hit' : undefined} className={p.chunk_id === chunkId ? 'hit' : ''}>
                  {p.text}
                </p>
              ))}
            </div>
            {doc.truncated && <p className="muted small">Long document: only the first part is shown. Use the official source for the rest.</p>}
          </>
        )}
      </aside>
    </div>
  )
}
