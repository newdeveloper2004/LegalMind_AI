import { useEffect, useRef, useState } from 'react'
import { api, DOC_LABEL, streamRequest, type ChatResult } from '../api'
import Rich from '../components/Rich'

interface Turn {
  id: string
  question: string
  text: string            // streamed answer so far
  result?: ChatResult
  error?: string
  rating?: number
}

const EXAMPLES = [
  { topic: 'Tenancy', q: 'My landlord wants to evict me because I paid the rent late. Can he do that?' },
  { topic: 'Criminal law', q: 'Can bail be granted in a non-bailable offence?' },
  { topic: 'Family law', q: 'Can a wife get khula if her husband refuses to divorce her?' },
  { topic: 'Employment', q: 'What is the minimum wage an employer must pay a worker?' },
  { topic: 'Contracts', q: 'Is an agreement without consideration valid?' },
  { topic: 'Fundamental rights', q: 'What does the Constitution say about the right to a fair trial?' },
]

const newSession = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()))

export default function ChatPage({ onSource }: { onSource: (chunkId: string) => void }) {
  const [session, setSession] = useState(newSession)
  const [turns, setTurns] = useState<Turn[]>([])
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)
  const abortRef = useRef<AbortController | null>(null)

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [turns])

  const update = (id: string, patch: Partial<Turn> | ((t: Turn) => Partial<Turn>)) =>
    setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, ...(typeof patch === 'function' ? patch(t) : patch) } : t)))

  async function send(q: string) {
    q = q.trim()
    if (!q || busy) return
    const id = newSession()
    setTurns((ts) => [...ts, { id, question: q, text: '' }])
    setInput('')
    setBusy(true)
    const ctl = new AbortController()
    abortRef.current = ctl
    try {
      const res = await streamRequest<ChatResult>('/api/chat', { session_id: session, message: q },
        (piece) => update(id, (t) => ({ text: t.text + piece })), ctl.signal)
      update(id, { result: res, text: res.answer })
    } catch (e) {
      if ((e as Error).name !== 'AbortError') update(id, { error: String((e as Error).message ?? e) })
    } finally {
      setBusy(false)
      abortRef.current = null
    }
  }

  function newChat() {
    abortRef.current?.abort()
    api.resetChat(session).catch(() => {})
    setSession(newSession())
    setTurns([])
  }

  function rate(t: Turn, rating: number) {
    if (!t.result) return
    const r = t.rating === rating ? 0 : rating
    update(t.id, { rating: r })
    api.feedback(t.result.log_id, r).catch(() => {})
  }

  return (
    <>
      {turns.length === 0 ? (
        <section className="empty">
          <h1>Ask about Pakistani law</h1>
          <p>Answers come from Pakistani statutes, the Constitution and court judgments, with the sources shown.</p>
          <div className="examples">
            {EXAMPLES.map((e) => (
              <button key={e.q} className="example" onClick={() => send(e.q)}>
                <small>{e.topic}</small>{e.q}
              </button>
            ))}
          </div>
        </section>
      ) : (
        <div className="row" style={{ justifyContent: 'space-between', marginBottom: 12 }}>
          <span className="muted small">Follow-up questions use the earlier conversation.</span>
          <button className="btn" onClick={newChat}>＋ New conversation</button>
        </div>
      )}

      <div className="chat" aria-live="polite">
        {turns.map((t) => {
          const r = t.result
          const waiting = !r && !t.error && !t.text
          return (
            <div key={t.id} style={{ display: 'contents' }}>
              <div className="msg-user">{t.question}</div>
              <article className="msg-bot">
                {r && r.standalone_question !== t.question && (
                  <div className="understood">Understood as: “{r.standalone_question}”</div>
                )}
                {waiting && <div className="thinking"><span className="spinner" /> Searching the law and judgments…</div>}
                {t.error && <div className="banner danger">Something went wrong: {t.error}</div>}
                {t.text && <Rich text={t.text} streaming={!r} />}
                {r?.warnings.map((w) => <div key={w} className="banner warn" style={{ marginTop: 10 }}>⚠ {w}</div>)}

                {r && r.sources.length > 0 && (
                  <div className="sources">
                    <h4>Sources</h4>
                    {r.sources.map((s) => (
                      <button key={s.chunk_id} className="src" onClick={() => onSource(s.chunk_id)}>
                        <span className="src-n">[{s.n}]</span>
                        <span style={{ minWidth: 0 }}>
                          <div className="src-head">
                            {s.header}
                            {s.n_parts > 1 && <span className="muted small" style={{ fontWeight: 400 }}> · passage {s.part} of {s.n_parts}</span>}
                          </div>
                          {s.title && <div className="src-title">{s.title}</div>}
                        </span>
                        <span className={`badge ${s.doc_type}`}>{DOC_LABEL[s.doc_type]}</span>
                      </button>
                    ))}
                  </div>
                )}

                {r && (
                  <div className="msg-foot">
                    <span className="disclaimer">{r.disclaimer}</span>
                    <button className="icon-btn" aria-pressed={t.rating === 1} onClick={() => rate(t, 1)} title="Helpful">👍</button>
                    <button className="icon-btn" aria-pressed={t.rating === -1} onClick={() => rate(t, -1)} title="Not helpful">👎</button>
                    <span title={JSON.stringify(r.timings)}>{r.seconds}s</span>
                  </div>
                )}
              </article>
            </div>
          )
        })}
        <div ref={endRef} />
      </div>

      <div className="composer">
        <form className="composer-inner" onSubmit={(e) => { e.preventDefault(); send(input) }}>
          <textarea
            rows={1}
            value={input}
            placeholder="Ask a legal question, e.g. “Can my employer fire me without notice?”"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(input) } }}
            aria-label="Your question"
          />
          {busy
            ? <button type="button" className="btn" onClick={() => abortRef.current?.abort()}>Stop</button>
            : <button type="submit" className="btn primary" disabled={!input.trim()}>Ask</button>}
        </form>
        <div className="composer-note">Legal information, not legal advice. English questions only for now.</div>
      </div>
    </>
  )
}
