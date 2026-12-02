import { useMemo, useRef, useState } from 'react'
import { api, streamRequest, type JudgeResult } from '../api'

const SECTIONS = ['Findings of fact', 'Applicable law', 'Reasoning', 'Verdict', 'Remedy']

const EXAMPLE = `The petitioner was employed as a Senior Clerk in the Education Department, Punjab, for fifteen years. On 12 March 2023 he was dismissed from service by the District Education Officer without any show-cause notice, charge sheet or inquiry, on the allegation that he had remained absent from duty for two months. The petitioner states that he was on medical leave, which had been applied for and was supported by a medical certificate. His departmental appeal was not decided within the statutory period. He has filed a constitutional petition under Article 199 of the Constitution seeking that the dismissal order be set aside as violating the principles of natural justice and Article 10A of the Constitution, and that he be reinstated with back benefits.`

export default function JudgePage({ onSource }: { onSource: (chunkId: string) => void }) {
  const [facts, setFacts] = useState('')
  const [vote, setVote] = useState(false)
  const [busy, setBusy] = useState(false)
  const [text, setText] = useState('')
  const [res, setRes] = useState<JudgeResult | null>(null)
  const [err, setErr] = useState('')
  const [rating, setRating] = useState(0)
  const abortRef = useRef<AbortController | null>(null)

  const words = useMemo(() => facts.trim().split(/\s+/).filter(Boolean).length, [facts])
  const countBad = words > 0 && (words < 80 || words > 600)

  async function run() {
    if (busy || words < 40) return
    setBusy(true); setText(''); setRes(null); setErr(''); setRating(0)
    const ctl = new AbortController()
    abortRef.current = ctl
    try {
      const r = await streamRequest<JudgeResult>('/api/judge', { facts, votes: vote ? 5 : 1 },
        (p) => setText((t) => t + p), ctl.signal)
      if (r.error) setErr(r.error)
      setRes(r)
    } catch (e) {
      if ((e as Error).name !== 'AbortError') setErr(String((e as Error).message ?? e))
    } finally {
      setBusy(false)
    }
  }

  function rate(v: number) {
    if (!res) return
    const r = rating === v ? 0 : v
    setRating(r)
    api.feedback(res.log_id, r).catch(() => {})
  }

  const done = res && !res.error
  const haveSections = done && SECTIONS.filter((s) => res!.sections[s]).length >= 3

  return (
    <div className="judge-grid">
      <section className="panel">
        <h2>Judge Simulation</h2>
        <p className="sub">
          Describe a case. LegalMind finds similar Pakistani judgments and the relevant law, then drafts a ruling in five parts:
          findings of fact, applicable law, reasoning, verdict and remedy.
        </p>
        <div className="banner warn" style={{ marginBottom: 12 }}>
          This is a study tool, not a court. The simulated verdict was right only about 42% of the time in testing.
        </div>
        <label className="field">
          Case facts
          <textarea rows={9} value={facts} onChange={(e) => setFacts(e.target.value)}
            placeholder="Who are the parties, what happened, which law is involved, and what is being asked of the court?" />
        </label>
        <div className="facts-meta">
          <span className={`count ${countBad ? 'bad' : ''}`}>{words} words {countBad && '(80–600 works best)'}</span>
          <label className="check" title="Writes 5 rulings and shows how often they agree on the verdict (5× slower)">
            <input type="checkbox" checked={vote} onChange={(e) => setVote(e.target.checked)} /> Estimate confidence (5 runs)
          </label>
          <span className="spacer" />
          <button className="btn ghost" onClick={() => setFacts(EXAMPLE)} disabled={busy}>Use an example case</button>
          {busy
            ? <button className="btn" onClick={() => abortRef.current?.abort()}>Stop</button>
            : <button className="btn primary" onClick={run} disabled={words < 40} title={words < 40 ? 'Write at least 40 words of case facts' : ''}>Simulate ruling</button>}
        </div>
      </section>

      {(busy || text || err || res) && (
        <section className="panel" aria-live="polite">
          {busy && !text && <div className="thinking"><span className="spinner" /> Finding precedents and the relevant law…</div>}
          {err && <div className="banner danger">{err}</div>}

          {done && (
            <div className="verdict-row">
              <span className="section-title">Simulated verdict</span>
              <span className="verdict">{res!.verdict && !['NONE', 'OTHER'].includes(res!.verdict) ? res!.verdict : 'Unclear'}</span>
              {res!.vote && (
                <span className="conf">
                  {Math.round(res!.vote.agreement * 100)}% of {res!.vote.n} runs agree
                  {res!.vote.verdict !== res!.verdict && ` (majority: ${res!.vote.verdict})`}
                </span>
              )}
            </div>
          )}
          {res?.warnings.map((w) => <div key={w} className="banner warn" style={{ marginBottom: 10 }}>⚠ {w}</div>)}

          {haveSections
            ? SECTIONS.filter((s) => res!.sections[s]).map((s) => (
                <div key={s} className="section-card"><h3>{s}</h3><p>{res!.sections[s]}</p></div>
              ))
            : text && <div className={`raw ${busy ? 'cursor' : ''}`}>{text}</div>}

          {done && (
            <>
              <div className="cols" style={{ marginTop: 18 }}>
                <div>
                  <div className="section-title">Law given to the model</div>
                  <div className="list">
                    {res!.law.length === 0 && <span className="muted small">No provision found.</span>}
                    {res!.law.map((l) => (
                      <button key={l.doc_id} className="item" onClick={() => onSource(`${l.doc_id}#1`)}>
                        <div className="meta"><strong>{l.header}</strong></div>
                        <div className="how">{l.how}</div>
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <div className="section-title">Similar past judgments</div>
                  <div className="list">
                    {res!.precedents.map((p, i) => (
                      <button key={p.doc_id} className="item" onClick={() => onSource(`${p.doc_id}#1`)}>
                        <div className="meta">
                          <strong>[P{i + 1}]</strong> {p.court}, {p.year}
                          {p.verdict && <span className="badge judgment">{p.verdict}</span>}
                        </div>
                        {p.title && <div className="small" style={{ fontWeight: 600 }}>{p.title}</div>}
                        <div className="held">{p.held}</div>
                      </button>
                    ))}
                  </div>
                </div>
              </div>
              <div className="msg-foot">
                <span className="disclaimer">{res!.disclaimer}</span>
                <button className="icon-btn" aria-pressed={rating === 1} onClick={() => rate(1)} title="Good ruling">👍</button>
                <button className="icon-btn" aria-pressed={rating === -1} onClick={() => rate(-1)} title="Poor ruling">👎</button>
                <span title={JSON.stringify(res!.timings)}>{res!.seconds}s</span>
              </div>
            </>
          )}
        </section>
      )}
    </div>
  )
}
