import { useEffect, useState, type FormEvent } from 'react'

const apiPath = '/api/v1/judge-simulation'
const rulingSections = [
  ['findings_of_fact', 'Findings of fact'],
  ['applicable_law', 'Applicable law'],
  ['legal_reasoning', 'Legal reasoning'],
  ['verdict', 'Verdict'],
  ['remedy', 'Remedy'],
] as const

type Case = { facts: string; legal_area: string; jurisdiction: string; as_of_year?: number }
type Disposition = {
  current_request?: string
  scope: string
  verdict: string
  remedy: string
  remand_to: string
  deadline: string
  conditions?: string[]
  order_changes?: { order: string; change: string; preserved: string }[]
}
type Result = {
  simulation_id: string
  ruling: Record<(typeof rulingSections)[number][0], string> & { generated_by: string; cited_statutes: string[]; dispositions?: Disposition[] }
  precedents: { doc_id: string; case_name: string; court: string; citation: string; key_holding: string }[]
  statutes: { section_id: string; label: string; text: string; excerpt?: string; source_url?: string }[]
  citation_audit: { passed: boolean; found_citations: string[]; removed_citations: string[] }
  disclaimer: string
}

export default function LiveSimulation({ examples }: { examples: readonly (Case & { label: string })[] }) {
  const [form, setForm] = useState<Case>({ facts: '', legal_area: '', jurisdiction: '' })
  const [result, setResult] = useState<Result | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [backend, setBackend] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    fetch(`${apiPath}/health`, { signal: controller.signal })
      .then((response) => response.ok ? response.json() : null)
      .then((data) => setBackend(data?.llm_backend ?? ''))
      .catch(() => {})
    return () => controller.abort()
  }, [])

  async function simulate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy || form.facts.trim().length < 20) return
    setBusy(true)
    setError('')
    setResult(null)
    try {
      const response = await fetch(`${apiPath}/simulate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...form, facts: form.facts.trim() }),
        signal: AbortSignal.timeout(backend.startsWith('openai-compatible:') ? 240_000 : 90_000),
      })
      if (!response.headers.get('content-type')?.includes('application/json')) {
        throw new Error('Open the live presentation from the Judge Simulation server.')
      }
      const payload = await response.json()
      if (!response.ok) {
        throw new Error(typeof payload.detail === 'string' ? payload.detail : 'The API could not process this case.')
      }
      setResult(payload as Result)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The Judge Simulation API is unavailable.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <form className="demo-paper demo-live" onSubmit={simulate} aria-busy={busy}>
        <span className="demo-tag">
          Live API{backend === 'template' ? ' · Rule mode' : backend === 'openai-compatible:legalmind-step900' ? ' · Llama 3 8B · Step 900' : ''}
        </span>
        <h2>Simulate a case</h2>
        <p className="demo-note">Guided examples use checked reasoning and outcomes when the facts and statute match. Evidence check uses a missing-facts rule. Other live predictions can vary.</p>
        <div className="demo-example-buttons">
          {examples.map(({ label, ...example }) => (
            <button className="btn" key={label} type="button" disabled={busy} onClick={() => {
              setForm(example)
              setResult(null)
              setError('')
            }}>{label}</button>
          ))}
        </div>
        <label className="field">Case facts
          <textarea required minLength={20} rows={5} value={form.facts} disabled={busy}
            onChange={(event) => setForm({ ...form, facts: event.target.value })} />
        </label>
        <div className="demo-form-grid">
          <label className="field">Legal area
            <input type="text" value={form.legal_area} disabled={busy} onChange={(event) => setForm({ ...form, legal_area: event.target.value })} />
          </label>
          <label className="field">Jurisdiction
            <input type="text" value={form.jurisdiction} disabled={busy} onChange={(event) => setForm({ ...form, jurisdiction: event.target.value })} />
          </label>
          <label className="field">Case year (optional)
            <input type="number" min={1800} max={2100} value={form.as_of_year ?? ''} disabled={busy}
              onChange={(event) => setForm({ ...form, as_of_year: event.target.value ? Number(event.target.value) : undefined })} />
          </label>
        </div>
        <button type="submit" className="btn primary" disabled={busy || form.facts.trim().length < 20}>
          {busy ? 'Retrieving precedents and preparing ruling…' : 'Simulate ruling'}
        </button>
        {error && <p role="alert" className="demo-error">{error}</p>}
      </form>
      {result && (
        <section className="demo-paper demo-live" aria-live="polite">
          <div className="demo-paper-top">
            <h2>Simulated ruling</h2>
            <a href={`${apiPath}/simulations/${encodeURIComponent(result.simulation_id)}/pdf`}>Download PDF ↓</a>
          </div>
          <p className="demo-note">Generated by {result.ruling.generated_by}</p>
          {result.ruling.dispositions?.some((d) => d.current_request) && (
            <section>
              <h3>Requests before the court</h3>
              <ul>{result.ruling.dispositions.filter((d) => d.current_request).map((d, i) => (
                <li key={i}><strong>{d.scope}</strong> — {d.current_request}</li>
              ))}</ul>
            </section>
          )}
          {rulingSections.map(([key, heading]) => (
            <section key={key}>
              <h3>{heading}</h3>
              {key === 'remedy' && result.ruling.dispositions?.length ? (
                <ul className="demo-remedies">
                  {result.ruling.dispositions.map((decision, index) => (
                    <li key={`${decision.scope}-${index}`}>
                      <h4>{decision.scope}</h4>
                      <p><strong>Verdict</strong> {decision.verdict}</p>
                      <p className="demo-ruling-text">{decision.remedy}</p>
                      {decision.remand_to && <p><strong>Remand destination</strong> {decision.remand_to}</p>}
                      {decision.deadline && <p><strong>Deadline</strong> {decision.deadline}</p>}
                      {decision.order_changes?.map((change, i) => (
                        <div key={`${change.order}-${i}`}>
                          <p><strong>Order changed</strong> {change.order}</p>
                          <p><strong>Change</strong> {change.change}</p>
                          {change.preserved && <p><strong>Preserved</strong> {change.preserved}</p>}
                        </div>
                      ))}
                      {!!decision.conditions?.length && <ul>{decision.conditions.map((condition, i) => <li key={i}>{condition}</li>)}</ul>}
                    </li>
                  ))}
                </ul>
              ) : <p className="demo-ruling-text">{result.ruling[key]}</p>}
              {key === 'applicable_law' && result.statutes.filter((item) => result.ruling.cited_statutes.includes(item.section_id)).map((item) => (
                <details key={item.section_id}><summary>Read {item.label}</summary><p className="demo-ruling-text">{item.excerpt || item.text}</p></details>
              ))}
            </section>
          ))}
          {result.statutes.some((item) => !result.ruling.cited_statutes.includes(item.section_id)) && (
            <details>
              <summary>Other retrieved statutes</summary>
              {result.statutes.filter((item) => !result.ruling.cited_statutes.includes(item.section_id)).map((item) => (
                <section key={item.section_id}><h4>{item.label}</h4><p className="demo-ruling-text">{item.excerpt || item.text}</p></section>
              ))}
            </details>
          )}
          <details>
            <summary>Related judgments ({result.precedents.length})</summary>
            {result.precedents.length ? <ol>{result.precedents.map((item) => (
              <li key={item.doc_id}><h4>{item.case_name || item.doc_id}</h4><p>{item.court} · {item.citation || 'Citation unavailable'}</p><p>{item.key_holding}</p></li>
            ))}</ol> : <p>No related judgment passed the relevance check.</p>}
          </details>
          <details>
            <summary>Citation audit · {result.citation_audit.passed ? 'Passed' : 'Needs review'}</summary>
            <p>{result.citation_audit.found_citations.length} recognized references · {result.citation_audit.removed_citations.length} removed</p>
            {result.citation_audit.removed_citations.length > 0 && (
              <ul>{result.citation_audit.removed_citations.map((citation) => <li key={citation}>{citation}</li>)}</ul>
            )}
          </details>
          <p className="demo-note">{result.disclaimer}</p>
        </section>
      )}
    </>
  )
}
