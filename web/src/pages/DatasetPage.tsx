import { useState } from 'react'

type SubTab = 'breakdown' | 'eval' | 'samples'

interface BarItem {
  label: string
  value: number
  max: number
  note?: string
}

const COURTS: BarItem[] = [
  { label: 'Lahore High Court', value: 4335, max: 4500, note: '51%' },
  { label: 'Islamabad High Court', value: 2661, max: 4500, note: '31%' },
  { label: 'Supreme Court of Pakistan', value: 1391, max: 4500, note: '16%' },
  { label: 'Sindh High Court', value: 176, max: 4500, note: '2%' },
]

const TOP_ACTS: BarItem[] = [
  { label: 'Code of Civil Procedure 1908', value: 745, max: 750 },
  { label: 'Pakistan Penal Code 1860', value: 584, max: 750 },
  { label: 'Companies Act 2017', value: 515, max: 750 },
  { label: 'Code of Criminal Procedure 1898', value: 487, max: 750 },
  { label: 'Income Tax Ordinance 2001', value: 377, max: 750 },
]

const QA_TYPES: BarItem[] = [
  { label: 'Law Lookup (Script)', value: 6474, max: 6500, note: '39%' },
  { label: 'Citizen Advice (Qwen 14B)', value: 2554, max: 6500, note: '15%' },
  { label: 'Judicial Reasoning (Qwen 14B)', value: 2288, max: 6500, note: '14%' },
  { label: 'Laws Applied (Script)', value: 1500, max: 6500, note: '9%' },
  { label: 'Statute Explain (Qwen 14B)', value: 1491, max: 6500, note: '9%' },
  { label: 'Legal Issue (Verified)', value: 1298, max: 6500, note: '8%' },
  { label: 'Contract Analysis (Qwen 14B)', value: 966, max: 6500, note: '6%' },
]

const EVAL_ROWS = [
  { metric: 'Clause Type Accuracy', base: '4.0%', ft: '76.7%', gain: '+72.7%' },
  { metric: 'Clause Type Macro-F1', base: '2.6%', ft: '73.6%', gain: '+71.0%' },
  { metric: '5-Section Ruling Structure', base: '37.5%', ft: '100.0%', gain: '+62.5%' },
  { metric: 'Judge Verdict Accuracy', base: '0.0%', ft: '41.7%', gain: '+41.7%' },
  { metric: 'Legal Q&A Token-F1', base: '42.7%', ft: '64.5%', gain: '+21.8%' },
  { metric: 'Abstain Recall (Out-of-Scope)', base: '60.0%', ft: '95.0%', gain: '+35.0%' },
  { metric: 'Ungrounded Citations', base: 'Frequent', ft: '0.0%', gain: 'Grounded' },
]

const SAMPLES = [
  {
    type: 'Statute',
    id: 'ContractAct1872-s2',
    title: 'Contract Act 1872 — Section 2 (Interpretation)',
    text: '(g) An agreement not enforceable by law is said to be void.\n(h) An agreement enforceable by law is a contract.\n(i) An agreement enforceable at the option of one or more parties is a voidable contract.',
  },
  {
    type: 'Constitution',
    id: 'CONST-1973-A4',
    title: 'Constitution of Pakistan 1973 — Article 4',
    text: 'To enjoy the protection of law and to be treated in accordance with law is the inalienable right of every citizen, and no action detrimental to life, liberty, or property shall be taken except in accordance with law.',
  },
  {
    type: 'Judgment',
    id: 'LHC-2023-WP-4182',
    title: 'Lahore High Court — Service Dismissal (Art. 10A)',
    text: 'Holding: Dismissal from public service without a show-cause notice, charge sheet, or regular inquiry violates the mandatory guarantee of fair trial and due process under Article 10A.',
  },
  {
    type: 'Q&A Pair',
    id: 'QA-CITIZEN-04192',
    title: 'Citizen Advice · AI Judge Score 5/5',
    text: 'Q: Can I enforce a written promise to pay PKR 500,000 made without consideration?\nA: Under Section 25 of the Contract Act 1872, an agreement without consideration is void unless it meets narrow statutory exceptions (e.g. registered natural love and affection).',
  },
]

function Bars({ items }: { items: BarItem[] }) {
  return (
    <div className="bar-list">
      {items.map((it) => (
        <div key={it.label} className="bar-row">
          <div className="bar-head">
            <span>{it.label}</span>
            <span className="muted">
              <strong style={{ color: 'var(--text)' }}>{it.value.toLocaleString()}</strong>
              {it.note ? ` · ${it.note}` : ''}
            </span>
          </div>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${Math.max(4, Math.round((it.value / it.max) * 100))}%` }} />
          </div>
        </div>
      ))}
    </div>
  )
}

export default function DatasetPage() {
  const [sub, setSub] = useState<SubTab>('breakdown')

  return (
    <div className="stack">
      <header className="page-head">
        <div>
          <h1>PakLex Dataset</h1>
          <p className="lead">32.56M words of validated Pakistani judgments, statutes, Constitution, and Q&amp;A.</p>
        </div>
        <span className="status-tag ok">Collection Complete</span>
      </header>

      <div className="kpi-row">
        <div className="kpi-box"><strong>53,312</strong><span>Total Entries</span></div>
        <div className="kpi-box"><strong>8,563</strong><span>Court Judgments</span></div>
        <div className="kpi-box"><strong>27,845</strong><span>Statute Sections</span></div>
        <div className="kpi-box"><strong>16,571</strong><span>Validated Q&amp;A</span></div>
      </div>

      <div className="seg" role="tablist">
        <button className="seg-btn" aria-selected={sub === 'breakdown'} onClick={() => setSub('breakdown')}>Corpus Breakdown</button>
        <button className="seg-btn" aria-selected={sub === 'eval'} onClick={() => setSub('eval')}>LLaMA 3 Evaluation</button>
        <button className="seg-btn" aria-selected={sub === 'samples'} onClick={() => setSub('samples')}>Sample Records</button>
      </div>

      {sub === 'breakdown' && (
        <div className="grid-2">
          <section className="card">
            <h3>Judgments by Court</h3>
            <p className="card-sub">8,563 cleaned rulings (1960–2026)</p>
            <Bars items={COURTS} />
          </section>
          <section className="card">
            <h3>Top Statutes by Sections</h3>
            <p className="card-sub">975 Acts from Pakistan Code + 326 Constitution Articles</p>
            <Bars items={TOP_ACTS} />
          </section>
          <section className="card span-2">
            <h3>Q&amp;A Sub-Dataset (16,571 Pairs)</h3>
            <p className="card-sub">93% English · 7% Roman Urdu · Filtered by rule checks + Qwen2.5-14B AI judge (≥ 4/5)</p>
            <Bars items={QA_TYPES} />
          </section>
        </div>
      )}

      {sub === 'eval' && (
        <section className="card">
          <div className="card-head">
            <div>
              <h3>LLaMA 3 8B Fine-Tuned vs. Base</h3>
              <p className="card-sub">2-Phase QLoRA (CUAD + LEDGAR → PakLex) · 0.0% ungrounded citations</p>
            </div>
            <span className="status-tag gold">adapter_phase2</span>
          </div>
          <div className="table-wrap">
            <table className="clean-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Base Model</th>
                  <th>Fine-Tuned</th>
                  <th>Improvement</th>
                </tr>
              </thead>
              <tbody>
                {EVAL_ROWS.map((r) => (
                  <tr key={r.metric}>
                    <td>{r.metric}</td>
                    <td className="muted">{r.base}</td>
                    <td><strong>{r.ft}</strong></td>
                    <td><span className="status-tag ok">{r.gain}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {sub === 'samples' && (
        <div className="grid-2">
          {SAMPLES.map((s) => (
            <article key={s.id} className="card">
              <div className="card-head">
                <span className="status-tag muted">{s.type}</span>
                <code className="muted small">{s.id}</code>
              </div>
              <h4 style={{ margin: '8px 0 8px' }}>{s.title}</h4>
              <p className="sample-p">{s.text}</p>
            </article>
          ))}
        </div>
      )}
    </div>
  )
}
