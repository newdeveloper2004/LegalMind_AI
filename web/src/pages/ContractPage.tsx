import { useState } from 'react'

type RiskLevel = 'Critical' | 'Warning' | 'Safe'

interface ClauseItem {
  id: number
  title: string
  clauseType: string
  page: number
  risk: RiskLevel
  generativeVerdict: RiskLevel
  legalBertVerdict: RiskLevel
  text: string
  explanation: string
  statuteRef: string
  saferAlternative?: string
}

interface SampleContract {
  id: string
  fileName: string
  title: string
  subtitle: string
  overallRisk: number
  clauses: ClauseItem[]
}

const SAMPLES: SampleContract[] = [
  {
    id: 'supply',
    fileName: 'Supply_Agreement_Lahore.pdf',
    title: 'Commercial Supply Agreement',
    subtitle: 'ABC Traders & XYZ Builders · 24 pages',
    overallRisk: 67,
    clauses: [
      {
        id: 1,
        title: 'Indemnity',
        clauseType: 'Uncapped Liability',
        page: 4,
        risk: 'Critical',
        generativeVerdict: 'Critical',
        legalBertVerdict: 'Critical',
        text: '1. Indemnity. The Supplier shall indemnify and hold harmless the Company from any and all claims, losses, damages, and expenses arising out of this Agreement, without any monetary ceiling.',
        explanation:
          'Creates unlimited financial exposure for the Supplier. Under Sections 73–74 of the Contract Act 1872, damages should ordinarily be bounded to foreseeable direct loss.',
        statuteRef: 'Contract Act 1872 — Sections 73, 74 & 124 · Page 4',
        saferAlternative:
          'The Supplier’s aggregate liability shall be limited to direct, proven damages not exceeding 100% of total fees paid under this Agreement in the preceding 12 months.',
      },
      {
        id: 2,
        title: 'Non-Compete Restriction',
        clauseType: 'Restraint of Trade',
        page: 9,
        risk: 'Critical',
        generativeVerdict: 'Critical',
        legalBertVerdict: 'Warning',
        text: '2. Non-Compete. The Supplier agrees not to supply similar materials to any competing enterprise anywhere in Pakistan for five (5) years after termination.',
        explanation:
          'A 5-year nationwide restraint of trade is prima facie void under Section 27 of the Contract Act 1872. Flagged for human review due to dual-model disagreement (BR-3).',
        statuteRef: 'Contract Act 1872 — Section 27 · Page 9',
        saferAlternative:
          'During the term of this Agreement only, the Supplier shall not use the Company’s confidential specifications to solicit the Company’s named project clients.',
      },
      {
        id: 3,
        title: 'Termination Without Cause',
        clauseType: 'Termination For Convenience',
        page: 12,
        risk: 'Warning',
        generativeVerdict: 'Warning',
        legalBertVerdict: 'Warning',
        text: '3. Termination. Either party may terminate without cause upon 30 days’ written notice, without liability for undelivered purchase orders.',
        explanation:
          'Short 30-day termination window leaves procured inventory and work-in-progress uncompensated.',
        statuteRef: 'Contract Act 1872 — Section 39 · Page 12',
        saferAlternative:
          'Either party may terminate for convenience on 60 days’ written notice, provided all accepted purchase orders are paid in full.',
      },
      {
        id: 4,
        title: 'Limitation of Liability',
        clauseType: 'Cap On Liability',
        page: 15,
        risk: 'Warning',
        generativeVerdict: 'Warning',
        legalBertVerdict: 'Warning',
        text: '4. Limitation of Liability. In no event shall the Company be liable for any indirect, incidental, or consequential damages.',
        explanation:
          'One-sided protection that shields only the Company from consequential damages.',
        statuteRef: 'Contract Act 1872 — Section 73 · Page 15',
        saferAlternative:
          'In no event shall either party be liable to the other for any indirect, incidental, or consequential damages.',
      },
      {
        id: 5,
        title: 'Governing Law',
        clauseType: 'Governing Law',
        page: 21,
        risk: 'Safe',
        generativeVerdict: 'Safe',
        legalBertVerdict: 'Safe',
        text: '5. Governing Law. This Agreement shall be governed by the laws of Pakistan, with exclusive jurisdiction in the courts of Lahore.',
        explanation:
          'Clear, standard governing law and territorial jurisdiction clause under Section 20 of CPC 1908.',
        statuteRef: 'CPC 1908 — Section 20 · Page 21',
      },
    ],
  },
  {
    id: 'employment',
    fileName: 'Employment_Contract_TechCo.docx',
    title: 'Employment Agreement',
    subtitle: 'PakTech Systems (Pvt.) Ltd. · 11 pages',
    overallRisk: 58,
    clauses: [
      {
        id: 1,
        title: 'Earned Salary Forfeiture',
        clauseType: 'Penalty / Wages',
        page: 3,
        risk: 'Critical',
        generativeVerdict: 'Critical',
        legalBertVerdict: 'Critical',
        text: '1. Forfeiture. If the Employee resigns before 24 months, all unpaid earned salary and leave encashment shall be forfeited.',
        explanation:
          'Withholding earned wages as a blanket penalty is unenforceable under Section 74 of the Contract Act 1872.',
        statuteRef: 'Contract Act 1872 — Section 74 · Page 3',
        saferAlternative:
          'Either party may terminate employment with 30 days’ written notice or basic salary in lieu thereof; all earned wages shall be paid in full.',
      },
      {
        id: 2,
        title: 'Broad IP Assignment',
        clauseType: 'IP Ownership',
        page: 6,
        risk: 'Warning',
        generativeVerdict: 'Warning',
        legalBertVerdict: 'Critical',
        text: '2. Intellectual Property. All software or works authored during employment—whether during or outside working hours—belong exclusively to the Company.',
        explanation:
          'Captures unrelated personal projects built outside work. Dual-model disagreement flagged for human review (BR-3).',
        statuteRef: 'Copyright Ordinance 1962 — Section 13 · Page 6',
        saferAlternative:
          'IP created within the scope of employment or using Company resources belongs to the Company; unrelated personal projects remain the Employee’s property.',
      },
      {
        id: 3,
        title: 'Probation Period',
        clauseType: 'Probation',
        page: 2,
        risk: 'Safe',
        generativeVerdict: 'Safe',
        legalBertVerdict: 'Safe',
        text: '3. Probation. The Employee shall serve a three-month probationary period followed by written confirmation.',
        explanation: 'Standard 3-month probation aligned with commercial employment practice.',
        statuteRef: 'Commercial Employment Standard · Page 2',
      },
    ],
  },
  {
    id: 'tenancy',
    fileName: 'Office_Lease_Islamabad.pdf',
    title: 'Office Lease Agreement',
    subtitle: 'Blue Area, Islamabad · 14 pages',
    overallRisk: 49,
    clauses: [
      {
        id: 1,
        title: 'Summary Eviction',
        clauseType: 'Termination / Eviction',
        page: 7,
        risk: 'Critical',
        generativeVerdict: 'Critical',
        legalBertVerdict: 'Critical',
        text: '1. Immediate Possession. If rent is delayed by 5 days, the Landlord may disconnect utilities and re-enter without court order.',
        explanation:
          'Self-help eviction and utility disconnection are unlawful; ejectment requires due process before the Rent Controller.',
        statuteRef: 'Transfer of Property Act 1882 — Section 106 · Page 7',
        saferAlternative:
          'If rent remains unpaid 15 days after written default notice, the Landlord may initiate ejectment proceedings under applicable rent law.',
      },
      {
        id: 2,
        title: 'Rent Escalation',
        clauseType: 'Price Escalation',
        page: 4,
        risk: 'Warning',
        generativeVerdict: 'Warning',
        legalBertVerdict: 'Warning',
        text: '2. Escalation. Monthly rent shall automatically increase by 20% every twelve months.',
        explanation: '20% annual increase is double the standard 10% commercial lease benchmark.',
        statuteRef: 'ICT Commercial Lease Standard · Page 4',
        saferAlternative: 'Monthly rent shall increase by 10% per annum upon mutual renewal.',
      },
      {
        id: 3,
        title: 'Security Deposit',
        clauseType: 'Security Deposit',
        page: 5,
        risk: 'Safe',
        generativeVerdict: 'Safe',
        legalBertVerdict: 'Safe',
        text: '3. Deposit. The PKR 600,000 refundable deposit shall be returned within 15 days of peaceful handover.',
        explanation: 'Clear refund timeline and fair deduction terms.',
        statuteRef: 'Contract Act 1872 — Section 74 · Page 5',
      },
    ],
  },
]

export default function ContractPage() {
  const [active, setActive] = useState<SampleContract>(SAMPLES[0])
  const [filter, setFilter] = useState<'All' | RiskLevel>('All')
  const [selectedId, setSelectedId] = useState<number>(1)
  const [copied, setCopied] = useState(false)

  function pickContract(c: SampleContract) {
    setActive(c)
    setFilter('All')
    setSelectedId(c.clauses[0]?.id ?? 1)
  }

  const visible = filter === 'All' ? active.clauses : active.clauses.filter((c) => c.risk === filter)
  const current = visible.find((c) => c.id === selectedId) ?? visible[0] ?? active.clauses[0]

  const counts = {
    Critical: active.clauses.filter((c) => c.risk === 'Critical').length,
    Warning: active.clauses.filter((c) => c.risk === 'Warning').length,
    Safe: active.clauses.filter((c) => c.risk === 'Safe').length,
  }
  const agree = current.generativeVerdict === current.legalBertVerdict

  function copyRewrite(text: string) {
    navigator.clipboard?.writeText(text).catch(() => {})
    setCopied(true)
    setTimeout(() => setCopied(false), 1600)
  }

  return (
    <div className="stack">
      <header className="page-head">
        <div>
          <h1>Contract Intelligence</h1>
          <p className="lead">Choose a sample contract to explore its saved risk assessments and suggested rewrites.</p>
        </div>
        <div className="pill-row no-print">
          <button className="btn sm" onClick={() => window.print()}>Export PDF</button>
        </div>
      </header>


      {/* Compact switcher + Risk filter bar */}
      <div className="toolbar no-print">
        <div className="pill-row">
          {SAMPLES.map((s) => (
            <button
              key={s.id}
              className={`pill-btn ${active.id === s.id ? 'active' : ''}`}
              onClick={() => pickContract(s)}
            >
              {s.title}
            </button>
          ))}
        </div>

        <div className="pill-row">
          <span className="risk-score-chip">Risk {active.overallRisk}%</span>
          <button className={`pill-btn ${filter === 'All' ? 'active' : ''}`} onClick={() => setFilter('All')}>
            All ({active.clauses.length})
          </button>
          <button className={`pill-btn risk-critical ${filter === 'Critical' ? 'active' : ''}`} onClick={() => setFilter('Critical')}>
            Critical ({counts.Critical})
          </button>
          <button className={`pill-btn risk-warning ${filter === 'Warning' ? 'active' : ''}`} onClick={() => setFilter('Warning')}>
            Warning ({counts.Warning})
          </button>
          <button className={`pill-btn risk-safe ${filter === 'Safe' ? 'active' : ''}`} onClick={() => setFilter('Safe')}>
            Safe ({counts.Safe})
          </button>
        </div>
      </div>

      {/* Clean Master-Detail Split */}
      <div className="contract-grid">
        <section className="card">
          <div className="card-head" style={{ marginBottom: 14 }}>
            <div>
              <strong style={{ fontSize: 15 }}>{active.fileName}</strong>
              <div className="muted small">{active.subtitle}</div>
            </div>
            <span className="status-tag muted">Preview UI</span>
          </div>

          <div className="doc-clauses">
            {visible.map((c) => (
              <button
                key={c.id}
                type="button"
                className={`doc-clause ${c.risk.toLowerCase()} ${current.id === c.id ? 'is-selected' : ''}`}
                onClick={() => setSelectedId(c.id)}
              >
                <div className="doc-clause-top">
                  <span className={`risk-pill ${c.risk.toLowerCase()}`}>{c.risk}</span>
                  <span className="muted small">Page {c.page}</span>
                </div>
                <p>{c.text}</p>
              </button>
            ))}
          </div>
        </section>

        <section className="card inspector">
          <div className="card-head">
            <div>
              <span className="label-cap">{current.clauseType} · Page {current.page}</span>
              <h3 style={{ margin: '4px 0 0' }}>{current.id}. {current.title}</h3>
            </div>
            <span className={`risk-pill ${current.risk.toLowerCase()}`}>{current.risk}</span>
          </div>

          <div className="verdict-grid">
            <div className="v-box">
              <span className="muted small">LLaMA 3 8B</span>
              <strong className={`t-${current.generativeVerdict.toLowerCase()}`}>{current.generativeVerdict}</strong>
            </div>
            <div className="v-box">
              <span className="muted small">LegalBERT</span>
              <strong className={`t-${current.legalBertVerdict.toLowerCase()}`}>{current.legalBertVerdict}</strong>
            </div>
            <div className="v-box">
              <span className="muted small">Cross-Check</span>
              <strong style={{ color: agree ? 'var(--ok)' : 'var(--warn)' }}>
                {agree ? 'Agree' : 'Review (BR-3)'}
              </strong>
            </div>
          </div>

          <div className="inspect-block">
            <span className="label-cap">Why it matters</span>
            <p>{current.explanation}</p>
            <div className="muted small">{current.statuteRef}</div>
          </div>

          {current.saferAlternative && (
            <div className="rewrite-box">
              <div className="card-head" style={{ marginBottom: 8 }}>
                <span className="label-cap" style={{ color: 'var(--gold)' }}>Safer Alternative (BR-2)</span>
                <button className="link-btn no-print" onClick={() => copyRewrite(current.saferAlternative!)}>
                  {copied ? 'Copied ✓' : 'Copy'}
                </button>
              </div>
              <p>{current.saferAlternative}</p>
            </div>
          )}

          <div className="footnote">
            <span>Legal information only — not professional legal advice (BR-4).</span>
          </div>
        </section>
      </div>
    </div>
  )
}
