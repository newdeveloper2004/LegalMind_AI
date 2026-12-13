import { useEffect, useState } from 'react'
import LegalScene3D, { type SceneMode } from './components/LegalScene3D'
import LandingPage from './pages/LandingPage'
import ContractPage from './pages/ContractPage'
import DatasetPage from './pages/DatasetPage'
import LiveSimulation from './LiveSimulation'
import extra from './liveExamples.json'
import demo from './presentationData.json'
import contractPdf from './assets/sample-ruling-contract.pdf?inline'
import employmentPdf from './assets/sample-ruling-employment.pdf?inline'
import step900ContractPdf from './assets/step900-contract-ruling.pdf?inline'
import step900EmploymentPdf from './assets/step900-employment-ruling.pdf?inline'
import './referencePresentation.css'
import './presentation.css'

const modules = [
  { id: 'home', label: 'Overview', hash: '#' },
  { id: 'dataset', label: 'Dataset', hash: '#dataset' },
  { id: 'judge', label: 'Judge', hash: '#simulation' },
  { id: 'contract', label: 'Contracts', hash: '#contracts' },
] as const

type PresentationMode = Exclude<SceneMode, 'chat'>

const cases = [
  { id: 'contract', label: 'Unpaid construction materials', area: 'Contract Law', jurisdiction: 'Punjab', report: contractPdf, source: 'Rule mode' },
  { id: 'employment', label: 'Dismissal without notice', area: 'Employment Law', jurisdiction: 'Federal', report: employmentPdf, source: 'Rule mode' },
  { id: 'step900Contract', label: 'Guided · Unpaid invoice after title passed', area: 'Contract Law', jurisdiction: 'Punjab', report: step900ContractPdf, source: 'Llama 3 8B · Step 900' },
  { id: 'step900Employment', label: 'Guided · Termination during initial federal probation', area: 'Employment Law', jurisdiction: 'Federal', report: step900EmploymentPdf, source: 'Llama 3 8B · Step 900' },
] as const

const liveCases = cases.map((item) => ({
  label: item.label,
  facts: demo.simulations[item.id].facts,
  legal_area: item.area,
  jurisdiction: item.jurisdiction,
}))

const splitNames = ['train', 'val', 'test'] as const
const splitLabels = { train: 'Training', val: 'Validation', test: 'Test' }
const number = new Intl.NumberFormat('en-US')

function Simulation() {
  const [selected, select] = useState<(typeof cases)[number]['id']>('step900Contract')
  const item = cases.find((entry) => entry.id === selected)!
  const sample = demo.simulations[selected]
  return (
    <div className="demo-workspace">
      <aside aria-label="Sample cases">
        <h2>Sample cases</h2>
        {cases.map((entry) => (
          <button key={entry.id} aria-pressed={selected === entry.id} className="demo-choice" onClick={() => select(entry.id)}>
            {entry.label}<span aria-hidden="true">↗</span>
          </button>
        ))}
      </aside>
      <section className="demo-paper" key={selected}>
        <div className="demo-paper-top">
          <span className="demo-tag">Saved ruling · {item.source}</span>
          <a href={item.report} download={sample.pdf}>Download PDF ↓</a>
        </div>
        <h2>{item.label}</h2>
        <p className="demo-note">{item.area} · {item.jurisdiction}</p>
        <blockquote>{sample.facts}</blockquote>
        <h3>Simulated verdict</h3>
        <p>{sample.sections.find((section) => section.heading === 'Verdict')?.text}</p>
        <details>
          <summary>Full ruling and remedy</summary>
          {sample.sections.map((section) => <section key={section.heading}><h4>{section.heading}</h4><p>{section.text}</p></section>)}
        </details>
        <details>
          <summary>Precedents and citation audit</summary>
          {sample.precedents.length
            ? <ol>{sample.precedents.map((precedent) => <li key={precedent.title}><h4>{precedent.title}</h4><p>{precedent.holding}</p></li>)}</ol>
            : <p>No related judgments passed the relevance filter.</p>}
          <p className="demo-note">Saved report citation check — {sample.audit}</p>
        </details>
        <p className="demo-note">For educational demonstration.</p>
      </section>
    </div>
  )
}

function Dataset() {
  return (
    <div className="demo-data-grid">
      {demo.datasets.map((dataset) => {
        const total = splitNames.reduce((sum, split) => sum + dataset[split], 0)
        return (
          <section className="demo-paper demo-data-card" key={dataset.name}>
            <h2>{dataset.name}</h2>
            <div className="demo-total">{number.format(total)} <small>examples</small></div>
            <div className="demo-split-bar" aria-hidden="true">
              {splitNames.map((split) => <span key={split} className={`demo-${split}`} style={{ flexGrow: dataset[split] }} />)}
            </div>
            <dl>{splitNames.map((split) => (
              <div key={split}><dt><span className={`demo-${split}`} />{splitLabels[split]}</dt><dd>{number.format(dataset[split])}</dd></div>
            ))}</dl>
          </section>
        )
      })}
      <section className="demo-paper demo-process">
        <h2>Preparation workflow</h2>
        <p>Clean court judgments and statute sections, build task examples with their source text, review the targets, then export train, validation, and test JSONL files.</p>
        <a href="https://github.com/newdeveloper2004/LegalMind_AI/tree/Saad/scripts">Browse dataset preparation scripts ↗</a>
      </section>
    </div>
  )
}

export default function Presentation({ hash }: { hash: string }) {
  const tab = modules.find((module) => module.hash === hash)?.id ?? 'home'
  const offline = location.protocol === 'file:'
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try { return localStorage.getItem('lm-theme') === 'light' ? 'light' : 'dark' } catch { return 'dark' }
  })
  const [motion, setMotion] = useState(() => !matchMedia('(prefers-reduced-motion: reduce)').matches)

  useEffect(() => {
    try { localStorage.setItem('lm-theme', theme) } catch { /* Storage can be disabled. */ }
  }, [theme])

  useEffect(() => {
    const preference = matchMedia('(prefers-reduced-motion: reduce)')
    const change = () => setMotion(!preference.matches)
    preference.addEventListener('change', change)
    return () => preference.removeEventListener('change', change)
  }, [])

  useEffect(() => { window.scrollTo(0, 0) }, [tab])

  function navigate(target: PresentationMode) {
    location.hash = modules.find((module) => module.id === target)?.hash ?? '#'
  }

  return (
    <div className="legal-presentation" data-theme={theme}>
      <div className="app is-live">
        {motion && <LegalScene3D mode={tab} theme={theme} />}
        <header className="topbar no-print">
          <div className="topbar-inner">
            <a className="brand" href="#" aria-label="LegalMind overview">
              <svg viewBox="0 0 32 32" aria-hidden="true">
                <rect width="32" height="32" rx="8" fill="#18181b" stroke="rgba(212,175,55,0.45)" />
                <path d="M16 7v18M10 25h12M9 12h14M9 12l-2.5 6h5zM23 12l-2.5 6h5z" fill="none" stroke="#d4af37"
                  strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span>LegalMind</span>
            </a>
            <nav className="nav" aria-label="Presentation modules">
              {modules.map((module) => (
                <a className="nav-link" key={module.id} href={module.hash}
                  aria-current={module.id === tab ? 'page' : undefined}>{module.label}</a>
              ))}
            </nav>
            <button type="button" className="icon-btn" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
              aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}>
              {theme === 'dark' ? '☀' : '☾'}
            </button>
          </div>
        </header>
        <main className={`main ${tab === 'contract' || tab === 'home' ? 'wide' : ''}`}>
          {tab === 'home' && <LandingPage theme={theme} onNavigate={navigate} />}
          {tab === 'dataset' && <div className="stack"><DatasetPage /><Dataset /></div>}
          {tab === 'contract' && <ContractPage />}
          <div hidden={tab !== 'judge'}>
            <header className="page-head">
              <div>
                <h1>Judge Simulation</h1>
                <p className="lead">{offline ? 'Read saved rulings and download their PDFs.' : 'Enter case facts to retrieve precedents and generate a cited ruling.'}</p>
              </div>
            </header>
            {!offline && <LiveSimulation examples={[...extra.map(({label, facts, legal_area, jurisdiction}) => ({label, facts, legal_area, jurisdiction})), ...liveCases]} />}
            <details className="demo-saved" open={offline}>
              <summary>Saved sample rulings · Instant</summary>
              <Simulation />
            </details>
          </div>
        </main>
      </div>
    </div>
  )
}
