import { useEffect, useState, type MouseEvent } from 'react'

const cards = import.meta.glob<string>('../assets/presentation/*.jpg', {
  eager: true, query: '?inline', import: 'default',
})

type TargetTab = 'dataset' | 'judge' | 'contract'

function useCountUp(target: number, duration = 1000) {
  const [val, setVal] = useState(0)
  useEffect(() => {
    let raf = 0
    const start = performance.now()
    const step = (now: number) => {
      const p = Math.min(1, (now - start) / duration)
      const eased = 1 - Math.pow(1 - p, 3)
      setVal(Math.round(target * eased))
      if (p < 1) raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [target, duration])
  return val
}

function handleSpotlight(e: MouseEvent<HTMLElement>) {
  const rect = e.currentTarget.getBoundingClientRect()
  e.currentTarget.style.setProperty('--mx', `${e.clientX - rect.left}px`)
  e.currentTarget.style.setProperty('--my', `${e.clientY - rect.top}px`)
}

export default function LandingPage({
  theme,
  onNavigate,
}: {
  theme: 'dark' | 'light'
  onNavigate: (tab: TargetTab) => void
}) {
  const entries = useCountUp(53312, 1100)
  const judgments = useCountUp(8563, 1000)
  const statutes = useCountUp(27845, 1050)

  return (
    <div className="landing">
      <section className="hero-open">
        <div className="hero-copy">
          <span className="hero-kicker">LegalMind AI · Pakistan</span>
          <h1 className="hero-h1">
            Pakistani Legal AI,<br />
            <span className="gold-text">Grounded in Real Law.</span>
          </h1>
          <p className="hero-sub">
            Analyze contracts, simulate court rulings, and explore Pakistani statutes—backed by
            53,312 PakLex records and citation checks for simulated rulings.
          </p>

          <div className="hero-cta-left">
            <button className="btn primary lg" onClick={() => onNavigate('judge')}>
              Launch Judge Simulation
            </button>
            <button className="btn lg" onClick={() => onNavigate('dataset')}>
              Explore Dataset
            </button>
          </div>
        </div>
      </section>

      <div className="metric-strip full">
        <div>
          <strong>{entries.toLocaleString()}</strong>
          <span>Legal Records</span>
        </div>
        <div>
          <strong>{judgments.toLocaleString()}</strong>
          <span>Court Judgments</span>
        </div>
        <div>
          <strong>{statutes.toLocaleString()}</strong>
          <span>Statute Sections</span>
        </div>
        <div>
          <strong className="gold-text">975</strong>
          <span>Acts Covered</span>
        </div>
      </div>

      <section className="module-grid" aria-label="Core Modules">
        <button type="button" className="mod-card" onMouseMove={handleSpotlight} onClick={() => onNavigate('dataset')}>
          <div className="mod-thumb">
            <img src={cards[`../assets/presentation/card-dataset-${theme}.jpg`]} alt="PakLex legal dataset" />
          </div>
          <div className="mod-meta">
            <span className="status-tag ok">Complete</span>
          </div>
          <h3>PakLex Dataset</h3>
          <p>Browse 8,563 court rulings, 975 Acts, the 1973 Constitution, and LLaMA 3 eval scores.</p>
          <span className="mod-link">Open Dataset →</span>
        </button>

        <button type="button" className="mod-card" onMouseMove={handleSpotlight} onClick={() => onNavigate('judge')}>
          <div className="mod-thumb">
            <img src={cards[`../assets/presentation/card-judge-${theme}.jpg`]} alt="Judge simulation gavel" />
          </div>
          <div className="mod-meta">
            <span className="status-tag gold">LLaMA 3 8B</span>
          </div>
          <h3>Judge Simulation</h3>
          <p>Enter case facts to retrieve top-5 precedents and generate a 5-part structured ruling.</p>
          <span className="mod-link">Open Simulator →</span>
        </button>

        <button type="button" className="mod-card" onMouseMove={handleSpotlight} onClick={() => onNavigate('contract')}>
          <div className="mod-thumb">
            <img src={cards[`../assets/presentation/card-contract-${theme}.jpg`]} alt="Contract intelligence risk scanner" />
          </div>
          <div className="mod-meta">
            <span className="status-tag muted">Preview UI</span>
          </div>
          <h3>Contract Intelligence</h3>
          <p>Inspect clause-by-clause risk heatmaps, dual AI verdicts, and safer clause rewrites.</p>
          <span className="mod-link">Open Reviewer →</span>
        </button>
      </section>
    </div>
  )
}
