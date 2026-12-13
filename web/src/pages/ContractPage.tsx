// Contract Intelligence tab: shows Areeb's contract_intel dashboard (contract_intel/web) unchanged.
// serve_presentation.py mounts that module's API and dashboard on the same origin at /contract-intel/.
import { useEffect, useState } from 'react'

const DASHBOARD = '/contract-intel/'

export default function ContractPage() {
  const [status, setStatus] = useState<'checking' | 'ok' | 'down'>('checking')

  useEffect(() => {
    const controller = new AbortController()
    fetch(`${DASHBOARD}health`, { signal: controller.signal })
      .then((response) => setStatus(response.ok ? 'ok' : 'down'))
      .catch(() => setStatus('down'))
    return () => controller.abort()
  }, [])

  if (status === 'down') {
    return (
      <div className="stack">
        <header className="page-head">
          <div>
            <h1>Contract Intelligence</h1>
            <p className="lead">
              The Contract Intelligence service is not running. Start the website with <code>serve_presentation.py</code> after
              installing <code>contract_intel/requirements.txt</code>.
            </p>
          </div>
        </header>
      </div>
    )
  }

  return (
    <div className="contract-intel-embed">
      <p className="muted small">Local review uses clause rules and statutory retrieval. Optional LegalBERT and external LLM stages are off.</p>
      <iframe
        src={DASHBOARD}
        title="Contract Intelligence"
        style={{ width: '100%', height: 'calc(100vh - 110px)', minHeight: 640, border: 0, borderRadius: 14, display: 'block' }}
      />
      <p className="muted small" style={{ marginTop: 8 }}>
        <a href={DASHBOARD} target="_blank" rel="noreferrer">Open the Contract Intelligence workspace in its own tab ↗</a>
      </p>
    </div>
  )
}
