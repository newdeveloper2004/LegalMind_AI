import { useCallback, useEffect, useState } from 'react'
import { api, type Health } from './api'
import ChatPage from './pages/ChatPage'
import JudgePage from './pages/JudgePage'
import SettingsModal from './components/SettingsModal'
import SourceDrawer from './components/SourceDrawer'
import Presentation from './Presentation'

type Tab = 'chat' | 'judge'

function Logo() {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="7" fill="var(--accent)" />
      <path d="M16 6v20M9 26h14M8 11h16M8 11l-3 7h6zM24 11l-3 7h6z" fill="none" stroke="var(--accent-ink)"
        strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

function LiveApp() {
  const [tab, setTab] = useState<Tab>(() => (location.hash === '#judge' ? 'judge' : 'chat'))
  const [health, setHealth] = useState<Health | null>(null)
  const [apiDown, setApiDown] = useState(false)
  const [settings, setSettings] = useState(false)
  const [source, setSource] = useState<string | null>(null)

  const refresh = useCallback(() => {
    api.health().then((h) => { setHealth(h); setApiDown(false) }).catch(() => setApiDown(true))
  }, [])

  useEffect(() => {
    refresh()
    const t = setInterval(refresh, 30000)
    return () => clearInterval(t)
  }, [refresh])

  useEffect(() => { location.hash = tab }, [tab])

  const m = health?.model
  const state = apiDown ? 'off' : !m ? 'off' : m.online ? 'on' : m.mock ? 'mock' : 'off'
  const label = apiDown ? 'API not running' : !m ? 'Connecting…' : m.online ? 'Model online' : m.mock ? 'Demo mode (no model)' : 'Model offline'

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="#" title="Back to the presentation"><Logo /><span>LegalMind</span></a>
        <nav className="tabs" role="tablist" aria-label="Features">
          <a className="tab" href="#">← Presentation</a>
          <button className="tab" role="tab" aria-selected={tab === 'chat'} onClick={() => setTab('chat')}>Legal Q&amp;A</button>
          <button className="tab" role="tab" aria-selected={tab === 'judge'} onClick={() => setTab('judge')}>Judge Simulation</button>
        </nav>
        <div className="spacer" />
        <button className="status icon-btn" onClick={() => setSettings(true)} title={m?.error ?? m?.name ?? ''}>
          <span className={`dot ${state}`} /> <span className="label">{label}</span> ⚙
        </button>
      </header>

      <main className="main">
        {apiDown && (
          <div className="banner danger" style={{ marginBottom: 16 }}>
            The LegalMind API is not running. Start it with <code>.\start_app.ps1</code> in the project folder.
          </div>
        )}
        {!apiDown && m && !m.online && (
          <div className="banner warn" style={{ marginBottom: 16 }}>
            {m.mock
              ? 'No model server connected: answers are placeholders, but search, sources and checks are real.'
              : 'The model server is not answering. Restart the Kaggle server notebook and update the link.'}
            <button className="btn" onClick={() => setSettings(true)}>Connect model</button>
          </div>
        )}
        <div hidden={tab !== 'chat'}><ChatPage onSource={setSource} /></div>
        <div hidden={tab !== 'judge'}><JudgePage onSource={setSource} /></div>
      </main>

      {settings && <SettingsModal onClose={() => setSettings(false)} onSaved={refresh} />}
      {source && <SourceDrawer chunkId={source} onClose={() => setSource(null)} />}
    </div>
  )
}

export default function App() {
  const [hash, setHash] = useState(location.hash)
  useEffect(() => {
    const onHashChange = () => setHash(location.hash)
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])
  return ['#chat', '#judge'].includes(hash)
    ? <LiveApp />
    : <Presentation hash={hash} />
}
