// Client for the LegalMind FastAPI backend (api/main.py).

export type DocType = 'statute' | 'constitution' | 'schedule' | 'judgment'

export interface Source {
  n: number
  chunk_id: string
  doc_id: string
  doc_type: DocType
  header: string
  title: string
  text: string
  source_url: string
  rerank: number | null
  part: number
  n_parts: number
}

export interface ChatResult {
  answer: string
  question: string
  standalone_question: string
  refused: null | 'off_topic' | 'not_covered' | 'check'
  abstained: boolean
  error: string | null
  warnings: string[]
  best_score: number
  sources: Source[]
  disclaimer: string
  timings: Record<string, number>
  model: string
  log_id: string
  seconds: number
}

export interface Precedent {
  doc_id: string
  court: string
  year: string
  title: string
  held: string
  verdict: string
  law: string
  source_url: string
  score: number | null
}

export interface LawItem {
  header: string
  text: string
  how: string
  doc_id: string
}

export interface JudgeResult {
  error: string | null
  warnings: string[]
  ruling: string
  sections: Record<string, string>
  verdict: string | null
  vote: { verdict: string; agreement: number; votes: Record<string, number>; n: number } | null
  precedents: Precedent[]
  law: LawItem[]
  disclaimer: string
  timings: Record<string, number>
  model: string
  log_id: string
  seconds: number
}

export interface Health {
  retriever: { ready: boolean; chunks: number }
  model: { name: string; online: boolean; mock?: boolean; models?: string[]; error?: string }
  reranker: { where: 'gpu' | 'cpu'; last: string | null }
}

export interface SourceDoc {
  doc_id: string
  header: string
  title: string
  doc_type: DocType
  source_url: string
  court?: string
  year?: string
  parts: { chunk_id: string; text: string }[]
  truncated: boolean
}

async function json<T>(r: Response): Promise<T> {
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json() as Promise<T>
}

export const api = {
  health: () => fetch('/api/health').then(json<Health>),
  getConfig: () => fetch('/api/config').then(json<{ url: string; key_set: boolean }>),
  putConfig: (url: string, key: string) =>
    fetch('/api/config', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url, key }) })
      .then(json<{ url: string; model: Health['model'] }>),
  source: (chunkId: string) => fetch(`/api/source/${encodeURIComponent(chunkId)}`).then(json<SourceDoc>),
  feedback: (log_id: string, rating: number, comment = '') =>
    fetch('/api/feedback', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ log_id, rating, comment }) }),
  resetChat: (session_id: string) =>
    fetch('/api/chat/reset', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id }) }),
}

/** POST a request answered with Server-Sent Events: "token" {text} ..., then "result" or "error". */
export async function streamRequest<T>(
  path: string,
  body: unknown,
  onToken: (text: string) => void,
  signal?: AbortSignal,
): Promise<T> {
  const r = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!r.ok || !r.body) throw new Error(`${r.status} ${await r.text()}`)
  const reader = r.body.getReader()
  const dec = new TextDecoder()
  let buf = ''
  let result: T | null = null
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    let i: number
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const block = buf.slice(0, i)
      buf = buf.slice(i + 2)
      const ev = /^event: (.*)$/m.exec(block)?.[1]
      const data = /^data: (.*)$/m.exec(block)?.[1]
      if (!ev || data === undefined) continue
      const d = JSON.parse(data)
      if (ev === 'token') onToken(d.text)
      else if (ev === 'result') result = d as T
      else if (ev === 'error') throw new Error(d.message)
    }
  }
  if (!result) throw new Error('The server closed the connection without a result.')
  return result
}

export const DOC_LABEL: Record<DocType, string> = {
  statute: 'Statute',
  constitution: 'Constitution',
  schedule: 'Constitution',
  judgment: 'Judgment',
}
