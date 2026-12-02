import type { ReactNode } from 'react'

// Light formatting for model output: paragraphs, "- " / "1. " lists and **bold**. No HTML is injected.
function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith('**') && part.endsWith('**') ? <strong key={i}>{part.slice(2, -2)}</strong> : part,
  )
}

export default function Rich({ text, streaming = false }: { text: string; streaming?: boolean }) {
  const blocks = text.replace(/\r/g, '').split(/\n{2,}/)
  return (
    <div className="answer">
      {blocks.map((b, i) => {
        const lines = b.split('\n').filter((l) => l.trim())
        const last = i === blocks.length - 1
        if (lines.length > 0 && lines.every((l) => /^\s*([-*•]|\d+[.)])\s+/.test(l))) {
          const ordered = /^\s*\d/.test(lines[0])
          const items = lines.map((l, j) => <li key={j}>{inline(l.replace(/^\s*([-*•]|\d+[.)])\s+/, ''))}</li>)
          return ordered ? <ol key={i} className={last && streaming ? 'cursor' : ''}>{items}</ol>
            : <ul key={i} className={last && streaming ? 'cursor' : ''}>{items}</ul>
        }
        return (
          <p key={i} className={last && streaming ? 'cursor' : ''}>
            {lines.map((l, j) => (
              <span key={j}>{j > 0 && <br />}{inline(l)}</span>
            ))}
          </p>
        )
      })}
    </div>
  )
}
