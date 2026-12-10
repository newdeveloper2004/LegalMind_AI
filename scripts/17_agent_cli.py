"""Talk to the LegalMind agent in the terminal (both features).

    python scripts/17_agent_cli.py                       # interactive citizen chat (memory on; 'reset' clears it)
    python scripts/17_agent_cli.py "question" ["follow-up" ...]
    python scripts/17_agent_cli.py --judge --file facts.txt [--votes 5]
    python scripts/17_agent_cli.py --show-prompt "question"

Model: set LEGALMIND_LLM_URL (".../v1") and LEGALMIND_LLM_KEY from the Kaggle server notebook; without them a mock
answers (retrieval, reranking, gates and checks still run for real).
"""

import argparse
import os
import sys
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "application"))
from legalmind_rag.agent import LegalMindAgent  # noqa: E402


def show_chat(agent, sid, q, show_prompt):
    print(f"\nYOU: {q}\nLEGALMIND: ", end="", flush=True)
    res = None
    for kind, data in agent.chat_stream(sid, q):
        if kind == "token":
            print(data, end="", flush=True)
        else:
            res = data
    if res["refused"] or res["error"]:
        print(res["answer"], end="")
    print()
    if res["standalone_question"] != q:
        print(f"  (understood as: {res['standalone_question']})")
    for w in res["warnings"]:
        print(f"  ⚠ {w}")
    for s in res["sources"]:
        print(f"  [{s['n']}] {s['header']}" + (f" — {s['title']}" if s["title"] else "") + f"  (relevance {s['rerank']})")
    print(f"  best relevance {res['best_score']:.3f} | timings {res['timings']} | {res['model']}")
    print(f"  ℹ {res['disclaimer']}")
    if show_prompt:
        st = agent.chat_graph.get_state({"configurable": {"thread_id": sid}}).values
        print("-" * 25, "PROMPT", "-" * 25 + "\n" + st.get("prompt", "") + "\n" + "-" * 58)


def show_judge(agent, facts, votes, show_prompt):
    print("RULING (simulated):\n")
    res = None
    for kind, data in agent.judge_stream(facts, votes):
        if kind == "token":
            print(data, end="", flush=True)
        else:
            res = data
    if res["error"]:
        print(res["error"])
        return
    print(f"\n\nVerdict parsed: {res['verdict']}" + (f" | vote {res['vote']}" if res["vote"] else ""))
    for w in res["warnings"]:
        print(f"  ⚠ {w}")
    print("Law used:")
    for x in res["law"]:
        print(f"  - {x['header']} ({x['how']})")
    print("Precedents:")
    for i, p in enumerate(res["precedents"], 1):
        print(f"  [P{i}] {p['court']}, {p['year']} ({p['doc_id']}) {p['verdict'] or ''} — {p['held'][:110]}")
    print(f"timings {res['timings']} | {res['model']}\nℹ {res['disclaimer']}")
    if show_prompt:
        print("-" * 25, "PROMPT", "-" * 25)
        from legalmind_rag.judge import JudgeHelper
        print(JudgeHelper.prompt(facts, res["precedents"], [dict(x) for x in res["law"]]))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--file")
    ap.add_argument("--votes", type=int, default=1)
    ap.add_argument("--show-prompt", action="store_true")
    a = ap.parse_args()
    agent = LegalMindAgent()
    print(f"[model: {agent.llm.name}]")
    if a.judge:
        facts = open(a.file, encoding="utf-8").read() if a.file else " ".join(a.text)
        show_judge(agent, facts, a.votes, a.show_prompt)
        return
    sid = uuid.uuid4().hex
    if a.text:
        for q in a.text:
            show_chat(agent, sid, q, a.show_prompt)
        return
    while True:
        q = input("\nYOU (empty to quit, 'reset' to forget): ").strip()
        if not q:
            break
        if q == "reset":
            agent.reset(sid)
            continue
        show_chat(agent, sid, q, a.show_prompt)


if __name__ == "__main__":
    main()
