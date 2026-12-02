"""LegalMind API (FastAPI) over the LangGraph agent.

    python -m uvicorn api.main:app --port 8000          (or: .\\start_app.ps1)

Endpoints
  GET  /api/health                 retriever / model / reranker status
  GET  /api/config  PUT /api/config {url, key}   model-server URL + key from the Kaggle notebook
  POST /api/chat    {session_id, message}        Server-Sent Events: "token" {text} ... then "result" {...}
  POST /api/chat/reset {session_id}              forget the conversation
  POST /api/judge   {facts, votes}               Server-Sent Events, same shape
  GET  /api/source/{chunk_id}                    full text of the source document (all its chunks)
  POST /api/feedback {log_id, rating, comment}
Every answer is logged to output/app_logs/YYYY-MM-DD.jsonl (evidence for the report).
The built React app (web/dist) is served at / when it exists.
"""

import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from legalmind_rag import llm as llm_mod  # noqa: E402
from legalmind_rag.agent import LegalMindAgent  # noqa: E402

CONFIG = os.path.join(ROOT, "output", "app_config.json")      # local only (gitignored): holds the server key
LOGS = os.path.join(ROOT, "output", "app_logs")
WEB = os.path.join(ROOT, "web", "dist")
os.makedirs(LOGS, exist_ok=True)

app = FastAPI(title="LegalMind API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

_cfg = json.load(open(CONFIG, encoding="utf-8")) if os.path.exists(CONFIG) else {}
agent = LegalMindAgent(llm=llm_mod.make(_cfg.get("url") or None, _cfg.get("key") or None))
_log_lock = threading.Lock()


# ------------------------------------------------------------------ models
class ConfigIn(BaseModel):
    url: str = ""
    key: str = ""


class ChatIn(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=4000)


class ResetIn(BaseModel):
    session_id: str


class JudgeIn(BaseModel):
    facts: str = Field(min_length=1, max_length=20000)
    votes: int = Field(1, ge=1, le=7)


class FeedbackIn(BaseModel):
    log_id: str
    rating: int = Field(ge=-1, le=1)
    comment: str = ""


# ------------------------------------------------------------------ helpers
def log(record):
    record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
    with _log_lock, open(os.path.join(LOGS, datetime.now().strftime("%Y-%m-%d") + ".jsonl"), "a",
                         encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream(gen, kind, request_info):
    """Agent generator -> SSE; the final result is logged and gets a log_id for feedback."""
    t0 = time.time()
    try:
        for ev, data in gen:
            if ev == "token":
                yield sse("token", {"text": data})
            else:
                data["log_id"] = uuid.uuid4().hex[:12]
                data["seconds"] = round(time.time() - t0, 1)
                slim = {k: v for k, v in data.items() if k not in ("disclaimer",)}
                for key in ("sources", "precedents", "law"):
                    if key in slim:   # keep logs small: ids and headers only
                        slim[key] = [{x: s.get(x) for x in ("chunk_id", "doc_id", "header", "rerank", "how")
                                      if s.get(x) is not None} for s in slim[key]]
                log({"kind": kind, **request_info, **slim})
                yield sse("result", data)
    except Exception as e:  # noqa: BLE001  never leave the client hanging
        yield sse("error", {"message": f"{type(e).__name__}: {e}"})


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health():
    return {"retriever": {"ready": True, "chunks": agent.r.index.ntotal},
            "model": {"name": agent.llm.name, **agent.llm.health()},
            "reranker": {"where": "gpu" if getattr(agent.rr, "remote_url", None) else "cpu",
                         "last": getattr(agent.rr, "last_where", None)}}


@app.get("/api/config")
def get_config():
    return {"url": _cfg.get("url", ""), "key_set": bool(_cfg.get("key"))}


@app.put("/api/config")
def put_config(c: ConfigIn):
    url = c.url.strip().rstrip("/")
    if url and not url.endswith("/v1"):
        url += "/v1"
    _cfg.update(url=url, key=c.key.strip() or _cfg.get("key", ""))
    os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
    json.dump(_cfg, open(CONFIG, "w", encoding="utf-8"))
    agent.set_llm(llm_mod.make(_cfg["url"] or None, _cfg.get("key") or None))
    return {"url": _cfg["url"], "model": agent.llm.health()}


@app.post("/api/chat")
def chat(c: ChatIn):
    return StreamingResponse(stream(agent.chat_stream(c.session_id, c.message.strip()), "chat",
                                    {"session_id": c.session_id}), media_type="text/event-stream")


@app.post("/api/chat/reset")
def chat_reset(c: ResetIn):
    agent.reset(c.session_id)
    return {"ok": True}


@app.post("/api/judge")
def judge(j: JudgeIn):
    return StreamingResponse(stream(agent.judge_stream(j.facts.strip(), j.votes), "judge", {"facts": j.facts[:3000]}),
                             media_type="text/event-stream")


@app.get("/api/source/{chunk_id:path}")
def source(chunk_id: str):
    row = agent.r.db.execute("SELECT doc_id FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
    if not row:
        raise HTTPException(404, "unknown source")
    rows = agent.r.db.execute("SELECT row FROM chunks WHERE doc_id=? ORDER BY row", (row[0],)).fetchall()
    parts = [agent.r.chunk(r[0]) for r in rows[:80]]
    first = parts[0]
    # judgment chunks overlap by ~40 words; show them as consecutive parts
    return {"doc_id": row[0], "header": first["header"], "title": first.get("title", ""),
            "doc_type": first["doc_type"], "source_url": first.get("source_url", ""),
            "court": first.get("court"), "year": first.get("year"),
            "parts": [{"chunk_id": p["chunk_id"], "text": p["text"]} for p in parts],
            "truncated": len(rows) > 80}


@app.post("/api/feedback")
def feedback(f: FeedbackIn):
    log({"kind": "feedback", "log_id": f.log_id, "rating": f.rating, "comment": f.comment[:1000]})
    return {"ok": True}


# ------------------------------------------------------------------ the built web app
if os.path.isdir(WEB):
    app.mount("/assets", StaticFiles(directory=os.path.join(WEB, "assets")), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        f = os.path.join(WEB, path)
        return FileResponse(f if path and os.path.isfile(f) else os.path.join(WEB, "index.html"))
