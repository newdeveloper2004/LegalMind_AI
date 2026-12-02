"""Build notebooks/legalmind_server_kaggle.ipynb: the LegalMind model server for Kaggle.

Serves the fine-tuned model (base + adapter_phase2 LoRA) and the plain base model through an OpenAI-compatible
API, and exposes it to the internet with a Cloudflare quick tunnel, protected by an API key.

    python scripts/build_server_notebook.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})


md("""# LegalMind model server (Kaggle)

Run this as an **interactive session** (not "Save Version"): **GPU T4 x2**, **Internet On**, input = the output of
notebook `notebookc706e08c6f` (contains `adapter_phase2`). Then **Run All** and keep this tab open.

The last cell prints the **public URL** and the **API key**. Paste both into the LegalMind app's Settings.

* model `legalmind` = Llama 3 8B Instruct (4-bit) + the PakLex LoRA (answers, rulings)
* model `base` = the same base model without the LoRA (follow-up rewriting, scope check)

Engine: **vLLM** (fast, streaming). If vLLM fails to start, the notebook falls back to a small Transformers + PEFT
server with the same API (slower, one request at a time).""")

code("""# ---- settings
import os, glob, secrets, subprocess, time, json, sys
BASE = "casperhansen/llama-3-8b-instruct-awq"     # 4-bit AWQ Llama 3 8B Instruct: fits ONE T4 (vLLM dropped bitsandbytes)
BASE_4BIT = "unsloth/llama-3-8b-Instruct-bnb-4bit"  # the training base, used by the fallback server
PORT = 8000
MAX_LEN = 4096
API_KEY = os.environ.get("LEGALMIND_KEY") or "lm-" + secrets.token_urlsafe(16)
hits = sorted(glob.glob("/kaggle/input/**/adapter_phase2/adapter_config.json", recursive=True))
assert hits, "adapter_phase2 not found: add the notebookc706e08c6f output as an input"
ADAPTER = os.path.dirname(hits[0])
print("adapter:", ADAPTER)
print("GPUs:", subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout)""")

code("""# ---- install vLLM + cloudflared (about 3-5 min)
!pip install -q vllm bitsandbytes 2>&1 | tail -n 2   # recent vLLM has no bitsandbytes support: vLLM serves the fp16 base
!wget -q -O /kaggle/working/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
!chmod +x /kaggle/working/cloudflared && /kaggle/working/cloudflared --version""")

code("""# ---- start vLLM in the background: AWQ base on GPU 0 only (no tensor parallel: its busy-waiting workers starve the 4 CPUs), LoRA on top; port 8001
import requests
LLM_PORT = 8001

def healthy(timeout=2, port=None):
    try:
        return requests.get(f"http://localhost:{port or LLM_PORT}/v1/models", timeout=timeout,
                            headers={"Authorization": f"Bearer {API_KEY}"}).status_code == 200
    except Exception:
        return False

GPU0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
n_gpus = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
vllm_cmd = ["python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", BASE, "--served-model-name", "base", "--dtype", "half", "--quantization", "awq",
            "--max-model-len", str(MAX_LEN), "--gpu-memory-utilization", "0.90", "--max-num-seqs", "16",
            "--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"legalmind={ADAPTER}",
            "--api-key", API_KEY, "--port", str(LLM_PORT), "--enforce-eager"]
log = open("/kaggle/working/server.log", "w")
server = subprocess.Popen(vllm_cmd, stdout=log, stderr=subprocess.STDOUT, env=GPU0)
ENGINE = "vllm"
t0 = time.time()
while time.time() - t0 < 900 and server.poll() is None and not healthy():
    time.sleep(10)
if healthy():
    print(f"vLLM ready in {time.time() - t0:.0f} s")
else:
    print("vLLM did not start; last log lines:")
    print("".join(open("/kaggle/working/server.log").readlines()[-25:]))
    ENGINE = "fallback\"""")

code("""# ---- fallback server (only if vLLM failed): Transformers + PEFT, OpenAI-compatible, streaming
FALLBACK = r'''
import json, os, threading, time, uuid
import torch, uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
BASE, ADAPTER, KEY = os.environ["LM_BASE"], os.environ["LM_ADAPTER"], os.environ["LM_KEY"]
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, device_map="auto", torch_dtype=torch.float16)
model = PeftModel.from_pretrained(model, ADAPTER, adapter_name="legalmind")
model.eval()
lock = threading.Lock()
app = FastAPI()

def auth(h):
    if h != f"Bearer {KEY}":
        raise HTTPException(401, "bad key")

@app.get("/v1/models")
def models(authorization: str = Header(None)):
    auth(authorization)
    return {"data": [{"id": "legalmind"}, {"id": "base"}]}

@app.post("/v1/chat/completions")
def chat(req: dict, authorization: str = Header(None)):
    auth(authorization)
    ids = tok.apply_chat_template(req["messages"], add_generation_prompt=True, return_tensors="pt").to(model.device)
    temp = float(req.get("temperature", 0) or 0)
    kw = dict(max_new_tokens=int(req.get("max_tokens", 600)), do_sample=temp > 0,
              temperature=temp if temp > 0 else None, pad_token_id=tok.eos_token_id)
    use_lora = req.get("model") != "base"
    def run(streamer=None):
        with lock, torch.no_grad():
            if use_lora:
                model.set_adapter("legalmind")
                return model.generate(ids, streamer=streamer, **kw)
            with model.disable_adapter():
                return model.generate(ids, streamer=streamer, **kw)
    rid = "chatcmpl-" + uuid.uuid4().hex[:12]
    if req.get("stream"):
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        threading.Thread(target=run, args=(streamer,), daemon=True).start()
        def gen():
            for piece in streamer:
                yield "data: " + json.dumps({"id": rid, "choices": [{"index": 0, "delta": {"content": piece}}]}) + "\\n\\n"
            yield "data: [DONE]\\n\\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    out = run()
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return {"id": rid, "object": "chat.completion", "model": req.get("model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}

uvicorn.run(app, host="0.0.0.0", port=int(os.environ["LM_PORT"]))
'''
if ENGINE == "fallback":
    if server.poll() is None:
        server.kill()
    open("/kaggle/working/fallback_server.py", "w").write(FALLBACK)
    env = dict(GPU0, LM_BASE=BASE_4BIT, LM_ADAPTER=ADAPTER, LM_KEY=API_KEY, LM_PORT=str(LLM_PORT))
    log = open("/kaggle/working/server.log", "w")
    server = subprocess.Popen(["python", "/kaggle/working/fallback_server.py"], stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while time.time() - t0 < 600 and server.poll() is None and not healthy():
        time.sleep(10)
    print("fallback server ready" if healthy() else "fallback failed:\\n" + open("/kaggle/working/server.log").read()[-3000:])
else:
    print("vLLM is running; fallback not needed")""")

code("""# ---- gateway on port 8000 (GPU 1): proxies /v1/* to the model server and serves /rerank (bge-reranker-v2-m3)
GATEWAY = r'''
import os, httpx, uvicorn, torch
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from sentence_transformers import CrossEncoder
KEY, UP = os.environ["LM_KEY"], "http://localhost:" + os.environ["LM_UP"]
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512, device="cuda")
reranker.model.half()
app = FastAPI()
client = httpx.AsyncClient(timeout=None)

def auth(h):
    if h != f"Bearer {KEY}":
        raise HTTPException(401, "bad key")

@app.post("/rerank")
def rerank(req: dict, authorization: str = Header(None)):
    auth(authorization)
    pairs = [(req["query"], p) for p in req["passages"]]
    scores = reranker.predict(pairs, batch_size=16)  # 1-label model: sigmoid by default if pairs else []
    return {"scores": [float(s) for s in scores]}

@app.api_route("/v1/{path:path}", methods=["GET", "POST"])
async def proxy(path: str, request: Request):
    up = client.build_request(request.method, f"{UP}/v1/{path}", content=await request.body(),
                              headers={k: v for k, v in request.headers.items() if k.lower() in ("authorization", "content-type")})
    r = await client.send(up, stream=True)
    if "text/event-stream" in r.headers.get("content-type", ""):
        return StreamingResponse(r.aiter_raw(), status_code=r.status_code, media_type="text/event-stream")
    body = await r.aread()
    return Response(body, status_code=r.status_code, media_type=r.headers.get("content-type"))

uvicorn.run(app, host="0.0.0.0", port=int(os.environ["LM_PORT"]))
'''
open("/kaggle/working/gateway.py", "w").write(GATEWAY)
n_gpus = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
genv = dict(os.environ, CUDA_VISIBLE_DEVICES="1" if n_gpus > 1 else "0", LM_KEY=API_KEY,
            LM_UP=str(LLM_PORT), LM_PORT=str(PORT))
gateway = subprocess.Popen(["python", "/kaggle/working/gateway.py"], env=genv,
                           stdout=open("/kaggle/working/gateway.log", "w"), stderr=subprocess.STDOUT)
t0 = time.time()
while time.time() - t0 < 600 and gateway.poll() is None and not healthy(port=PORT):
    time.sleep(5)
print(f"gateway ready in {time.time() - t0:.0f} s (reranker on GPU {genv['CUDA_VISIBLE_DEVICES']})" if healthy(port=PORT)
      else "gateway failed:\\n" + open("/kaggle/working/gateway.log").read()[-3000:])
r = requests.post(f"http://localhost:{PORT}/rerank", headers={"Authorization": f"Bearer {API_KEY}"},
                  json={"query": "punishment for murder", "passages": ["Section 302: punishment of qatl-i-amd is death or imprisonment for life", "Recipe for biryani"]})
print("rerank test:", r.json())""")

code("""# ---- local test: both models answer
def ask(model, q, max_tokens=120):
    r = requests.post(f"http://localhost:{PORT}/v1/chat/completions", timeout=300,  # through the gateway
                      headers={"Authorization": f"Bearer {API_KEY}"},
                      json={"model": model, "max_tokens": max_tokens, "temperature": 0,
                            "messages": [{"role": "system", "content": "You are LegalMind, a Pakistani legal research assistant. Answer only from the SOURCES provided and cite the section or Article you rely on. If the sources do not answer the question, say so."},
                                         {"role": "user", "content": "SOURCES:\\n[1] Section 25, Contract Act 1872:\\nAn agreement made without consideration is void, unless it is expressed in writing and registered...\\n\\nQUESTION: Is an agreement without consideration valid?"}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]
for m in ("legalmind", "base"):
    t = time.time(); print(f"--- {m} ({ENGINE}) ---"); print(ask(m, "")); print(f"[{time.time() - t:.1f} s]")""")

code("""# ---- public URL (Cloudflare quick tunnel) -> paste URL + key into the LegalMind app
import re
tlog = open("/kaggle/working/tunnel.log", "w")
tunnel = subprocess.Popen(["/kaggle/working/cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://localhost:{PORT}"],
                          stdout=tlog, stderr=subprocess.STDOUT)
URL = None
for _ in range(60):
    time.sleep(2)
    m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", open("/kaggle/working/tunnel.log").read())
    if m:
        URL = m.group(0); break
print("=" * 70)
print("LEGALMIND_LLM_URL =", (URL + "/v1") if URL else "tunnel failed, see /kaggle/working/tunnel.log")
print("LEGALMIND_LLM_KEY =", API_KEY)
print("engine:", ENGINE)
print("=" * 70)""")

code("""# ---- keep the session busy and the server alive (stop this cell or the session to shut down)
start = time.time()
while True:
    ok = healthy(10, port=PORT)
    print(time.strftime("%H:%M:%S"), "server", "OK" if ok else "DOWN", "| tunnel", "OK" if tunnel.poll() is None else "DOWN",
          f"| up {(time.time() - start) / 3600:.1f} h", flush=True)
    if tunnel.poll() is not None:   # restart a dropped tunnel (the URL changes: re-read it above)
        tunnel = subprocess.Popen(["/kaggle/working/cloudflared", "tunnel", "--no-autoupdate", "--url",
                                   f"http://localhost:{PORT}"], stdout=open("/kaggle/working/tunnel.log", "w"),
                                  stderr=subprocess.STDOUT)
    time.sleep(300)""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"srv-{i}"
out = os.path.join(ROOT, "notebooks", "legalmind_server_kaggle.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)




