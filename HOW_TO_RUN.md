# LegalMind AI: How to Run

Everything runs on this laptop. You don't need internet, a Kaggle GPU or an API key.

## 1. Start it

Open **PowerShell** and run:

```powershell
cd LegalMind_AI    # the repo folder
powershell -ExecutionPolicy Bypass -File .\start_local_model.ps1 -LegalMindFormat
```

- Startup takes about 1 minute. It loads the fine-tuned model onto the GPU first, then the website.
- It is ready when you see: `Uvicorn running on http://127.0.0.1:4184`
- Keep this window open while you present.

## 2. Open the website

Go to **http://127.0.0.1:4184** in a browser.

| Tab | What it shows |
|---|---|
| Overview | Project summary and modules |
| Dataset | PakLex dataset statistics |
| Judge | Judge Simulation. Enter case facts or pick a sample case, and the fine-tuned model writes a ruling with a verdict, the law that applies, its reasoning and the remedy. You can download the ruling as a PDF. |
| Contracts | Contract Intelligence dashboard |
| Legal Q&A | Chat about Pakistani law. Answers cite statutes and judgments; click a source to read it. "← Presentation" takes you back. |

Questions that work well in the demo:
- *Can a landlord in Pakistan evict a tenant without a court order?*
- *What is the punishment for issuing a cheque that bounces?*
- Judge: a bail petition under s.489-F PPC, or an unpaid-invoice suit.

Expect about 10–15 seconds per answer or ruling. The first one after startup is a little slower.

## 3. Stop it

Press **Ctrl + C** in the PowerShell window. This also shuts down the model server.

## Other ways to start

| Command (inside the repo folder) | When to use it |
|---|---|
| `powershell -ExecutionPolicy Bypass -File .\start_local_model.ps1` | Judge uses the short JSON format (no `-LegalMindFormat`). Gives more consistent verdict labels. |
| `.venv-judge\Scripts\python.exe serve_presentation.py` | **Backup without the model**, e.g. if the GPU fails. The site works and the Judge uses rules, but the Legal Q&A tab is not available. |

## If something goes wrong

- **"Port already in use"**: an old copy is still running. Close the other PowerShell windows, or run `Get-Process llama-server, python | Stop-Process`, then start again.
- **GPU out of memory / model won't load**: close other GPU apps (games, Chrome with many tabs), or add `-GpuLayers 24` to the start command. This is slower but uses less GPU memory.
- **Script blocked by execution policy**: use the exact command above with `-ExecutionPolicy Bypass`.
- **Model went offline mid-demo**: press Ctrl + C and start it again.

## Where things are

| Path | Contents |
|---|---|
| `start_local_model.ps1` | One-click launcher |
| `serve_presentation.py` | Website + all APIs (port 4184) |
| `judge-simulation\artifacts\gguf\` | Llama 3 8B base model + fine-tuned LegalMind adapter |
| `application\` | Legal Q&A (retrieval index, embedding and reranker models) |
| `web\` | Website source (React) |
| `..\tools\llama.cpp-bin\` (outside the repo, see docs/TEAM_SETUP.md section 3d) | Model server (llama.cpp, CUDA) |
| `..\LegalMind_Finetune_Package\` (outside the repo) | Training notebooks, adapter and fine-tuning guide |
