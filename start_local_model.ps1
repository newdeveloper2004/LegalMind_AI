# Run the website with the fine-tuned LegalMind model (Llama 3 8B + adapter_phase2) on this PC's GPU.
#
#   .\start_local_model.ps1                      # then open http://127.0.0.1:4184
#   .\start_local_model.ps1 -LegalMindFormat     # LegalMind judge format (the model's training prompt)
#   .\start_local_model.ps1 -LlamaDir D:\llama   # if llama.cpp is somewhere else
#
# Needs (one-time, all ignored by Git):
#   judge-simulation/artifacts/gguf/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf   base model (bartowski, 4.9 GB)
#   judge-simulation/artifacts/gguf/legalmind-adapter.gguf                adapter_phase2 converted with
#                                                                         llama.cpp convert_lora_to_gguf.py
#   judge-simulation/artifacts/checkpoint-900/                            adapter_phase2 (chat template)
#   a llama.cpp Windows CUDA build (llama-server.exe + cudart DLLs)
param(
    [string]$LlamaDir = "E:\FYP\tools\llama.cpp-bin",
    [int]$GpuLayers = 99,          # 99 = whole model on the GPU (fits in 6 GB); lower it if you get out-of-memory
    [int]$ModelPort = 8001,
    # LegalMind app's judge (training prompt format, bge-m3 + reranker search). Needs application/setup_app.py run once.
    [switch]$LegalMindFormat,
    # a different GGUF LoRA, e.g. judge-simulation\artifacts\gguf\legalmind-verdict.gguf from the verdict run
    [string]$Adapter = ""
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$art = Join-Path $root "judge-simulation\artifacts"
$server = Join-Path $LlamaDir "llama-server.exe"
if (-not $Adapter) { $Adapter = "$art\gguf\legalmind-adapter.gguf" }
foreach ($f in @($server, "$art\gguf\Meta-Llama-3-8B-Instruct-Q4_K_M.gguf", $Adapter,
                 "$art\checkpoint-900\chat_template.jinja")) {
    if (-not (Test-Path $f)) { throw "Missing: $f" }
}

# random API key for this session, kept outside the repository
$keyFile = Join-Path $env:TEMP "legalmind-llm-key.txt"
if (-not (Test-Path $keyFile)) {
    [Convert]::ToBase64String((1..24 | ForEach-Object { Get-Random -Maximum 256 }) -as [byte[]]) |
        Out-File -Encoding ascii -NoNewline $keyFile
}
$env:JUDGESIM_LLM_API_KEY = (Get-Content $keyFile -Raw).Trim()

Write-Host "Starting the model server on port $ModelPort (separate window)..."
$llm = Start-Process -FilePath $server -PassThru -ArgumentList @(
    "--host", "127.0.0.1", "--port", $ModelPort, "--api-key-file", "`"$keyFile`"",
    "--model", "`"$art\gguf\Meta-Llama-3-8B-Instruct-Q4_K_M.gguf`"",
    "--lora", "`"$Adapter`"",
    "--alias", "legalmind-step900", "--ctx-size", "4096", "--parallel", "1", "--n-gpu-layers", $GpuLayers,
    "--jinja", "--chat-template-file", "`"$art\checkpoint-900\chat_template.jinja`"")

$deadline = (Get-Date).AddMinutes(3)
do {
    Start-Sleep -Seconds 2
    try { Invoke-RestMethod "http://127.0.0.1:$ModelPort/health" | Out-Null; $ready = $true } catch { $ready = $false }
    if ($llm.HasExited) { throw "llama-server exited (code $($llm.ExitCode)). Try -GpuLayers 28." }
} until ($ready -or (Get-Date) -gt $deadline)
if (-not $ready) { throw "The model server did not become ready within 3 minutes." }
Write-Host "Model ready. Starting the website on http://127.0.0.1:4184 ..."

try {
    # uvicorn logs to stderr; with "Stop", Windows PowerShell 5.1 would treat its first log line as a fatal error
    $ErrorActionPreference = "Continue"
    $env:PYTHONIOENCODING = "utf-8"
    $env:JUDGESIM_LLM_MODEL = "legalmind-step900"
    $mode = if ($LegalMindFormat) { @("--model-base-url", "http://127.0.0.1:$ModelPort/v1", "--legalmind-format") }
            else { @("--step900", "http://127.0.0.1:$ModelPort/v1") }
    & (Join-Path $root ".venv-judge\Scripts\python.exe") (Join-Path $root "serve_presentation.py") @mode
} finally {
    if (-not $llm.HasExited) { Stop-Process -Id $llm.Id }
}
