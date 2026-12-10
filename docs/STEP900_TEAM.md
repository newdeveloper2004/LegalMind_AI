# Llama 3 LegalMind Step 900 for teammates

Built with Meta Llama 3.

Everyone runs the website from the `Saad` branch on their own machine. A shared model endpoint lets several teammates use that website while one machine runs Llama. Only the person hosting the model needs the step-900 adapter and the Llama base weights.

## 1. Install the website

Follow [team setup, sections 1 and 2](TEAM_SETUP.md). Clone the `Saad` branch, install the Python requirements, build the Vite frontend, and optionally unpack the Sentence-BERT index. If you already cloned, run `git pull --ff-only origin Saad` from your local `Saad` branch and rebuild `web/`.

## 2. Connect to the team model endpoint

Get the inference URL ending in `/v1` and API key directly from the person hosting the model. The host can use the existing Modal deployment or follow section 4. API calls to a shared Modal workspace use that workspace's compute.

Windows PowerShell, from the repository root:

```powershell
.\.venv-judge\Scripts\python.exe serve_presentation.py --step900 https://YOUR-ENDPOINT/v1
```

macOS or Linux:

```sh
.venv-judge/bin/python serve_presentation.py --step900 https://YOUR-ENDPOINT/v1
```

Enter the key at the hidden prompt, then open [Judge Simulation](http://127.0.0.1:4184/#simulation). The launcher also reads `JUDGESIM_LLM_API_KEY` if it is already set in the environment. It selects the `legalmind-step900` API alias and enables the grounded, compact ruling configuration used in the presentation. Keep credentials out of Git and chat messages.

Choose **Unpaid invoice after title passed** or **Termination during initial federal probation**, then click **Simulate ruling**. The live backend label should show **Llama 3 8B · Step 900**. Verify the five ruling sections, the citation audit and the PDF link. The backend label reflects local configuration. A completed live ruling verifies the connection. [Local health endpoint](http://127.0.0.1:4184/api/v1/judge-simulation/health)

## 3. Get and verify the adapter if you are hosting the model

Ask Saad for `LegalMind_Llama3_Step900_Team.zip`, or obtain the same `checkpoint-900` directory from the team's original training output. Saad can send the ZIP directly through the team's private file-sharing channel. It contains the verified LoRA weights, matching tokenizer and chat template, and Meta license files. The ZIP's SHA-256 is `ccff0e33ecd3bb12cea5d9d018217d38f7029a8a8ae5378828950aee3f4ac805`.

Put the ZIP in the repository root and extract it. On Windows:

```powershell
Expand-Archive .\LegalMind_Llama3_Step900_Team.zip -DestinationPath judge-simulation/artifacts
Get-FileHash judge-simulation/artifacts/checkpoint-900/adapter_model.safetensors -Algorithm SHA256
```

On macOS or Linux:

```sh
mkdir -p judge-simulation/artifacts
unzip LegalMind_Llama3_Step900_Team.zip -d judge-simulation/artifacts
shasum -a 256 judge-simulation/artifacts/checkpoint-900/adapter_model.safetensors
```

The adapter SHA-256 is `ae24d026329cb2a6ec54af50d9bdd84ec94e4a962064b6ed5f733682d40cc7b3`. The five runtime files are `adapter_config.json`, `adapter_model.safetensors`, `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`. The model was fine-tuned from `unsloth/llama-3-8b-Instruct-bnb-4bit`. The adapter adds the learned changes to a compatible Llama 3 8B Instruct base at inference time. [Meta Llama 3 license](https://www.llama.com/llama3/license/)

## 4. Pick where Llama runs

### Modal GPU

Follow [the Modal L4 deployment instructions](TEAM_SETUP.md#deploy-the-existing-adapter-on-modal-l4). Deploy from the root with the original adapter in `judge-simulation/artifacts/checkpoint-900/`. Modal builds the compatible quantized base and GGUF adapter, then prints the CUDA server URL. The deployer can share that URL with `/v1` appended and the model API key with authorized teammates. Stop the worker after testing and verify that no containers remain active. The endpoint can start a worker when it receives a later inference request.

### On the same computer as the website

This route needs a current llama.cpp binary for your OS and hardware, the matching Llama 3 8B **Instruct** GGUF base, and a GGUF conversion of the adapter. The deployment code records the tested base and converter in `modal_step900.py`. The model host can prepare the GGUF adapter once and share it with teammates who want local inference. Local generation speed depends on the machine. [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) · [GGUF base used by the Modal setup](https://huggingface.co/bartowski/Meta-Llama-3-8B-Instruct-GGUF)

To convert the adapter yourself, run `git clone --branch b9354 --depth 1 https://github.com/ggml-org/llama.cpp.git` outside the LegalMind checkout. In a separate Python 3.11 environment, run `python -m pip install "torch==2.10.0" "transformers>=4.57,<5" safetensors sentencepiece protobuf`. Save the original Unsloth `config.json` as `judge-simulation/artifacts/base-metadata/config.json` and remove its top-level `quantization_config` entry. Then run this from the LegalMind root with the conversion environment active. [Unsloth config download](https://huggingface.co/unsloth/llama-3-8b-Instruct-bnb-4bit/resolve/main/config.json)

```sh
python /path/to/llama.cpp/convert_lora_to_gguf.py --base judge-simulation/artifacts/base-metadata --outtype f16 --outfile judge-simulation/artifacts/step900.gguf judge-simulation/artifacts/checkpoint-900
```

Use your real converter path on Windows as well. Download the `Meta-Llama-3-8B-Instruct-Q4_K_M.gguf` base file from the linked model repository. Create a local text file with one random API key on one line, outside the checkout. From the LegalMind root, start the model server in one terminal:

```sh
llama-server --host 127.0.0.1 --port 8001 --api-key-file /path/to/local-key.txt --model /path/to/Meta-Llama-3-8B-Instruct-Q4_K_M.gguf --lora judge-simulation/artifacts/step900.gguf --alias legalmind-step900 --ctx-size 4096 --parallel 1 --jinja --chat-template-file judge-simulation/artifacts/checkpoint-900/chat_template.jinja
```

On Windows, use your `llama-server.exe` path. For CPU-only testing, append `--n-gpu-layers 0`. With a compatible accelerator and enough memory, use a hardware build that supports GPU offload. [llama.cpp server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

In a second terminal, run the website launcher from section 2 with `--step900 http://127.0.0.1:8001/v1` and enter the same local key. Stop both terminals when you finish.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Website opens but no live model result | Launch with `--step900` and check the URL ends in `/v1`. The Vite-only server can show saved examples without a model. |
| HTTP 401 or service error | Confirm the model key, endpoint, and worker status with the model host. |
| Model or tokenizer mismatch | Use the step-900 package and the exact Llama 3 8B Instruct base described above. Check the adapter hash and `legalmind-step900` alias. |
| Slow first ruling | Modal may be starting a cold worker or the local server may be loading weights. Use known demo cases once ready. |
