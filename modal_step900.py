"""Serve the existing LegalMind checkpoint on one on-demand Modal L4."""
from __future__ import annotations

import hmac
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Literal

import modal
from pydantic import BaseModel, Field

MODEL_NAME = "legalmind-step900"
BASE_REPO = "unsloth/llama-3-8b-Instruct-bnb-4bit"
BASE_PATH = "/opt/legalmind/base"
ADAPTER_PATH = "/opt/legalmind/checkpoint-900"
CONTEXT = 4096
CPU_MODE = os.environ.get("LEGALMIND_MODAL_CPU") == "1"
CUDA_MODE = os.environ.get("LEGALMIND_MODAL_CUDA") == "1"
CUDA_GPU = os.environ.get("LEGALMIND_MODAL_GPU", "L4")
GGUF_BASE = "/opt/legalmind/base-q4.gguf"
GGUF_ADAPTER = "/opt/legalmind/step900.gguf"


def download_base() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(BASE_REPO, local_dir=BASE_PATH, allow_patterns=["*.json", "*.safetensors", "*.jinja"])


deployment_name = MODEL_NAME
if CUDA_MODE:
    deployment_name += "-cuda" if CUDA_GPU == "L4" else f"-cuda-{CUDA_GPU.lower()}"
app = modal.App(deployment_name)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.10.0", "transformers>=4.57,<6", "peft==0.21.2",
        "accelerate>=1.10,<2", "bitsandbytes>=0.49,<1", "fastapi",
        extra_options="--quiet --no-cache-dir",
    )
    .run_function(download_base, timeout=900)
    .add_local_dir(
        Path(__file__).resolve().parent / "judge-simulation/artifacts/checkpoint-900",
        ADAPTER_PATH, copy=True,
    )
)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=48_000)


class ChatRequest(BaseModel):
    model: Literal["legalmind-step900"]
    messages: list[Message] = Field(min_length=1, max_length=4)
    max_tokens: int = Field(default=1400, ge=1, le=1400)
    temperature: float = Field(default=0.2, ge=0, le=2)


class JudgeModel:
    @modal.enter()
    def load(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            BASE_PATH, device_map={"": 0}, torch_dtype=torch.float16, local_files_only=True,
        )
        self.model = PeftModel.from_pretrained(base, ADAPTER_PATH, is_trainable=False).eval()

    @modal.asgi_app()
    def serve(self):
        import torch
        from fastapi import FastAPI, Header, HTTPException

        api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        expected = "Bearer " + os.environ["LEGALMIND_MODEL_KEY"]

        @api.post("/v1/chat/completions")
        def complete(request: ChatRequest, authorization: str = Header(default="")):
            if not hmac.compare_digest(authorization.encode(), expected.encode()):
                raise HTTPException(401, "Invalid API key")

            messages = [message.model_dump() for message in request.messages]
            tokens = self.tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True,
            ).to(self.model.device)
            input_length = tokens.input_ids.shape[-1]
            max_new_tokens = min(request.max_tokens, CONTEXT - input_length)
            if max_new_tokens < 1:
                raise HTTPException(400, "The prompt exceeds the model context.")
            sampling = {"temperature": request.temperature, "top_p": 0.9} if request.temperature > 0 else {}
            with torch.inference_mode():
                output = self.model.generate(
                    **tokens,
                    max_new_tokens=max_new_tokens,
                    do_sample=bool(sampling),
                    eos_token_id=[self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot_id|>")],
                    pad_token_id=self.tokenizer.eos_token_id,
                    **sampling,
                )
            answer = self.tokenizer.decode(output[0, input_length:], skip_special_tokens=True)
            return {"model": MODEL_NAME, "choices": [{"message": {"role": "assistant", "content": answer}}]}

        return api


def prepare_gguf() -> None:
    from huggingface_hub import hf_hub_download

    weights = hf_hub_download(
        "bartowski/Meta-Llama-3-8B-Instruct-GGUF", "Meta-Llama-3-8B-Instruct-Q4_K_M.gguf",
        local_dir="/opt/legalmind",
    )
    Path(weights).rename(GGUF_BASE)
    # Adapter conversion needs the base architecture, not the bitsandbytes tensors.
    metadata = Path(BASE_PATH) / "config.json"
    if not metadata.is_file():
        metadata = Path(hf_hub_download(BASE_REPO, "config.json"))
    config = json.loads(metadata.read_text())
    config.pop("quantization_config", None)
    with tempfile.TemporaryDirectory() as base_metadata:
        (Path(base_metadata) / "config.json").write_text(json.dumps(config))
        subprocess.run(
            [
                "python", "/opt/llama.cpp/convert_lora_to_gguf.py",
                "--base", base_metadata, "--outtype", "f16", "--outfile", GGUF_ADAPTER, ADAPTER_PATH,
            ],
            env=dict(os.environ, PYTHONPATH="/opt/llama.cpp/gguf-py"), check=True,
        )


def start_llama_server(server: Path, gpu_layers: int) -> None:
    key_file = tempfile.NamedTemporaryFile(mode="w", delete=False)
    with key_file:
        key_file.write(os.environ["LEGALMIND_MODEL_KEY"] + "\n")
    library_paths = [str(server.parent), os.environ.get("LD_LIBRARY_PATH", "")]
    subprocess.Popen([
        str(server), "--host", "0.0.0.0", "--port", "8000",
        "--api-key-file", key_file.name, "--model", GGUF_BASE, "--lora", GGUF_ADAPTER,
        "--alias", MODEL_NAME, "--ctx-size", str(CONTEXT), "--parallel", "1", "--threads", "8",
        "--n-gpu-layers", str(gpu_layers),
        "--jinja", "--chat-template-file", ADAPTER_PATH + "/chat_template.jinja",
    ], env=dict(os.environ, LD_LIBRARY_PATH=":".join(filter(None, library_paths))))


def serve_cpu() -> None:
    start_llama_server(next(Path("/opt/llama-release").rglob("llama-server")), gpu_layers=0)


def serve_cuda() -> None:
    start_llama_server(next(Path("/opt/llama-release").rglob("llama-server")), gpu_layers=99)


secret = modal.Secret.from_name("legalmind-step900-api")
if CUDA_MODE:
    cuda_image = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.11")
        .entrypoint([])
        .apt_install("git", "cmake", "build-essential", "libgomp1")
        .run_commands(
            "git clone --depth 1 --branch b9354 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp",
            "mkdir -p /opt/llama-release",
            "python -c \"from urllib.request import urlretrieve; "
            "urlretrieve('https://github.com/ggml-org/llama.cpp/releases/download/b13041/"
            "llama-b13041-bin-ubuntu-cuda-12.8-x64.tar.gz', '/tmp/llama-cuda.tar.gz')\"",
            "echo '59833dd1371f6c125420658287d23116eac05ea3ef35ae78e86f4b2b5f5a5b34  "
            "/tmp/llama-cuda.tar.gz' | sha256sum -c -",
            "tar -xzf /tmp/llama-cuda.tar.gz -C /opt/llama-release && rm /tmp/llama-cuda.tar.gz",
        )
        .pip_install("torch==2.10.0", index_url="https://download.pytorch.org/whl/cpu")
        .pip_install("transformers>=4.57,<5", "safetensors", "sentencepiece", "protobuf", "pydantic")
        .add_local_dir(
            Path(__file__).resolve().parent / "judge-simulation/artifacts/checkpoint-900",
            ADAPTER_PATH, copy=True,
        )
        .run_function(prepare_gguf, timeout=600, memory=4096)
    )
    app.function(
        image=cuda_image, gpu=CUDA_GPU, cpu=2, memory=8192, secrets=[secret],
        min_containers=0, max_containers=1, scaledown_window=60, timeout=100,
    )(modal.web_server(8000, startup_timeout=100)(serve_cuda))
elif CPU_MODE:
    cpu_image = (
        image.apt_install("git", "cmake", "build-essential")
        .run_commands(
            "git clone --depth 1 --branch b9354 https://github.com/ggml-org/llama.cpp.git /opt/llama.cpp",
            "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DCMAKE_BUILD_TYPE=Release "
            "-DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF",
            "cmake --build /opt/llama.cpp/build --target llama-server --parallel 4",
        )
        .run_function(prepare_gguf, timeout=600, memory=4096)
        .run_commands(
            "mkdir -p /opt/llama-release",
            "python -c \"from urllib.request import urlretrieve; "
            "urlretrieve('https://github.com/ggml-org/llama.cpp/releases/download/b9354/"
            "llama-b9354-bin-ubuntu-x64.tar.gz', '/tmp/llama-release.tar.gz')\"",
            "echo 'aa6195414b139b28591a8b207f2db9fcde2bb5791e8c694bdf450cff7ef87d02  "
            "/tmp/llama-release.tar.gz' | sha256sum -c -",
            "tar -xzf /tmp/llama-release.tar.gz -C /opt/llama-release",
        )
    )
    app.function(
        image=cpu_image, cpu=(8, 8), memory=(8192, 10240), secrets=[secret],
        min_containers=0, max_containers=1, scaledown_window=15, timeout=145,
    )(modal.web_server(8000, startup_timeout=100)(serve_cpu))
else:
    app.cls(
        image=image, gpu="L4", cpu=2, memory=8192, secrets=[secret],
        min_containers=0, max_containers=1, scaledown_window=15, startup_timeout=100, timeout=100,
    )(JudgeModel)
