"""Swappable LLM backends.

The fine-tuned LLaMA 3 8B (QLoRA) can be plugged in two ways:
  * `OpenAICompatLLM` - serve the merged model or base+adapter with vLLM / Ollama / TGI / LM Studio
    (all expose /v1/chat/completions). Recommended: keeps the GPU process separate from the API.
  * `HFLocalLLM` - load base model in 4-bit + PEFT adapter in-process with transformers.

`None` as backend means the judge agent falls back to its deterministic template, so the whole
pipeline runs (and is testable) before the fine-tuned model is ready.
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLMBackend(ABC):
    name = "base"

    @abstractmethod
    def _complete(self, system: str, user: str, max_tokens: int, temperature: float) -> str: ...

    def complete(self, system: str, user: str, max_tokens: int = 1500, temperature: float = 0.2,
                 retries: int = 2) -> str:
        """REL-1: retry a failed call at most `retries` times, then raise a clear error."""
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return self._complete(system, user, max_tokens, temperature)
            except Exception as e:  # noqa: BLE001
                last = e
                log.warning("LLM call failed (attempt %d/%d): %s", attempt + 1, retries + 1, e)
                time.sleep(min(2 ** attempt, 4))
        raise LLMError(f"LLM backend '{self.name}' failed after {retries + 1} attempts: {last}")


class OpenAICompatLLM(LLMBackend):
    name = "openai-compatible"

    def __init__(self, base_url: str, model: str, api_key: str = "not-needed", timeout_s: float = 120):
        import httpx

        self.model = model
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s,
                                   headers={"Authorization": f"Bearer {api_key}"})
        self.name = f"openai-compatible:{model}"

    def _complete(self, system, user, max_tokens, temperature):
        return self._chat(system, user, max_tokens, temperature)

    def complete_structured(self, system, user, schema: dict, max_tokens: int) -> str:
        try:
            return self._chat(
                system, user, max_tokens, 0.1,
                # OpenAI-standard structured output: enforced by both llama.cpp and vLLM
                # (the llama.cpp-only {"type": "json_object", "schema": ...} form is ignored by vLLM)
                response_format={"type": "json_schema", "json_schema": {"name": "ruling", "schema": schema}},
                repeat_penalty=1.12,
                repeat_last_n=128,
            )
        except Exception as exc:
            log.warning("Structured completion failed: %s", exc)
            raise LLMError("The model could not complete a structured ruling.") from exc

    def _chat(self, system, user, max_tokens, temperature, **options):
        request = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            **options,
        }
        r = self.client.post("/chat/completions", json=request)
        # llama.cpp accepts connections before its startup work has completed.
        deadline = time.monotonic() + 30
        while r.status_code == 503 and "loading model" in r.text.lower() and time.monotonic() < deadline:
            time.sleep(2)
            r = self.client.post("/chat/completions", json=request)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]


class HFLocalLLM(LLMBackend):
    """LLaMA 3 8B Instruct in 4-bit with an optional QLoRA adapter. Needs a CUDA GPU (~6 GB)."""

    def __init__(self, base_model: str, adapter_path: str = ""):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.tok = AutoTokenizer.from_pretrained(base_model)
        model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb, device_map="auto")
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        self.model = model.eval()
        self.name = f"hf:{base_model}" + (f"+{adapter_path}" if adapter_path else "")

    def _complete(self, system, user, max_tokens, temperature):
        import torch

        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                      temperature=max(temperature, 1e-5), top_p=0.9,
                                      eos_token_id=[self.tok.eos_token_id,
                                                    self.tok.convert_tokens_to_ids("<|eot_id|>")])
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class StaticLLM(LLMBackend):
    """Returns canned responses in order. For tests."""

    name = "static"

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def _complete(self, system, user, max_tokens, temperature):
        self.calls.append((system, user))
        if not self.responses:
            raise LLMError("no more canned responses")
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def make_llm(settings) -> LLMBackend | None:
    kind = settings.llm_backend.lower()
    if kind in ("rule", "none", "template", ""):
        return None
    if kind in ("openai", "vllm", "ollama", "tgi"):
        return OpenAICompatLLM(settings.llm_base_url, settings.llm_model, settings.llm_api_key, settings.llm_timeout_s)
    if kind == "hf":
        return HFLocalLLM(settings.hf_base_model, settings.hf_adapter_path)
    raise ValueError(f"unknown LLM backend {settings.llm_backend!r}")
