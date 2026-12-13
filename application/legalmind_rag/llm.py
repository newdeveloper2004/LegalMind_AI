"""LLM back-end for the LegalMind agent: the model server on Kaggle (notebooks/legalmind_server_kaggle.ipynb).

The server speaks the OpenAI chat API and serves two models:
  * "legalmind"  base + PakLex LoRA: answers and rulings (the fine-tuned behaviour)
  * "base"       Llama 3 8B Instruct without the LoRA: helper jobs (rewriting follow-ups, scope check)

Settings (environment or PUT /api/config): LEGALMIND_LLM_URL (".../v1"), LEGALMIND_LLM_KEY,
LEGALMIND_LLM_MODEL (default "legalmind"), LEGALMIND_BASE_MODEL (default "base").
Without a URL, MockLLM answers from the sources so the pipeline and UI can be tested offline.
"""

import json
import os
import re

import requests


class LLMError(RuntimeError):
    pass


class OpenAICompatLLM:
    def __init__(self, base_url, api_key="none", model="legalmind", base_model="base", timeout=300):
        self.base_url = base_url.rstrip("/")
        self.key, self.model, self.base_model, self.timeout = api_key, model, base_model, timeout
        self.name = f"{model} @ {self.base_url}"

    def _headers(self):
        return {"Authorization": f"Bearer {self.key}"}

    def _body(self, system, user, max_tokens, temperature, model, stream):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        body = {"model": model or self.model, "messages": msgs, "max_tokens": max_tokens,
                "temperature": temperature, "stream": stream}
        # llama.cpp serves one model and ignores the name: switch the LoRA off per request for the "base" helper jobs
        if model == self.base_model and os.environ.get("LEGALMIND_BASE_LORA_OFF") == "1":
            body["lora"] = [{"id": 0, "scale": 0.0}]
        return body

    def chat(self, system, user, max_tokens=700, temperature=0.0, model=None):
        try:
            r = requests.post(f"{self.base_url}/chat/completions", headers=self._headers(), timeout=self.timeout,
                              json=self._body(system, user, max_tokens, temperature, model, False))
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except requests.RequestException as e:
            raise LLMError(f"model server not reachable: {e}") from e

    def stream(self, system, user, max_tokens=700, temperature=0.0, model=None):
        """Yields text pieces as the model writes them (server-sent events)."""
        try:
            with requests.post(f"{self.base_url}/chat/completions", headers=self._headers(), timeout=self.timeout,
                               json=self._body(system, user, max_tokens, temperature, model, True), stream=True) as r:
                r.raise_for_status()
                for line in r.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    piece = json.loads(data)["choices"][0].get("delta", {}).get("content")
                    if piece:
                        yield piece
        except requests.RequestException as e:
            raise LLMError(f"model server not reachable: {e}") from e

    def health(self):
        try:
            r = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=8)
            r.raise_for_status()
            return {"online": True, "models": [m["id"] for m in r.json().get("data", [])]}
        except Exception as e:  # noqa: BLE001
            return {"online": False, "error": f"{type(e).__name__}: {str(e)[:120]}"}


class MockLLM:
    """No model: quotes the first source. Lets the pipeline and the UI run before the Kaggle server is up."""
    name = "mock (no model connected)"
    model, base_model = "mock", "mock"

    LEGAL_WORDS = re.compile(r"law|legal|court|rent|landlord|tenant|evict|bail|arrest|police|contract|agreement|"
                             r"divorce|khula|marri|wage|salary|employ|property|land|inherit|crime|punish|right|"
                             r"constitution|section|article|fir|case|judge|appeal|petition|tax|fine|arrears", re.I)

    def chat(self, system, user, max_tokens=700, temperature=0.0, model=None):
        if model == self.base_model:
            m = re.search(r"FOLLOW-UP QUESTION:\s*(.+)", user, re.S)
            m = m or re.search(r"(?:NEW MESSAGE|FOLLOW-UP QUESTION):\s*(.+)", user, re.S)
            if m:      # rewrite: the mock cannot understand context, so it keeps the question unchanged
                return m.group(1).strip()
            return "LEGAL" if self.LEGAL_WORDS.search(user) else "OTHER"     # scope guard
        if "CASE FACTS:" in user:
            return ("Findings of fact: (mock) The facts are as stated.\n\nApplicable law: (mock)\n\n"
                    "Reasoning: (mock) No model is connected.\n\nVerdict: Petition Dismissed\n\nRemedy: (mock)")
        m = re.search(r"\[1\] (.+?):\n(.+?)(?:\n\n\[2\]|\n\nQUESTION:|$)", user, re.S)
        if not m:
            return "The provided sources do not cover this question, so I cannot answer it from them."
        return f"[MOCK ANSWER, no model connected] According to {m.group(1)}: {' '.join(m.group(2).split()[:50])} ..."

    def stream(self, *a, **kw):
        for w in self.chat(*a, **kw).split(" "):
            yield w + " "

    def health(self):
        return {"online": False, "mock": True, "error": "no model URL set"}


def make(url=None, key=None):
    url = url if url is not None else os.environ.get("LEGALMIND_LLM_URL")
    if not url:
        return MockLLM()
    return OpenAICompatLLM(url, key or os.environ.get("LEGALMIND_LLM_KEY", "none"),
                           os.environ.get("LEGALMIND_LLM_MODEL", "legalmind"),
                           os.environ.get("LEGALMIND_BASE_MODEL", "base"))


from_env = make
