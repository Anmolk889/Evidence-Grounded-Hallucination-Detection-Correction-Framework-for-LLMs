"""Model-agnostic LLM interface.

Providers
---------
* ``ollama``            - local models served by Ollama
* ``huggingface``       - local Transformers models (e.g. Qwen/Qwen3-4B-Instruct-2507)
* ``openai_compatible`` - Groq, OpenAI, vLLM, LM Studio ... (any /chat/completions API)
* ``mock``              - offline canned-answer stub for tests and the zero-dependency demo

New providers only need to subclass :class:`BaseLLM` and be registered in ``PROVIDERS``.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional

import requests

from app.config import Settings, get_settings
from app.utils.helpers import extract_json, get_logger

logger = get_logger(__name__)

# Task markers let the offline MockLLM recognise what a prompt is asking for.
TASK_GENERATE = "[TASK:GENERATE]"
TASK_EXTRACT = "[TASK:EXTRACT_CLAIMS]"
TASK_DETECT = "[TASK:DETECT]"
TASK_VERIFY = "[TASK:VERIFY]"
TASK_CORRECT = "[TASK:CORRECT]"


class LLMError(RuntimeError):
    """Raised when an LLM backend is unavailable or returns an unusable reply."""


class BaseLLM(ABC):
    provider = "base"

    def __init__(self, model: str = "", temperature: float = 0.2, max_tokens: int = 512, timeout: int = 120):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}" if self.model else self.provider

    @property
    def is_real(self) -> bool:
        """True for real language models (False for the offline mock)."""
        return True

    @abstractmethod
    def generate(self, prompt: str, system: Optional[str] = None, max_tokens: Optional[int] = None, temperature: Optional[float] = None) -> str:
        """Return the model completion for ``prompt`` or raise :class:`LLMError`."""

    def is_available(self) -> bool:
        return True

    def generate_json(self, prompt: str, system: Optional[str] = None, **kwargs: Any) -> Any:
        """Generate and parse JSON. Returns None if the reply is not valid JSON."""
        try:
            return extract_json(self.generate(prompt, system=system, **kwargs))
        except LLMError:
            return None


class OllamaLLM(BaseLLM):
    provider = "ollama"

    def __init__(self, model: str = "qwen3.5:4b", base_url: str = "http://localhost:11434", **kw: Any):
        super().__init__(model=model, **kw)
        self.base_url = base_url.rstrip("/")

    def is_available(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
            requested = self.model if ":" in self.model else self.model + ":latest"
            ok = any(n == requested for n in names)
            if not ok:
                logger.warning("Ollama is running but model '%s' is not pulled. Run: ollama pull %s", self.model, self.model)
            return ok
        except Exception as exc:
            logger.warning("Ollama unavailable at %s (%s)", self.base_url, exc)
            return False

    def generate(self, prompt, system=None, max_tokens=None, temperature=None):
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature if temperature is None else temperature, "num_predict": max_tokens or self.max_tokens},
        }
        if self.model.startswith(("qwen3.5", "qwen3.6", "qwen3.8")):
            payload["think"] = False
            payload["options"]["num_ctx"] = 8192
        try:
            r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            r.raise_for_status()
            return (r.json().get("message", {}).get("content") or "").strip()
        except Exception as exc:
            raise LLMError(f"Ollama request failed ({exc}). Is `ollama serve` running and is '{self.model}' pulled?") from exc


class HFLocalLLM(BaseLLM):
    provider = "huggingface"

    def __init__(self, model: str = "Qwen/Qwen3-4B-Instruct-2507", device: str = "auto", **kw: Any):
        super().__init__(model=model, **kw)
        self.device = device
        self._tok = None
        self._model = None

    def is_available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401

            return True
        except Exception as exc:
            logger.warning("Transformers/torch not importable (%s)", exc)
            return False

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model)
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            kwargs: Dict[str, Any] = {"torch_dtype": dtype}
            if self.device == "auto" and torch.cuda.is_available():
                kwargs["device_map"] = "auto"
            self._model = AutoModelForCausalLM.from_pretrained(self.model, **kwargs)
            if self.device not in ("auto",) or not torch.cuda.is_available():
                self._model.to("cpu" if self.device == "auto" else self.device)
            self._model.eval()
        except Exception as exc:
            self._model = None
            raise LLMError(f"Could not load Hugging Face model '{self.model}': {exc}") from exc

    def generate(self, prompt, system=None, max_tokens=None, temperature=None):
        self._load()
        import torch

        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        try:
            text = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **({"enable_thinking": False} if self.model.startswith("Qwen/Qwen3-") and "Instruct" not in self.model else {}))
        except Exception:
            text = (system + "\n\n" if system else "") + prompt
        inputs = self._tok(text, return_tensors="pt").to(self._model.device)
        temp = self.temperature if temperature is None else temperature
        gen_kwargs = {"max_new_tokens": max_tokens or self.max_tokens, "do_sample": temp > 0, "pad_token_id": self._tok.eos_token_id}
        if temp > 0:
            gen_kwargs["temperature"] = temp
        try:
            with torch.no_grad():
                out = self._model.generate(**inputs, **gen_kwargs)
        except Exception as exc:
            raise LLMError(f"HF generation failed: {exc}") from exc
        return self._tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class OpenAICompatibleLLM(BaseLLM):
    provider = "openai_compatible"

    def __init__(self, model: str, base_url: str, api_key: str = "", **kw: Any):
        super().__init__(model=model, **kw)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def is_available(self) -> bool:
        if not self.api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            logger.warning("No API key configured for %s (set OPENAI_API_KEY in .env)", self.base_url)
            return False
        return True

    def generate(self, prompt, system=None, max_tokens=None, temperature=None):
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if "api.groq.com" in self.base_url and self.model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"):
            budget = payload.pop("max_tokens")
            payload["reasoning_effort"] = "none" if self.model.startswith("qwen/") else "low"
            payload["max_completion_tokens"] = budget if self.model.startswith("qwen/") else budget + 1024
        try:
            r = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=self.timeout)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            raise LLMError(f"OpenAI-compatible request to {self.base_url} failed: {exc}") from exc


# --- offline stub --------------------------------------------------------------------------------
_MOCK_ANSWERS = [
    (("einstein",), "Albert Einstein was born in Ulm, Germany in 1878 and received the Nobel Prize in Physics in 1921 for his theory of relativity. He published the special theory of relativity in 1905."),
    (("penicillin", "fleming"), "Penicillin was discovered by Alexander Fleming in 1928 at St Mary's Hospital in London. Fleming won the Nobel Prize in Chemistry in 1945."),
    (("curie",), "Marie Curie was born in Paris in 1867 and won two Nobel Prizes, in Physics and in Chemistry. She died in 1934."),
    (("eiffel",), "The Eiffel Tower is located in Paris and was completed in 1899. It is made of wrought iron."),
    (("python",), "Python was created by Guido van Rossum and first released in 1991. It is named after the snake."),
    (("apollo", "moon"), "Apollo 11 landed on the Moon on 20 July 1969. Buzz Aldrin was the first person to walk on the Moon."),
    (("newton",), "Isaac Newton was born in 1643 in England and published the Principia in 1687. He died in 1750."),
    (("everest",), "Mount Everest is about 9,100 metres tall. It was first climbed by Edmund Hillary and Tenzing Norgay in 1963."),
]


class MockLLM(BaseLLM):
    """Offline stub. It only answers ``[TASK:GENERATE]`` prompts, using a tiny canned table whose answers
    deliberately contain a few errors so the detection/correction pipeline has something to find.
    For every other task it returns an empty string, which makes each module use its rule-based fallback.
    It is NOT a language model and must not be used for real evaluation of generation quality."""

    provider = "mock"

    def __init__(self, **kw: Any):
        super().__init__(model="offline-demo", **kw)

    @property
    def is_real(self) -> bool:
        return False

    def generate(self, prompt, system=None, max_tokens=None, temperature=None):
        if TASK_GENERATE not in prompt:
            return ""
        m = re.search(r"Question:\s*(.*)", prompt, flags=re.S)
        question = (m.group(1) if m else prompt).lower()
        for keys, answer in _MOCK_ANSWERS:
            if any(k in question for k in keys):
                return answer
        return "I do not have enough reliable information to answer that question."


class FallbackLLM(BaseLLM):
    """Wraps a primary LLM; if it fails, transparently uses the fallback and records why."""

    def __init__(self, primary: BaseLLM, fallback: BaseLLM):
        super().__init__(model=primary.model, temperature=primary.temperature, max_tokens=primary.max_tokens, timeout=primary.timeout)
        self.primary = primary
        self.fallback = fallback
        self.using_fallback = False
        self.fallback_reason = ""
        self.provider = primary.provider

    @property
    def name(self) -> str:
        return self.fallback.name + " (fallback)" if self.using_fallback else self.primary.name

    @property
    def is_real(self) -> bool:
        return not self.using_fallback and self.primary.is_real

    def is_available(self) -> bool:
        return self.primary.is_available()

    def generate(self, prompt, system=None, max_tokens=None, temperature=None):
        if not self.using_fallback:
            try:
                return self.primary.generate(prompt, system, max_tokens, temperature)
            except LLMError as exc:
                self.using_fallback = True
                self.fallback_reason = str(exc)
                logger.warning("Primary LLM failed; switching to offline fallback: %s", exc)
        return self.fallback.generate(prompt, system, max_tokens, temperature)


def _make_ollama(s: Settings) -> BaseLLM:
    c = s.llm
    return OllamaLLM(model=c.ollama.model, base_url=c.ollama.base_url, temperature=c.temperature, max_tokens=c.max_tokens, timeout=c.timeout)


def _make_hf(s: Settings) -> BaseLLM:
    c = s.llm
    model = c.huggingface.demo_model if s.demo_mode and c.huggingface.demo_model else c.huggingface.model
    return HFLocalLLM(model=model, device=c.huggingface.device, temperature=c.temperature, max_tokens=c.max_tokens, timeout=c.timeout)


def _make_openai(s: Settings) -> BaseLLM:
    c = s.llm
    o = c.openai_compatible
    return OpenAICompatibleLLM(model=o.model, base_url=o.base_url, api_key=o.api_key, temperature=c.temperature, max_tokens=c.max_tokens, timeout=c.timeout)


def _make_mock(s: Settings) -> BaseLLM:
    return MockLLM(temperature=s.llm.temperature, max_tokens=s.llm.max_tokens)


PROVIDERS: Dict[str, Callable[[Settings], BaseLLM]] = {
    "ollama": _make_ollama,
    "huggingface": _make_hf,
    "hf": _make_hf,
    "openai_compatible": _make_openai,
    "openai": _make_openai,
    "groq": _make_openai,
    "mock": _make_mock,
}


def register_provider(name: str, factory: Callable[[Settings], BaseLLM]) -> None:
    """Plug in a new LLM backend without touching the rest of the framework."""
    PROVIDERS[name.lower()] = factory


def build_llm(settings: Optional[Settings] = None, provider: Optional[str] = None, check_available: bool = True) -> BaseLLM:
    """Create the configured LLM. Falls back to :class:`MockLLM` (with a warning) when the provider is unavailable
    and ``llm.fallback_to_mock`` is true; otherwise raises :class:`LLMError`."""
    settings = settings or get_settings()
    name = (provider or settings.llm.provider).lower()
    if name not in PROVIDERS:
        raise LLMError(f"Unknown LLM provider '{name}'. Available: {sorted(PROVIDERS)}")
    llm = PROVIDERS[name](settings)
    if name == "mock":
        return llm
    if check_available and not llm.is_available():
        if settings.llm.fallback_to_mock:
            wrapper = FallbackLLM(llm, _make_mock(settings))
            wrapper.using_fallback = True
            wrapper.fallback_reason = f"Provider '{name}' is not available"
            logger.warning("LLM provider '%s' unavailable -> using offline MockLLM (demo answers only).", name)
            return wrapper
        raise LLMError(f"LLM provider '{name}' is not available and fallback_to_mock is disabled.")
    if settings.llm.fallback_to_mock:
        return FallbackLLM(llm, _make_mock(settings))
    return llm


def build_generation_prompt(query: str) -> str:
    return f"{TASK_GENERATE}\nAnswer the question concisely and factually in 2-4 sentences.\nQuestion: {query}"
