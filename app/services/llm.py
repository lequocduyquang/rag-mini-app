"""Bộ não viết câu trả lời: OpenAI nếu có key, không thì model nhỏ chạy trên máy."""
import threading
from typing import Protocol

from app.config import Settings

Message = dict[str, str]   # {"role": "system" | "user", "content": "..."}


class LLM(Protocol):
    name: str

    def generate(self, messages: list[Message]) -> str: ...


class OpenAILLM:
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI
        self.name = f"OpenAI {model}"
        self._model = model
        self._client = OpenAI(api_key=api_key)

    def generate(self, messages: list[Message]) -> str:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n".join(m["content"] for m in messages if m["role"] == "user")
        response = self._client.responses.create(model=self._model, instructions=system, input=user)
        return response.output_text.strip()


class LocalLLM:
    def __init__(self, model: str, max_new_tokens: int = 384):
        self.name = f"{model} (chạy trên máy)"
        self._model_name = model
        self._max_new_tokens = max_new_tokens
        self._loaded = None
        self._lock = threading.Lock()   # model nhỏ trên CPU: mỗi lúc chỉ trả lời một câu

    def _load(self):
        if self._loaded is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._loaded = (AutoTokenizer.from_pretrained(self._model_name),
                            AutoModelForCausalLM.from_pretrained(self._model_name))
        return self._loaded

    def generate(self, messages: list[Message]) -> str:
        with self._lock:
            tokenizer, model = self._load()
            inputs = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(model.device)
            output = model.generate(**inputs, max_new_tokens=self._max_new_tokens, do_sample=False)
            new_tokens = output[0][inputs["input_ids"].shape[-1]:]
            return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def create_llm(settings: Settings) -> LLM:
    if settings.openai_api_key:
        return OpenAILLM(settings.openai_api_key, settings.openai_model)
    return LocalLLM(settings.local_model)
