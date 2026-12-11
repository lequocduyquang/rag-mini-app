"""Bộ não viết câu trả lời: Qwen chạy ngay trên máy (GPU nếu có, không thì CPU)."""
import threading
from typing import Protocol

Message = dict[str, str]   # {"role": "system" | "user", "content": "..."}


class LLM(Protocol):
    name: str

    def generate(self, messages: list[Message]) -> str: ...


class LocalLLM:
    def __init__(self, model: str, max_new_tokens: int = 384):
        self.name = model
        self._model_name = model
        self._max_new_tokens = max_new_tokens
        self._loaded = None
        self._lock = threading.Lock()   # một model trong RAM: mỗi lúc chỉ trả lời một câu

    def _load(self):
        if self._loaded is None:        # nạp lần đầu dùng, để app khởi động nhanh
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            on_gpu = torch.cuda.is_available()
            model = AutoModelForCausalLM.from_pretrained(
                self._model_name, dtype=torch.float16 if on_gpu else torch.float32
            ).to("cuda" if on_gpu else "cpu")
            self._loaded = (AutoTokenizer.from_pretrained(self._model_name), model)
        return self._loaded

    def generate(self, messages: list[Message]) -> str:
        with self._lock:
            tokenizer, model = self._load()
            # TODO 6: cho Qwen viết câu trả lời (giống hàm hoi_local của bài 03).
            # - tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
            #   return_tensors="pt").to(model.device)
            # - model.generate(**inputs, max_new_tokens=self._max_new_tokens, do_sample=False)
            # - Chỉ lấy phần token mới: bỏ inputs["input_ids"].shape[-1] token đầu của output[0]
            # - tokenizer.decode(..., skip_special_tokens=True).strip()
            raise NotImplementedError("TODO 6: LocalLLM.generate")
