import numpy as np

from app.services.llm import LocalLLM


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return FakeBatch({"input_ids": np.array([[11, 12, 13]]), "attention_mask": np.array([[1, 1, 1]])})

    def decode(self, tokens, skip_special_tokens=False):
        assert skip_special_tokens, "Nhớ skip_special_tokens=True để bỏ <|im_end|>"
        return {(21, 22): "  Phạt 4 triệu [1].\n"}[tuple(tokens)]


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeModel:
    device = "cpu"

    def generate(self, **kwargs):
        assert "input_ids" in kwargs and "attention_mask" in kwargs, "Truyền cả dict vào generate: generate(**inputs)"
        assert kwargs.get("do_sample") is False, "Tắt lấy mẫu ngẫu nhiên: do_sample=False"
        return [[11, 12, 13, 21, 22]]          # câu hỏi (3 token) + câu trả lời (2 token)


def test_local_llm_returns_only_new_tokens():
    llm = LocalLLM("fake")
    tokenizer = FakeTokenizer()
    llm._loaded = (tokenizer, FakeModel())
    messages = [{"role": "user", "content": "Phạt bao nhiêu?"}]
    assert llm.generate(messages) == "Phạt 4 triệu [1]."
    sent, kwargs = tokenizer.calls[0]
    assert sent == messages and kwargs["add_generation_prompt"] is True
