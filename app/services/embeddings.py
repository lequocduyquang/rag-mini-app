"""Mã hoá câu thành vector."""
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        """Trả về ma trận float32 (số câu, số chiều), mỗi hàng dài 1."""
        ...


class E5Embedder:
    """Họ e5 cần tiền tố "query: " cho câu hỏi và "passage: " cho tài liệu."""

    def __init__(self, model_name: str):
        self.name = model_name
        self._model = None

    def encode(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        if self._model is None:                       # nạp lần đầu dùng, để app khởi động nhanh
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.name)
        prefix = "query: " if is_query else "passage: "
        vectors = self._model.encode([prefix + t for t in texts], normalize_embeddings=True, batch_size=32)
        return vectors.astype("float32")
