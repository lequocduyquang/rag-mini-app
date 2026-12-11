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
        # TODO 2: mã hoá theo đúng cách của họ e5.
        # - Câu hỏi thêm tiền tố "query: ", tài liệu thêm "passage: "
        # - self._model.encode(..., normalize_embeddings=True, batch_size=32) để mỗi vector dài 1
        # - FAISS cần float32: .astype("float32")
        raise NotImplementedError("TODO 2: E5Embedder.encode")
