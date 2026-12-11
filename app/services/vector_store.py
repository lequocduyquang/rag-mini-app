"""Kho vector FAISS kèm danh sách đoạn, lưu và nạp lại được."""
import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from app.services.documents import Chunk
from app.services.embeddings import Embedder


class VectorStore:
    def __init__(self, index: faiss.Index, chunks: list[Chunk]):
        if index.ntotal != len(chunks):
            raise ValueError("Số vector và số đoạn lệch nhau")
        self._index = index
        self.chunks = chunks

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorStore":
        if not chunks:
            raise ValueError("Không có đoạn chữ nào để đưa vào kho")
        # TODO 3: dựng kho FAISS.
        # - Mã hoá chunk.context của mọi đoạn (đây là tài liệu, không phải câu hỏi)
        # - Tạo faiss.IndexFlatIP với số chiều = số cột của ma trận vector, rồi add vào
        # - return cls(index, chunks)
        raise NotImplementedError("TODO 3: VectorStore.build")

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        # TODO 4: tìm k đoạn gần nhất.
        # - self._index.search(query_vector, k) trả về (điểm, vị trí), mỗi thứ là ma trận 1 hàng
        # - Ghép thành list (self.chunks[vị trí], float(điểm)); bỏ các vị trí -1 (kho ít hơn k đoạn)
        raise NotImplementedError("TODO 4: VectorStore.search")

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / "index.faiss"))
        chunks = [asdict(c) for c in self.chunks]
        (directory / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        index = faiss.read_index(str(directory / "index.faiss"))
        chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        return cls(index, [Chunk(**c) for c in chunks])
