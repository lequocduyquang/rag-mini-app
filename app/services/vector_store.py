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
        vectors = embedder.encode([c.context for c in chunks], is_query=False)
        index = faiss.IndexFlatIP(vectors.shape[1])   # vector dài 1 nên tích vô hướng chính là cosine
        index.add(vectors)
        return cls(index, chunks)

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        scores, ids = self._index.search(query_vector, k)
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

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
