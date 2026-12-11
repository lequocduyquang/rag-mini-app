import numpy as np

from app.services.documents import Chunk
from app.services.embeddings import E5Embedder
from app.services.rag import SYSTEM_PROMPT, RetrievedChunk, build_prompt


class RecordingModel:
    """Giả SentenceTransformer: ghi lại chữ được đưa vào."""
    def __init__(self):
        self.calls = []

    def encode(self, texts, normalize_embeddings=False, **kwargs):
        self.calls.append((texts, normalize_embeddings))
        return np.ones((len(texts), 4), dtype="float64")


def test_e5_adds_prefix_and_normalizes():
    embedder = E5Embedder("fake")
    embedder._model = RecordingModel()
    q = embedder.encode(["Phạt bao nhiêu?"], is_query=True)
    p = embedder.encode(["Điều 7. Mức phạt"], is_query=False)
    assert embedder._model.calls == [(["query: Phạt bao nhiêu?"], True), (["passage: Điều 7. Mức phạt"], True)]
    assert q.dtype == np.float32 and p.shape == (1, 4)


def test_build_prompt_numbers_sources_and_puts_question_last():
    sources = [RetrievedChunk(Chunk("a.md", "Luật A", "Điều 1. X", "Nội dung một"), 0.9),
               RetrievedChunk(Chunk("b.md", "Luật B", "", "Nội dung hai"), 0.5)]
    system, user = build_prompt("Hỏi gì?", sources)
    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    assert user["role"] == "user"
    assert user["content"] == ("TÀI LIỆU:\n[1] Luật A. Điều 1. X\nNội dung một\n\n"
                               "[2] Luật B\nNội dung hai\n\nCÂU HỎI: Hỏi gì?")
