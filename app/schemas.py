"""Hình dạng dữ liệu vào và ra của API (Pydantic)."""
from pydantic import BaseModel, Field

from app.services.rag import Answer, Collection


class AskRequest(BaseModel):
    # TODO 7: thêm kiểm tra bằng Field (giống bài 04): câu hỏi dài 1 đến 1000 ký tự, k từ 1 đến 10.
    # Sai thì FastAPI tự trả 422, chưa tốn công tìm kiếm.
    question: str
    collection_id: str = "luat"
    k: int | None = None


class SourceOut(BaseModel):
    source: str
    title: str
    section: str
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    llm: str
    sources: list[SourceOut]

    @classmethod
    def from_answer(cls, answer: Answer) -> "AskResponse":
        sources = [SourceOut(source=s.chunk.source, title=s.chunk.title, section=s.chunk.section,
                             text=s.chunk.text, score=round(s.score, 4)) for s in answer.sources]
        return cls(answer=answer.text, llm=answer.llm, sources=sources)


class CollectionOut(BaseModel):
    id: str
    name: str
    files: list[str]
    chunks: int | None = Field(description="Số đoạn; null nếu bộ này chưa được mã hoá lần nào")

    @classmethod
    def from_collection(cls, collection: Collection) -> "CollectionOut":
        chunks = len(collection.store.chunks) if collection.store else None
        return cls(id=collection.id, name=collection.name, files=collection.file_names, chunks=chunks)
