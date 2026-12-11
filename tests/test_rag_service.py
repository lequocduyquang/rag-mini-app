import pytest

from app.services.rag import CollectionNotFoundError


def test_builtin_collections_are_discovered(service):
    assert [c.id for c in service.list_collections()] == ["luat", "quy-che"]


def test_ask_retrieves_the_right_article(service, llm):
    answer = service.ask("luat", "Xe máy vượt đèn đỏ bị phạt bao nhiêu?", k=1)
    assert answer.text == "Câu trả lời giả [1]" and answer.llm == "fake-llm"
    assert answer.sources[0].chunk.section == "Điều 2. Mức phạt vượt đèn đỏ"
    system, user = llm.prompts[-1]
    assert system["role"] == "system" and "[1] Luật Thử nghiệm 2024. Điều 2" in user["content"]
    assert user["content"].endswith("CÂU HỎI: Xe máy vượt đèn đỏ bị phạt bao nhiêu?")


def test_store_is_cached_on_disk(settings, service, llm):
    service.ask("quy-che", "phúc khảo", k=1)
    assert len(list(settings.cache_dir.glob("quy-che-*/index.faiss"))) == 1
    from tests.conftest import FakeEmbedder
    from app.services.rag import RAGService
    fresh = RAGService(settings, FakeEmbedder(), llm)
    assert fresh.get_collection("quy-che").store.chunks[0].source == "phuc-khao.md"


def test_documents_and_questions_use_different_prefix(settings, llm):
    from app.services.rag import RAGService
    from tests.conftest import FakeEmbedder
    embedder = FakeEmbedder()
    RAGService(settings, embedder, llm).ask("quy-che", "phúc khảo", k=1)
    assert embedder.calls == [False, True]      # dựng kho: tài liệu (passage), rồi mới mã hoá câu hỏi (query)


def test_unknown_collection_raises(service):
    with pytest.raises(CollectionNotFoundError):
        service.ask("khong-co", "hỏi gì đó")


def test_uploaded_collections_are_capped(settings, service, tmp_path):
    settings.max_uploaded_collections = 2
    doc = tmp_path / "a.txt"
    doc.write_text("nội dung", encoding="utf-8")
    ids = [service.create_collection([doc], ["a.txt"]).id for _ in range(3)]
    listed = [c.id for c in service.list_collections()]
    assert ids[0] not in listed and ids[1] in listed and ids[2] in listed
