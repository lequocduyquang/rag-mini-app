from app.services.documents import split_document


def test_law_is_split_by_article(tmp_path):
    from tests.conftest import LAW
    path = tmp_path / "luat.md"
    path.write_text(LAW, encoding="utf-8")
    chunks = split_document(path, chunk_size=500, chunk_overlap=50)
    assert [c.section for c in chunks] == ["Điều 1. Phạm vi điều chỉnh", "Điều 2. Mức phạt vượt đèn đỏ", "Điều 3. Tuổi kết hôn"]
    assert chunks[0].title == "Luật Thử nghiệm 2024"
    assert chunks[1].context.startswith("Luật Thử nghiệm 2024. Điều 2. Mức phạt vượt đèn đỏ\n")
    assert all("QUỐC HỘI" not in c.text for c in chunks)          # bỏ phần mở đầu trước Điều 1


def test_plain_document_keeps_whole_text(tmp_path):
    path = tmp_path / "ghi-chu.txt"
    path.write_text("Một đoạn văn bình thường, không có Điều nào.", encoding="utf-8")
    [chunk] = split_document(path, chunk_size=500, chunk_overlap=50)
    assert chunk.section == "" and chunk.title == "ghi-chu"


def test_long_article_is_split_and_keeps_heading(tmp_path):
    path = tmp_path / "dai.md"
    path.write_text("# Luật dài\nĐiều 1. Rất dài\n" + "Câu khá dài để cắt. " * 200, encoding="utf-8")
    chunks = split_document(path, chunk_size=300, chunk_overlap=30)
    assert len(chunks) > 1 and all(c.section == "Điều 1. Rất dài" for c in chunks)
