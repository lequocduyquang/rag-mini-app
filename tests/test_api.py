def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "llm": "fake-llm"}


def test_list_collections(client):
    body = client.get("/api/collections").json()
    assert [c["id"] for c in body] == ["luat", "quy-che"]
    assert body[0]["chunks"] is None                        # chưa hỏi thì chưa mã hoá


def test_ask_returns_answer_and_sources(client):
    r = client.post("/api/ask", json={"question": "Bao nhiêu tuổi thì được kết hôn?", "k": 1})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Câu trả lời giả [1]"
    assert body["sources"][0]["section"] == "Điều 3. Tuổi kết hôn"


def test_ask_validates_input(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "hỏi", "k": 99}).status_code == 422
    assert client.post("/api/ask", json={"question": "hỏi", "k": 0}).status_code == 422
    assert client.post("/api/ask", json={"question": "x" * 1001}).status_code == 422


def test_ask_unknown_collection_is_404(client):
    r = client.post("/api/ask", json={"question": "hỏi", "collection_id": "khong-co"})
    assert r.status_code == 404


def test_upload_then_ask(client):
    files = [("files", ("noi-quy.txt", "Nhân viên được nghỉ phép 15 ngày mỗi năm.".encode(), "text/plain"))]
    r = client.post("/api/collections", files=files)
    assert r.status_code == 201
    created = r.json()
    assert created["files"] == ["noi-quy.txt"] and created["chunks"] == 1
    r = client.post("/api/ask", json={"question": "Nghỉ phép mấy ngày?", "collection_id": created["id"]})
    sources = r.json()["sources"]
    assert sources[0]["source"] == "noi-quy.txt"
    assert len(sources) == 1        # kho chỉ có 1 đoạn dù k mặc định là 2: phải bỏ kết quả -1 của FAISS


def test_upload_rejects_bad_type(client):
    r = client.post("/api/collections", files=[("files", ("virus.exe", b"x", "application/octet-stream"))])
    assert r.status_code == 400


def test_upload_rejects_empty_document(client):
    r = client.post("/api/collections", files=[("files", ("rong.txt", b"", "text/plain"))])
    assert r.status_code == 422


def test_ui_is_mounted(client):
    assert client.get("/", follow_redirects=False).headers["location"] == "/ui"
    assert client.get("/ui/").status_code == 200
