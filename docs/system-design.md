# Thiết kế hệ thống: RAG mini

Tài liệu này mô tả app dưới góc nhìn thiết kế: có những thành phần nào, dữ liệu đi qua chúng ra sao, vì sao chọn cách làm hiện tại, và muốn chạy thật cho nhiều người thì phải đổi gì.

## 1. Mục tiêu và phạm vi

| | |
|---|---|
| **Bài toán** | Hỏi đáp tiếng Việt trên văn bản pháp luật và tài liệu người dùng tải lên. Câu trả lời phải dựa trên tài liệu và ghi nguồn |
| **Người dùng** | Học viên dùng trong một buổi học: vài chục người, chạy trên laptop hoặc Colab |
| **Ràng buộc** | Không cần API key trả phí. Chạy được trên CPU, nhanh hơn nếu có GPU. Cài bằng `pip install` |
| **Ngoài phạm vi** | Đăng nhập, lưu lịch sử hội thoại, nhiều máy chủ, tư vấn pháp lý thật |

## 2. Kiến trúc tổng quan

```mermaid
flowchart LR
    U["Người dùng<br/>trình duyệt"] -->|"chat, tải file"| UI["Gradio UI<br/>/ui"]
    C["Ứng dụng khác<br/>curl, app di động"] -->|"HTTP JSON"| API["FastAPI<br/>/api/*"]

    subgraph Server["Một tiến trình Python (uvicorn)"]
        UI --> SVC["RAGService"]
        API --> SVC
        SVC --> DOC["documents<br/>đọc, cắt theo Điều"]
        SVC --> EMB["E5Embedder<br/>multilingual-e5-small"]
        SVC --> VS["VectorStore<br/>FAISS IndexFlatIP"]
        SVC --> LLM["LocalLLM<br/>Qwen2.5 Instruct"]
    end

    DATA[("data/<br/>luat, quy-che")] --> DOC
    VS <-->|"lưu, nạp"| CACHE[("cache/<br/>index.faiss, chunks.json")]
    HF["Hugging Face Hub"] -.->|"tải model lần đầu"| EMB
    HF -.->|"tải model lần đầu"| LLM
```

Mọi thứ chạy trong **một tiến trình**. Giao diện Gradio và API FastAPI là hai cửa vào khác nhau, cùng gọi một `RAGService`. Model chạy ngay trong tiến trình đó, không gọi dịch vụ AI bên ngoài.

## 3. Các lớp trong code

```mermaid
flowchart TB
    subgraph L1["Lớp giao tiếp"]
        R["api/routes.py"]
        G["ui.py"]
        S["schemas.py"]
    end
    subgraph L2["Lớp nghiệp vụ"]
        RAG["services/rag.py<br/>RAGService"]
    end
    subgraph L3["Lớp hạ tầng"]
        D["documents.py"]
        E["embeddings.py<br/>Embedder (Protocol)"]
        V["vector_store.py"]
        M["llm.py<br/>LLM (Protocol)"]
    end
    CFG["config.py<br/>Settings"]
    MAIN["main.py<br/>create_app()"]

    MAIN --> R & G
    MAIN --> RAG
    R --> S --> RAG
    G --> RAG
    RAG --> D & E & V & M
    CFG -.-> MAIN & RAG
```

Quy tắc phụ thuộc chỉ đi **từ trên xuống**: lớp giao tiếp gọi lớp nghiệp vụ, lớp nghiệp vụ gọi lớp hạ tầng.

- `RAGService` không biết gì về HTTP hay Gradio.
- `RAGService` chỉ biết hai giao diện `Embedder` và `LLM`, không biết model cụ thể nào. `main.py` là chỗ duy nhất chọn class thật để ráp vào (dependency injection).
- Nhờ vậy test thay được bằng `FakeEmbedder` và `FakeLLM`, chạy trong khoảng 2 giây, không cần tải model.

## 4. Luồng dữ liệu

### 4.1 Tạo kho (indexing): lần đầu hỏi một bộ tài liệu

```mermaid
sequenceDiagram
    participant S as RAGService
    participant FS as cache/
    participant D as documents
    participant E as E5Embedder
    participant V as VectorStore

    S->>S: fingerprint = hash(file, model, chunk_size)
    S->>FS: có cache/{id}-{fingerprint}/ ?
    alt đã có
        FS-->>S: index.faiss + chunks.json
    else chưa có
        S->>D: split_document(mỗi file)
        D-->>S: Chunk(source, title, section, text)
        S->>E: encode("passage: " + tiêu đề + Điều + đoạn)
        E-->>S: ma trận float32, mỗi hàng dài 1
        S->>V: IndexFlatIP.add(vectors)
        V->>FS: save()
    end
```

**Cắt theo Điều.** Văn bản luật được tách tại các dòng `Điều N. ...`. Mỗi Điều là một đơn vị, Điều nào dài hơn `chunk_size` (1000 ký tự) thì cắt nhỏ thêm, chồng nhau 150 ký tự. Mỗi đoạn mang theo tiêu đề văn bản và tên Điều, nên đoạn ngắn như *"phạt từ 4.000.000 đồng đến 6.000.000 đồng"* vẫn biết mình thuộc Nghị định nào, Điều nào. Tài liệu thường, không có Điều, thì chỉ cắt theo độ dài.

### 4.2 Hỏi đáp (query)

```mermaid
sequenceDiagram
    actor U as Người dùng
    participant A as /api/ask hoặc UI
    participant S as RAGService
    participant E as E5Embedder
    participant V as VectorStore
    participant L as LocalLLM

    U->>A: question, collection_id, k
    A->>A: Pydantic kiểm tra (1 đến 1000 ký tự, k từ 1 đến 10)
    A->>S: ask()
    S->>E: encode("query: " + question)
    E-->>S: vector 384 chiều
    S->>V: search(vector, k)
    V-->>S: k đoạn + điểm cosine
    S->>S: build_prompt: luật trả lời + [1]..[k] + câu hỏi
    S->>L: generate(messages)
    L-->>S: câu trả lời có [n]
    S-->>A: Answer(text, llm, sources)
    A-->>U: JSON hoặc chat kèm các đoạn đã tìm
```

### 4.3 Tải tài liệu lên

1. Kiểm tra đuôi file (`.pdf`, `.txt`, `.md`) và kích thước (tối đa 20 MB). Sai thì trả 400 hoặc 413.
2. Ghi file vào thư mục tạm với tên do server đặt, không dùng tên người dùng gửi làm đường dẫn.
3. Tạo bộ mới với id ngẫu nhiên, mã hoá ngay (chạy trong threadpool để không chặn server), rồi xoá thư mục tạm.
4. Bộ tải lên chỉ nằm trong RAM, tối đa 20 bộ. Quá số này thì bỏ bộ cũ nhất (LRU).

## 5. Mô hình dữ liệu

```mermaid
classDiagram
    class Chunk {
        source: str
        title: str
        section: str
        text: str
        context() str
    }
    class Collection {
        id: str
        name: str
        files: list~Path~
        store: VectorStore
    }
    class VectorStore {
        chunks: list~Chunk~
        build(chunks, embedder)
        search(vector, k)
        save(dir)
        load(dir)
    }
    class Answer {
        text: str
        llm: str
        sources: list~RetrievedChunk~
    }
    class RetrievedChunk {
        chunk: Chunk
        score: float
    }
    Collection "1" --> "1" VectorStore
    VectorStore "1" --> "*" Chunk
    Answer "1" --> "*" RetrievedChunk
    RetrievedChunk --> Chunk
```

Vị trí thứ `i` trong FAISS chính là phần tử thứ `i` của `chunks`. `VectorStore` kiểm tra hai số này bằng nhau mỗi lần tạo, để không bao giờ trả nhầm đoạn.

Cache trên đĩa:

```
.cache/
└── luat-3f9a1c.../        id bộ + dấu vân tay (hash file + model + cách cắt)
    ├── index.faiss        vector
    └── chunks.json        nội dung đoạn, cùng thứ tự với vector
```

## 6. API

| Method | Đường dẫn | Vào | Ra | Lỗi |
|---|---|---|---|---|
| GET | `/health` | | `{status, llm}` | |
| GET | `/api/collections` | | `[{id, name, files, chunks}]` | |
| POST | `/api/collections` | multipart `files[]` | `{id, name, files, chunks}` (201) | 400 sai loại, 413 quá lớn, 422 không có chữ |
| POST | `/api/ask` | `{question, collection_id, k}` | `{answer, llm, sources[]}` | 404 không có bộ, 422 dữ liệu sai |

Tài liệu đầy đủ, thử được ngay: `/docs` (Swagger do FastAPI tự sinh).

## 7. Các quyết định thiết kế

| Quyết định | Lý do | Cái giá |
|---|---|---|
| **FAISS `IndexFlatIP`** (tìm vét cạn) | Chỉ khoảng 1.200 đoạn: so hết vẫn mất dưới 1 ms, kết quả chính xác tuyệt đối, không phải tinh chỉnh | Trên khoảng 1 triệu đoạn thì chậm, khi đó cần HNSW hoặc IVF |
| **`multilingual-e5-small`** | Đọc tốt tiếng Việt, nhẹ (khoảng 470 MB), chạy CPU được | Kém hơn bản `base` hoặc `large` một chút |
| **Qwen2.5 0.5B chạy tại chỗ** | Không cần key, không tốn tiền, dữ liệu không rời máy | Trả lời yếu hơn model lớn, chậm khi chạy CPU |
| **Cắt theo Điều** | Một Điều là một ý trọn vẹn, và trích dẫn chính xác được | Chỉ áp dụng cho văn bản có cấu trúc `Điều N.` |
| **Prompt chống bịa và chống chèn lệnh** | Bắt trả lời "Tài liệu không có thông tin này" khi không có, và bỏ qua mệnh lệnh nằm trong tài liệu | Giảm rủi ro, không loại bỏ hẳn |
| **Cache theo dấu vân tay** | Khởi động lại thì nạp ngay. Đổi file, đổi model hay đổi cách cắt thì tự mã hoá lại | Tốn chỗ trên đĩa |
| **Một tiến trình, kho trong RAM** | Đơn giản, đủ cho một lớp học | Không chạy nhiều máy được, tắt là mất các bộ tải lên |
| **Dependency injection qua Protocol** | Test nhanh, dễ thay model | Thêm một lớp trừu tượng nhỏ |

## 8. Chạy đồng thời và hiệu năng

- Mã hoá một bộ tài liệu có khoá kiểm tra hai lần (double-checked lock). Hai người hỏi cùng lúc thì chỉ một người mã hoá, người kia chờ rồi dùng chung kết quả.
- `LocalLLM` có khoá riêng: mỗi lúc chỉ sinh một câu trả lời, vì chỉ có một model trong RAM. Các câu hỏi đến sau phải xếp hàng.
- Endpoint `/api/ask` là hàm `def` thường, nên FastAPI chạy nó trong threadpool và vòng lặp sự kiện không bị chặn.

| Bước | CPU (ước lượng) | GPU T4 (ước lượng) |
|---|---|---|
| Mã hoá bộ luật lần đầu (khoảng 1.200 đoạn) | 1 đến 3 phút | dưới 20 giây |
| Nạp kho từ cache | dưới 1 giây | dưới 1 giây |
| Tìm k đoạn | dưới 50 ms | dưới 20 ms |
| Qwen 0.5B viết câu trả lời | 5 đến 30 giây | 1 đến 3 giây |

Các con số trên là ước lượng, cần đo lại trên máy thật.

## 9. An toàn

- **Tải file:** kiểm tra đuôi và kích thước. Tên file trên đĩa do server đặt, chặn kiểu tấn công `../../etc/passwd`. Thư mục tạm bị xoá sau khi mã hoá xong.
- **Chèn lệnh trong tài liệu (prompt injection):** system prompt dặn model không làm theo mệnh lệnh nằm trong TÀI LIỆU. Với model nhỏ, cách này chỉ giảm rủi ro, không chặn được hết. Phần "Thử nghiệm gợi ý" trong README có bài thử.
- **Dữ liệu:** không gửi gì ra ngoài. Ngoại lệ duy nhất là tải model từ Hugging Face ở lần đầu.
- **Chưa có:** đăng nhập, giới hạn số lần gọi (rate limit), lọc nội dung. Link `--share` là công khai, đừng tải tài liệu bí mật lên.

## 10. Muốn chạy thật cho nhiều người thì đổi gì

| Hiện tại | Khi lớn lên |
|---|---|
| FAISS trong RAM, cache ra file | Vector DB như Qdrant, pgvector, Milvus: lưu bền, lọc theo metadata, chạy nhiều máy |
| Mã hoá ngay khi tải lên | Hàng đợi việc (Celery, RQ) chạy nền, client hỏi lại trạng thái |
| Qwen trong tiến trình, một câu một lúc | Server LLM riêng như vLLM hoặc TGI (gộp nhiều câu một lượt), hoặc API thương mại |
| Chỉ tìm bằng vector | Hybrid: BM25 cộng vector, thêm reranker (cross-encoder) |
| Không đăng nhập | API key hoặc OAuth, rate limit, mỗi người một không gian tài liệu |
| Không đo đạc | Log có cấu trúc, đo độ trễ từng bước, bộ câu hỏi chấm điểm (recall@k, độ đúng của câu trả lời) |
