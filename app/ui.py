"""Giao diện chat Gradio, gọi thẳng RAGService (không qua HTTP)."""
from pathlib import Path

import gradio as gr

from app.services.rag import Answer, RAGService

EXAMPLES = {
    "luat": ["Vượt đèn đỏ bằng xe máy bị phạt bao nhiêu tiền?",
             "Người lao động nghỉ việc phải báo trước bao nhiêu ngày?",
             "Tạm trú bao lâu thì phải đăng ký?",
             "Nam nữ bao nhiêu tuổi thì được kết hôn?"],
    "quy-che": ["Phúc khảo bài thi mất bao nhiêu tiền?", "Trường có chỗ giữ xe máy không?"],
}


def _format(answer: Answer) -> str:
    found = "\n".join(
        f"{n}. **{s.chunk.title}**{' · ' + s.chunk.section if s.chunk.section else ''} "
        f"(điểm {s.score:.2f})<br>{s.chunk.text[:300]}…"
        for n, s in enumerate(answer.sources, 1)
    )
    return f"{answer.text}\n\n<details><summary>📚 Xem {len(answer.sources)} đoạn đã tìm được</summary>\n\n{found}\n</details>"


def build_ui(service: RAGService, default_k: int) -> gr.Blocks:
    def choices():
        return [(c.name, c.id) for c in service.list_collections()]

    def upload(files):
        if not files:
            return gr.update(), "Chưa chọn file nào."
        try:
            collection = service.create_collection([Path(f) for f in files], [Path(f).name for f in files])
        except ValueError as e:
            return gr.update(), f"⚠️ {e}"
        return (gr.update(choices=choices(), value=collection.id),
                f"Đã nạp **{len(collection.files)} file**, **{len(collection.store.chunks)} đoạn**.")

    def chat(message, history, collection_id, k):
        return _format(service.ask(collection_id, message, int(k)))

    examples = "\n".join(f"- *{q}*" for qs in EXAMPLES.values() for q in qs)
    with gr.Blocks(title="RAG mini") as demo:
        gr.Markdown(f"# 📚 Hỏi đáp tài liệu bằng RAG\nBộ não: **{service.llm_name}** · API: [`/docs`](/docs)")
        with gr.Row():
            with gr.Column(scale=1):
                collection = gr.Dropdown(choices(), value="luat", label="Bộ tài liệu")
                files = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".md"], label="Hoặc tải tài liệu của bạn")
                status = gr.Markdown("Lần đầu hỏi một bộ tài liệu, app cần 1 đến 3 phút để mã hoá. Lần sau dùng lại kho đã lưu.")
                k = gr.Slider(1, 10, value=default_k, step=1, label="Số đoạn lấy ra (k)")
                gr.Markdown(f"**Hỏi thử**\n{examples}")
            with gr.Column(scale=2):
                gr.ChatInterface(chat, additional_inputs=[collection, k])
        files.upload(upload, files, [collection, status])
    return demo
