"""Giao diện web cho RAG mini.

    python app.py            mở http://127.0.0.1:7860
    python app.py --share    thêm link công khai *.gradio.live (dùng trên Colab)
"""
import sys
import uuid
from pathlib import Path

import gradio as gr

import rag

SAMPLE = sorted(Path(__file__).parent.glob("data/quy-che/*.md"))
KBS = {"sample": rag.build_kb(SAMPLE)}   # ponytail: kho để trong RAM, tắt app là mất; đủ cho một buổi học


def load_files(files):
    if not files:
        return "sample", f"Đang dùng **{len(SAMPLE)} file quy chế mẫu**."
    try:
        kb = rag.build_kb(files)
    except ValueError as e:
        return "sample", f"⚠️ {e} Vẫn dùng bộ mẫu."
    key = uuid.uuid4().hex                # mỗi người một kho riêng, không đè lên nhau
    KBS[key] = kb
    return key, f"Đã nạp **{len(kb['files'])} file**, cắt thành **{len(kb['chunks'])} đoạn**."


def chat(message, history, kb_key, k):
    text, chunks = rag.answer(KBS[kb_key], message, int(k))
    found = "\n".join(
        f"{n}. `{c['source']}` · điểm {c['score']:.2f}<br>{c['text'][:200]}…" for n, c in enumerate(chunks, 1)
    )
    return f"{text}\n\n<details><summary>📚 Xem {len(chunks)} đoạn tài liệu đã tìm được</summary>\n\n{found}\n</details>"


with gr.Blocks(title="RAG mini") as demo:
    gr.Markdown(
        "# 📚 Hỏi đáp tài liệu bằng RAG\n"
        f"Bộ não: **{rag.llm_name()}** · Mã hoá: `{rag.EMBED_MODEL}`\n\n"
        "Hỏi thử với bộ mẫu: *Phúc khảo bài thi mất bao nhiêu tiền?* · *Học lại một môn tốn bao nhiêu?* · "
        "*Trường có chỗ giữ xe máy không?* (tài liệu không có, xem app có bịa không)"
    )
    kb_key = gr.State("sample")
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(file_count="multiple", file_types=[".pdf", ".txt", ".md"], label="Tải tài liệu của bạn lên")
            status = gr.Markdown(f"Đang dùng **{len(SAMPLE)} file quy chế mẫu**.")
            k = gr.Slider(1, 8, value=3, step=1, label="Số đoạn lấy ra (k)")
        with gr.Column(scale=2):
            gr.ChatInterface(chat, additional_inputs=[kb_key, k])
    files.change(load_files, files, [kb_key, status])

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
