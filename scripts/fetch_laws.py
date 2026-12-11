"""Tải một số văn bản pháp luật từ dataset Hugging Face và lưu thành Markdown trong data/luat/.

Nguồn: th1nhng0/vietnamese-legal-documents (CC BY 4.0), qua API datasets-server, không cần token.
Chạy lại khi muốn cập nhật:  python scripts/fetch_laws.py
"""
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import httpx

DATASET = "th1nhng0/vietnamese-legal-documents"
API = "https://datasets-server.huggingface.co/filter"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "luat"

LAWS = {  # id trong dataset → (tên file, tiêu đề)
    "139264": ("bo-luat-lao-dong-2019", "Bộ luật Lao động 2019 (45/2019/QH14)"),
    "170620": ("luat-trat-tu-an-toan-giao-thong-duong-bo-2024", "Luật Trật tự, an toàn giao thông đường bộ 2024 (36/2024/QH15)"),
    "173920": ("nghi-dinh-168-2024-xu-phat-giao-thong", "Nghị định 168/2024/NĐ-CP xử phạt vi phạm hành chính về giao thông đường bộ"),
    "146648": ("luat-cu-tru-2020", "Luật Cư trú 2020 (68/2020/QH14)"),
    "36870": ("luat-hon-nhan-va-gia-dinh-2014", "Luật Hôn nhân và gia đình 2014 (52/2014/QH13)"),
    "161263": ("luat-bao-ve-quyen-loi-nguoi-tieu-dung-2023", "Luật Bảo vệ quyền lợi người tiêu dùng 2023 (19/2023/QH15)"),
}
BLOCK_TAGS = {"p", "br", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6"}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = re.sub(r"[ \t\xa0]+", " ", "".join(parser.parts))
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def fetch_html(client: httpx.Client, doc_id: str) -> str:
    params = {"dataset": DATASET, "config": "content", "split": "data", "where": f"\"id\"='{doc_id}'", "length": 1}
    rows = client.get(API, params=params).raise_for_status().json()["rows"]
    if not rows:
        raise LookupError(f"Không thấy văn bản id={doc_id} trong {DATASET}")
    return rows[0]["row"]["content_html"]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60) as client:
        for doc_id, (slug, title) in LAWS.items():
            text = html_to_text(fetch_html(client, doc_id))
            (OUT_DIR / f"{slug}.md").write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
            print(f"{slug}: {len(text):,} ký tự")
    return 0


if __name__ == "__main__":
    sys.exit(main())
