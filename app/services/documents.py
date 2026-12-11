"""Đọc file và cắt thành đoạn. Văn bản luật được cắt theo từng Điều để trích dẫn được chính xác."""
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}
_ARTICLE = re.compile(r"^(Điều \d+[a-zđ]?\.[^\n]*)$", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    source: str      # tên file
    title: str       # tiêu đề tài liệu
    section: str     # ví dụ "Điều 35. Quyền đơn phương chấm dứt ..."; rỗng nếu không phải văn bản luật
    text: str

    @property
    def context(self) -> str:
        """Chữ đem đi mã hoá: kèm tiêu đề và Điều để đoạn ngắn vẫn biết mình thuộc đâu."""
        heading = f"{self.title}. {self.section}" if self.section else self.title
        return f"{heading}\n{self.text}"


def read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _title(path: Path, text: str, display_name: str | None) -> str:
    first_line = text.lstrip().split("\n", 1)[0]
    if first_line.startswith("# "):
        return first_line[2:].strip()
    return Path(display_name or path.name).stem


def _sections(text: str) -> list[tuple[str, str]]:
    # TODO 1: tách văn bản theo từng Điều, trả về list (tiêu đề Điều, nội dung).
    # - _ARTICLE.split(text) cho ra [phần mở đầu, tiêu đề Điều 1, nội dung 1, tiêu đề Điều 2, nội dung 2, ...]
    # - Không có Điều nào (list chỉ có 1 phần tử): trả về [("", text)]
    # - Có Điều: bỏ phần mở đầu, ghép từng cặp (tiêu đề.strip(), nội dung)
    raise NotImplementedError("TODO 1: _sections")


def split_document(path: Path, chunk_size: int, chunk_overlap: int, display_name: str | None = None) -> list[Chunk]:
    text = read_text(path)
    title = _title(path, text, display_name)
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    source = display_name or path.name
    return [
        Chunk(source=source, title=title, section=section, text=piece)
        for section, body in _sections(text)
        for piece in splitter.split_text(body.strip())
    ]
