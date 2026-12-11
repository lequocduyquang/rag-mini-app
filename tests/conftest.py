"""Test chạy không cần tải model: embedder và LLM giả, dữ liệu nhỏ trong thư mục tạm."""
import re
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.rag import RAGService

LAW = """# Luật Thử nghiệm 2024

QUỐC HỘI
Căn cứ Hiến pháp;
Điều 1. Phạm vi điều chỉnh
Luật này quy định về việc thử nghiệm.
Điều 2. Mức phạt vượt đèn đỏ
Người điều khiển xe máy vượt đèn đỏ bị phạt tiền từ 4.000.000 đồng đến 6.000.000 đồng.
Điều 3. Tuổi kết hôn
Nam từ đủ 20 tuổi trở lên, nữ từ đủ 18 tuổi trở lên được kết hôn.
"""
RULE = "# Phúc khảo\n\nSinh viên nộp lệ phí phúc khảo 30.000 đồng một bài.\n"


class FakeEmbedder:
    """Túi từ băm: câu có chung từ thì gần nhau. Đủ để kiểm tra luồng code."""
    name = "fake-embedder"

    def __init__(self):
        self.calls = []                       # ghi lại is_query của mỗi lần gọi

    def encode(self, texts, *, is_query):
        self.calls.append(is_query)
        vectors = np.zeros((len(texts), 256), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 256] += 1
        return vectors / (np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9)


class FakeLLM:
    name = "fake-llm"

    def __init__(self):
        self.prompts = []

    def generate(self, messages):
        self.prompts.append(messages)
        return "Câu trả lời giả [1]"


@pytest.fixture
def settings(tmp_path):
    (tmp_path / "data" / "luat").mkdir(parents=True)
    (tmp_path / "data" / "quy-che").mkdir()
    (tmp_path / "data" / "luat" / "luat-thu.md").write_text(LAW, encoding="utf-8")
    (tmp_path / "data" / "quy-che" / "phuc-khao.md").write_text(RULE, encoding="utf-8")
    return Settings(data_dir=tmp_path / "data", cache_dir=tmp_path / "cache",
                    chunk_size=500, chunk_overlap=50, default_top_k=2)


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def service(settings, llm):
    return RAGService(settings, FakeEmbedder(), llm)


@pytest.fixture
def client(settings, service):
    return TestClient(create_app(settings, service))
