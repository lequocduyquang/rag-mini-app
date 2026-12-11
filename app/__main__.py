"""python -m app            chạy server đầy đủ (API + giao diện) ở http://127.0.0.1:8000
python -m app --share    chỉ chạy giao diện, có link công khai *.gradio.live (dùng trên Colab)
"""
import argparse

import uvicorn

from app.config import get_settings
from app.main import create_service
from app.ui import build_ui


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG mini")
    parser.add_argument("--share", action="store_true", help="tạo link công khai cho giao diện (Colab)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.share:
        settings = get_settings()
        build_ui(create_service(settings), settings.default_top_k).launch(share=True)
    else:
        uvicorn.run("app.main:create_app", factory=True, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
