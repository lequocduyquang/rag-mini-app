"""Khởi tạo ứng dụng: API FastAPI ở /api, tài liệu API ở /docs, giao diện chat ở /ui.

Chạy:  uvicorn app.main:create_app --factory --reload
"""
import gradio as gr
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse, RedirectResponse

from app.api.routes import router
from app.config import Settings, get_settings
from app.services.embeddings import E5Embedder
from app.services.llm import LocalLLM
from app.services.rag import CollectionNotFoundError, RAGService
from app.ui import build_ui


def create_service(settings: Settings) -> RAGService:
    return RAGService(settings, E5Embedder(settings.embed_model), LocalLLM(settings.llm_model))


def create_app(settings: Settings | None = None, service: RAGService | None = None) -> FastAPI:
    settings = settings or get_settings()
    service = service or create_service(settings)

    app = FastAPI(title="RAG mini", description="Hỏi đáp trên tài liệu bằng RAG", version="1.0.0")
    app.state.rag_service = service
    app.include_router(router)

    @app.exception_handler(CollectionNotFoundError)
    async def collection_not_found(_: Request, exc: CollectionNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": f"Không có bộ tài liệu '{exc}'"})

    @app.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        return {"status": "ok", "llm": service.llm_name}

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/ui")

    return gr.mount_gradio_app(app, build_ui(service, settings.default_top_k), path="/ui")

