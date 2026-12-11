"""Các cửa (endpoint) của API."""
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.schemas import AskRequest, AskResponse, CollectionOut
from app.services.documents import SUPPORTED_SUFFIXES
from app.services.rag import RAGService

router = APIRouter(prefix="/api", tags=["rag"])


def get_rag_service(request: Request) -> RAGService:
    return request.app.state.rag_service


ServiceDep = Annotated[RAGService, Depends(get_rag_service)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


@router.get("/collections", response_model=list[CollectionOut])
def list_collections(service: ServiceDep) -> list[CollectionOut]:
    return [CollectionOut.from_collection(c) for c in service.list_collections()]


@router.post("/collections", response_model=CollectionOut, status_code=status.HTTP_201_CREATED)
async def upload_collection(
    service: ServiceDep, settings: SettingsDep, files: Annotated[list[UploadFile], File()]
) -> CollectionOut:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    with tempfile.TemporaryDirectory() as tmp:
        paths, names = [], []
        for n, upload in enumerate(files):
            name = Path(upload.filename or "file").name
            if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
                raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{name}: chỉ nhận {sorted(SUPPORTED_SUFFIXES)}")
            content = await upload.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"{name}: quá {settings.max_upload_mb} MB")
            path = Path(tmp) / f"{n}{Path(name).suffix.lower()}"   # không dùng tên người dùng gửi làm đường dẫn
            path.write_bytes(content)
            paths.append(path)
            names.append(name)
        try:
            collection = await run_in_threadpool(service.create_collection, paths, names)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
    return CollectionOut.from_collection(collection)


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, service: ServiceDep) -> AskResponse:
    # TODO 8: gọi service.ask(collection_id, question, k) rồi đổi kết quả sang AskResponse.from_answer(...)
    raise NotImplementedError("TODO 8: POST /api/ask")
