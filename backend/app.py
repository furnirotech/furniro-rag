import warnings

warnings.filterwarnings("ignore", message="resource_tracker: There appear to be.*")

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from config import config
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rag_system import RAGSystem
from security import require_api_key

from rate_limits import RateLimiter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("api")

rag_system = RAGSystem(config)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """On startup, index the catalog and policies if the index is empty."""
    counts = rag_system.vector_store.get_counts()
    if counts["products"] == 0:
        logger.info("Empty index: indexing catalog and policies...")
        logger.info("Indexed %s", rag_system.build_index())
    else:
        logger.info("Index already built: %s", counts)
    yield


app = FastAPI(
    title="Furniro · Asistente de atención al cliente (RAG)", lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    session_id: str


class CatalogStats(BaseModel):
    products: int
    policy_chunks: int
    categories: List[str]


class ClearSessionRequest(BaseModel):
    session_id: str


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post(
    "/api/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)]
)
def query(request: QueryRequest):
    """Answer a customer question (keeps the conversation with session_id)."""
    session_id = request.session_id or rag_system.session_manager.create_session()
    start = time.perf_counter()
    try:
        answer, sources = rag_system.query(request.query, session_id)
    except Exception as e:
        logger.exception("query failed")
        raise HTTPException(
            status_code=500, detail=f"Error al generar la respuesta."
        )
    logger.info(
        "query session=%s duration_ms=%d sources=%d",
        session_id,
        (time.perf_counter() - start) * 1000,
        len(sources),
    )
    return QueryResponse(answer=answer, sources=sources, session_id=session_id)


@app.get("/api/catalog", response_model=CatalogStats)
def catalog_stats():
    return CatalogStats(**rag_system.get_catalog_stats())


@app.post("/api/clear-session")
def clear_session(request: ClearSessionRequest):
    rag_system.session_manager.clear_session(request.session_id)
    return {"status": "success"}


# Demo frontend (FullStack's shop will call /api/query directly)
class DevStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if isinstance(response, FileResponse):
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        return response

limiter = RateLimiter(
    max_requests=config.RATE_LIMIT_MAX,          # HAY QUE DECIDIRLO
    window_seconds=config.RATE_LIMIT_WINDOW,    # HAY QUE DECIDIRLO
)

@app.middleware("http")
async def rate_limit_mw(request, call_next):
    path = request.url.path
    if path == "/health" or not path.startswith("/api/"):
        return await call_next(request)          # libre: health-check y estáticos

    key = request.headers.get("x-api-key") or (request.client.host if request.client else "?")
    if not limiter.allow(key):
        return JSONResponse(
            status_code=429,
            content={"detail": "Demasiadas peticiones, inténtalo más tarde"},
            headers={"Retry-After": str(int(limiter.window))},   
        )
    return await call_next(request)



FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", DevStaticFiles(directory=FRONTEND_DIR, html=True), name="static")
