import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import config
from backend.database import close_connection, ensure_indexes, ping
from backend.qdrant_search import is_loaded, load_qdrant_index, unload_qdrant_index
from backend.routes.chat import router as chat_router
from backend.routes.search import router as search_router
from backend.routes.semantic import router as semantic_router

# ── Logging ────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting up...")

    if not ping():
        logger.warning("Cannot connect to MongoDB. Check MONGO_URI in .env.")
    # ensure_indexes()

    try:
        load_qdrant_index()
        logger.info("Qdrant index loaded.")
    except FileNotFoundError as exc:
        logger.warning("Qdrant index not found — semantic search unavailable.\n%s", exc)

    logger.info("Startup complete. All systems ready.")
    yield

    logger.info("Shutting down...")
    unload_qdrant_index()
    close_connection()
    logger.info("Shutdown complete.")


# ── App ────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Product Recommendation Chatbot API",
    description=(
        "Full pipeline: Intent Detection → MongoDB Filter → "
        "Qdrant Semantic Search → LLM Response Generation"
    ),
    version="3.0.0",
    lifespan=lifespan,
)

# ── Middleware ─────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s → %d  (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"success": False, "message": "Internal server error."},
    )

# ── Routers ────────────────────────────────────────────────────────────────────

app.include_router(chat_router,     prefix="/api/v1", tags=["Chat"])
app.include_router(search_router,   prefix="/api/v1", tags=["Structured Search"])
app.include_router(semantic_router, prefix="/api/v1", tags=["Semantic Search"])

# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {
        "success":     True,
        "message":     "Product Recommendation Chatbot API",
        "version":     "3.0.0",
        "database":    config.DB_NAME,
        "qdrant_ready": is_loaded(),
        "docs":        "/docs",
    }


@app.get("/health", tags=["Health"])
async def health():
    db_ok = ping()
    return {
        "success":    db_ok,
        "status":     "healthy" if db_ok else "degraded",
        "database":   "connected" if db_ok else "unreachable",
        "qdrant":      "loaded" if is_loaded() else "not loaded",
    }