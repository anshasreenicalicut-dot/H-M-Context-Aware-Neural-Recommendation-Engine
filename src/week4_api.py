
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .week4_service import RecommendationService
from .week4_config import API_TITLE, API_VERSION
from .dashboard import router as dashboard_router


service = RecommendationService()


@asynccontextmanager
async def lifespan(app: FastAPI):

    service.load()

    yield

    if service.redis_client:
        service.redis_client.close()


app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    lifespan=lifespan
)


# ==========================================
# FRONTEND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)

app.include_router(dashboard_router)


# ==========================================
# REQUEST SCHEMA
# ==========================================

class RecommendationRequest(BaseModel):

    customer_id: str = Field(
        ...,
        min_length=1
    )

    top_k: int = Field(
        default=10,
        ge=1,
        le=100
    )


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():

    return {
        "project": API_TITLE,
        "status": "running",
        "version": API_VERSION,
        "dashboard": "/ui"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    redis_status = "unavailable"
    faiss_status = "unavailable"

    faiss_vectors = 0
    embedding_dimension = 0

    # Redis health
    try:
        if service.redis_client:
            service.redis_client.ping()
            redis_status = "connected"
    except Exception:
        redis_status = "disconnected"

    # FAISS health
    try:
        if service.index is not None:
            faiss_vectors = service.index.ntotal
            embedding_dimension = service.index.d

            faiss_status = "connected"
    except Exception:
        faiss_status = "disconnected"

    overall_status = (
        "healthy"
        if redis_status == "connected"
        and faiss_status == "connected"
        else "degraded"
    )

    return {
        "status": overall_status,
        "redis": redis_status,
        "faiss": faiss_status,
        "faiss_vectors": faiss_vectors,
        "embedding_dimension": embedding_dimension
    }

# ==========================================
# RECOMMENDATION API
# ==========================================

@app.post("/recommend")
def get_recommendations(
    request: RecommendationRequest
):

    try:

        result = service.recommend(
            customer_id=request.customer_id,
            top_k=request.top_k
        )

        return result

    except LookupError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
