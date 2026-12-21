
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .week4_service import RecommendationService
from .week4_config import API_TITLE, API_VERSION
from .dashboard import router as dashboard_router


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

STATIC_DIR = BASE_DIR / "static"
IMAGES_DIR = BASE_DIR / "images"


# ==========================================
# RECOMMENDATION SERVICE
# ==========================================

service = RecommendationService()


# ==========================================
# APPLICATION LIFESPAN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("=" * 55)
    print("H&M CONTEXT-AWARE RECOMMENDATION ENGINE")
    print("=" * 55)

    print("[STARTUP] Loading recommendation service...")

    service.load()

    print("[STARTUP] Recommendation service loaded.")

    print("[STARTUP] Redis and FAISS initialization complete.")

    yield

    print("[SHUTDOWN] Closing recommendation service...")

    if service.redis_client:
        service.redis_client.close()

    print("[SHUTDOWN] Application stopped.")


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title=API_TITLE,
    version=API_VERSION,
    description=(
        "H&M Context-Aware Personalized Fashion "
        "Recommendation Engine using Two-Tower Neural "
        "Networks, Redis and FAISS."
    ),
    lifespan=lifespan
)


# ==========================================
# STATIC FILE CONFIGURATION
# ==========================================

if not STATIC_DIR.exists():
    raise RuntimeError(
        f"Static directory not found: {STATIC_DIR}"
    )

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static"
)


# ==========================================
# H&M PRODUCT IMAGE CONFIGURATION
# ==========================================

if not IMAGES_DIR.exists():
    raise RuntimeError(
        f"H&M images directory not found: {IMAGES_DIR}"
    )

app.mount(
    "/images",
    StaticFiles(directory=IMAGES_DIR),
    name="images"
)


# ==========================================
# DASHBOARD ROUTER
# ==========================================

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
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "project": API_TITLE,
        "status": "running",
        "version": API_VERSION,
        "dashboard": "/ui",
        "documentation": "/docs",
        "health": "/health"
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

    # --------------------------------------
    # REDIS HEALTH
    # --------------------------------------

    try:

        if service.redis_client:

            service.redis_client.ping()

            redis_status = "connected"

    except Exception:

        redis_status = "disconnected"

    # --------------------------------------
    # FAISS HEALTH
    # --------------------------------------

    try:

        if service.index is not None:

            faiss_vectors = service.index.ntotal

            embedding_dimension = service.index.d

            faiss_status = "connected"

    except Exception:

        faiss_status = "disconnected"

    # --------------------------------------
    # OVERALL STATUS
    # --------------------------------------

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

        "embedding_dimension": embedding_dimension,

        "images": (
            "available"
            if IMAGES_DIR.exists()
            else "unavailable"
        )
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
