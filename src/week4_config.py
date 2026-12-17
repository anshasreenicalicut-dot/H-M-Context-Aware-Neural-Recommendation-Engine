
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "week3"

QUERY_MODEL_PATH = MODELS_DIR / "week2_query_tower.keras"
PREPROCESSING_PATH = MODELS_DIR / "week2_preprocessing.pkl"

FAISS_INDEX_PATH = (
    OUTPUTS_DIR / "ann" / "items_hnsw.index"
)

ARTICLE_IDS_PATH = (
    OUTPUTS_DIR / "ann" / "article_ids.json"
)

REDIS_URL = os.getenv(
    "REDIS_URL",
    "redis://localhost:6379/0"
)

CUSTOMER_PREFIX = "hmrec:customer:"
ARTICLE_PREFIX = "hmrec:item:"

EMBEDDING_DIM = 32

API_TITLE = "H&M Fashion Recommendation API"
API_VERSION = "1.0.0"
