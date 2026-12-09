from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONTEXTUAL_PATH = (
    PROJECT_ROOT / "data" / "processed" / "contextual_features"
)

MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "week3"
EXPORT_DIR = OUTPUT_DIR / "exports"
INDEX_DIR = OUTPUT_DIR / "ann"

QUERY_MODEL_PATH = MODEL_DIR / "week2_query_tower.keras"
CANDIDATE_MODEL_PATH = MODEL_DIR / "week2_candidate_tower.keras"

QUERY_CAT = [
    "customer_id",
    "age_bucket",
    "club_member_status",
    "fashion_news_frequency",
    "sales_channel"
]

QUERY_NUM = [
    "age",
    "historical_purchase_count",
    "days_since_previous_purchase",
    "is_first_purchase",
    "purchase_day",
    "purchase_month",
    "purchase_day_of_month",
    "purchase_year",
    "purchase_quarter",
    "is_weekend"
]

ITEM_CAT = [
    "article_id",
    "product_type_name",
    "product_group_name",
    "colour_group_name",
    "garment_group_name",
    "index_name"
]

ITEM_NUM = [
    "price"
]

EMBEDDING_DIM = 32

BATCH_SIZE = 2048

REDIS_HOST = "localhost"
REDIS_PORT = 6379
REDIS_DB = 0
REDIS_PASSWORD = None
REDIS_PREFIX = "hmrec"

ANN_M = 32
ANN_EF_CONSTRUCTION = 200
ANN_EF_SEARCH = 64

for directory in (OUTPUT_DIR, EXPORT_DIR, INDEX_DIR):
    directory.mkdir(parents=True, exist_ok=True)