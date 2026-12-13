import argparse
import json
import logging
import shutil
from itertools import islice

import numpy as np
import pandas as pd
import tensorflow as tf
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from .week3_config import (
    CONTEXTUAL_PATH, QUERY_MODEL_PATH, CANDIDATE_MODEL_PATH,
    EXPORT_DIR, BATCH_SIZE, QUERY_CAT, QUERY_NUM, ITEM_CAT, ITEM_NUM,
    REDIS_PREFIX,
)
from .week3_utils import make_tower_inputs, normalize_profile_record
from .week3_redis_store import (
    get_redis, save_customer_profiles, save_item_metadata,
    save_item_vector, get_customer_profile
)
from .week3_ann import build_and_save_hnsw, load_hnsw_index, search_top_k

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("HM_WEEK3")


def create_spark():

    return (
        SparkSession.builder
        .master("local[2]")
        .appName("HM_Week3_ModelServing_FeatureStore_ANN")

        # Memory configuration
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "1g")

        # Reduce simultaneous task memory pressure
        .config("spark.sql.shuffle.partitions", "128")
        .config("spark.default.parallelism", "4")

        # Enable adaptive execution
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")

        # Reduce memory pressure from caching
        .config("spark.memory.fraction", "0.6")

        .getOrCreate()
    )

def load_models():
    for path in (QUERY_MODEL_PATH, CANDIDATE_MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required Week 2 model missing: {path}")
    query_model = tf.keras.models.load_model(QUERY_MODEL_PATH, compile=False)
    candidate_model = tf.keras.models.load_model(CANDIDATE_MODEL_PATH, compile=False)
    logger.info("Loaded both Week 2 Keras towers.")
    logger.info("Query tower inputs: %s", [x.name for x in query_model.inputs])
    logger.info("Candidate tower inputs: %s", [x.name for x in candidate_model.inputs])
    return query_model, candidate_model


def iter_spark_batches(dataframe, batch_size):
    iterator = dataframe.toLocalIterator()
    while True:
        rows = list(islice(iterator, batch_size))
        if not rows:
            break
        yield pd.DataFrame([r.asDict(recursive=True) for r in rows])


def _select_existing(df, columns):
    return df.select(*[c for c in columns if c in df.columns])


def customer_profiles(spark):

    df = spark.read.parquet(str(CONTEXTUAL_PATH))

    columns = list(
        dict.fromkeys(
            ["customer_id", "t_dat"] + QUERY_CAT + QUERY_NUM
        )
    )

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing customer fields: {missing}"
        )

    profile_columns = [
        col for col in columns
        if col not in ["customer_id", "t_dat"]
    ]

    # Collect the feature values associated with each row's date.
    profile_struct = F.struct(
        *[F.col(col).alias(col) for col in profile_columns]
    )

    # Select the feature struct associated with the latest date.
    latest = (
        df.groupBy("customer_id")
        .agg(
            F.max_by(
                profile_struct,
                F.col("t_dat")
            ).alias("profile")
        )
    )

    result = latest.select(
        "customer_id",
        *[
            F.col(f"profile.{col}").alias(col)
            for col in profile_columns
        ]
    )

    return result

def build_item_catalog(spark):
    """One row per article for the item candidate tower."""
    df = spark.read.parquet(str(CONTEXTUAL_PATH))
    required = list(dict.fromkeys(["article_id"] + ITEM_CAT + ITEM_NUM))
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Contextual parquet is missing item fields: {missing}")

    # Product attributes are article-level; dropDuplicates prevents repeated transaction rows.
    return df.select(*required).dropDuplicates(["article_id"])


def export_customer_profiles(spark, redis_client):
    logger.info("Building latest customer profiles...")
    profiles = customer_profiles(spark)
    count = 0
    for batch in iter_spark_batches(profiles, BATCH_SIZE):
        records = [
            normalize_profile_record(row)
            for row in batch.to_dict(orient="records")
        ]
        count += save_customer_profiles(redis_client, records)
        logger.info("Stored customer profiles: %s", count)
    logger.info("Customer profile export complete: %s", count)


def export_items_and_build_ann(spark, redis_client, candidate_model):
    logger.info("Building unique article catalogue...")
    catalog = build_item_catalog(spark)

    all_vectors = []
    all_article_ids = []
    item_count = 0

    for batch in iter_spark_batches(catalog, BATCH_SIZE):
        # Preserve raw article IDs for mapping FAISS positions back to catalogue IDs.
        article_ids = batch["article_id"].astype(str).tolist()
        model_inputs = make_tower_inputs(batch, "candidate")
        vectors = candidate_model.predict(model_inputs, verbose=0)
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError(f"Candidate tower returned unexpected shape: {vectors.shape}")

        # Save metadata and vector values in Redis.
        metadata_records = [
            normalize_profile_record(row)
            for row in batch.to_dict(orient="records")
        ]
        save_item_metadata(redis_client, metadata_records)

        pipe = redis_client.pipeline(transaction=False)
        for article_id, vector in zip(article_ids, vectors):
            pipe.set(
                f"{REDIS_PREFIX}:item_vector:{article_id}",
                json.dumps([float(x) for x in vector])
            )
        pipe.execute()

        all_vectors.append(vectors)
        all_article_ids.extend(article_ids)
        item_count += len(article_ids)
        logger.info("Exported item vectors: %s", item_count)

    if not all_vectors:
        raise RuntimeError("No article records were exported.")

    matrix = np.vstack(all_vectors).astype(np.float32)
    index, ids, index_path, ids_path = build_and_save_hnsw(matrix, all_article_ids)

    # Also persist an export summary for reproducibility.
    summary = {
        "item_count": len(all_article_ids),
        "embedding_dimension": int(matrix.shape[1]),
        "ann_index": str(index_path),
        "article_ids": str(ids_path),
        "index_type": "FAISS IndexHNSWFlat",
    }
    with open(EXPORT_DIR / "week3_item_export_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("ANN index saved: %s", index_path)
    logger.info("Item export completed: %s items", item_count)
    return index, all_article_ids


def recommend_for_customer(customer_id, top_k=10):
    """Online inference: Redis profile -> query tower -> FAISS ANN -> Redis metadata."""
    redis_client = get_redis()
    profile = get_customer_profile(redis_client, customer_id)
    if profile is None:
        raise KeyError(
            f"Customer {customer_id} is not in Redis. Run the export command first."
        )

    query_model, _ = load_models()
    query_df = pd.DataFrame([profile])
    query_inputs = make_tower_inputs(query_df, "query")
    query_vector = query_model.predict(query_inputs, verbose=0)[0]

    index, article_ids = load_hnsw_index()
    candidates = search_top_k(index, article_ids, query_vector, top_k=top_k)

    recommendations = []
    for candidate in candidates:
        metadata = redis_client.get(
            f"{REDIS_PREFIX}:item:{candidate['article_id']}"
        )
        if metadata:
            candidate["item"] = json.loads(metadata)
        recommendations.append(candidate)

    return recommendations


def run_export():
    # Fail early if Redis is not running.
    redis_client = get_redis()
    logger.info("Redis connection successful.")

    query_model, candidate_model = load_models()

    # Keep a Week 3 snapshot of the exact trained Week 2 tower artifacts.
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(QUERY_MODEL_PATH, EXPORT_DIR / "week2_query_tower.keras")
    shutil.copy2(CANDIDATE_MODEL_PATH, EXPORT_DIR / "week2_candidate_tower.keras")
    logger.info("Copied both trained tower models into the Week 3 export folder.")

    spark = create_spark()
    try:
        export_customer_profiles(spark, redis_client)
        export_items_and_build_ann(spark, redis_client, candidate_model)
        logger.info("WEEK 3 EXPORT + FEATURE STORE + ANN BUILD COMPLETED.")
    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser(description="H&M Week 3 serving and ANN pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("export", help="Export customer profiles, item vectors and build ANN index")

    rec = sub.add_parser("recommend", help="Get Top-K recommendations for one customer")
    rec.add_argument("--customer-id", required=True)
    rec.add_argument("--top-k", type=int, default=10)

    args = parser.parse_args()

    if args.command == "export":
        run_export()
    elif args.command == "recommend":
        results = recommend_for_customer(args.customer_id, args.top_k)
        print(json.dumps(results, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
