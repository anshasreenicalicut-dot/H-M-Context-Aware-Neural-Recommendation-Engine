

import os

# --------------------------------------------------
# 1. WINDOWS HADOOP CONFIGURATION
# --------------------------------------------------

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = (
    r"C:\hadoop\bin;" + os.environ.get("PATH", "")
)
os.environ["JAVA_TOOL_OPTIONS"] = (
    "-Djava.library.path=C:\\hadoop\\bin"
)

# --------------------------------------------------
# 2. IMPORTS
# --------------------------------------------------

import json
import pickle
import random
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import tensorflow as tf

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# --------------------------------------------------
# 3. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "contextual_features"

MODEL_DIR = ROOT / "models"

OUTPUT_DIR = ROOT / "outputs" / "week2"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_TRAIN_ROWS = 200_000
MAX_VAL_ROWS = 5_000

BATCH_SIZE = 512
EPOCHS = 5

EMBEDDING_DIM = 32
LEARNING_RATE = 0.001

RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# --------------------------------------------------
# 4. FEATURE DEFINITIONS
# --------------------------------------------------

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

REQUIRED_COLUMNS = (
    ["t_dat"] +
    QUERY_CAT +
    QUERY_NUM +
    ITEM_CAT +
    ITEM_NUM
)

# --------------------------------------------------
# 5. SPARK SESSION
# --------------------------------------------------

def create_spark():

    spark = (
        SparkSession.builder
        .master("local[4]")
        .appName("HM_Week2_TwoTower")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.maxResultSize", "2g")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark


# --------------------------------------------------
# 6. LOAD AND SPLIT DATA
# --------------------------------------------------

def load_data(spark):

    print("\n[1/8] Loading contextual features...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = spark.read.parquet(str(DATA_PATH))

    available = set(df.columns)

    missing = [
        c for c in REQUIRED_COLUMNS
        if c not in available
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df = df.select(*REQUIRED_COLUMNS)

    # Remove invalid transactions
    df = df.filter(
        F.col("customer_id").isNotNull() &
        F.col("article_id").isNotNull() &
        F.col("t_dat").isNotNull()
    )

    # Chronological split
    max_date = df.agg(
        F.max("t_dat")
    ).first()[0]

    cutoff_date = max_date - timedelta(days=7)

    print("Latest transaction:", max_date)
    print("Validation cutoff:", cutoff_date)

    train_base = df.filter(
        F.col("t_dat") < F.lit(cutoff_date)
    )

    val_base = df.filter(
        F.col("t_dat") >= F.lit(cutoff_date)
    )

    # Sample training transactions
    train_spark = (
        train_base
        .sample(
            withReplacement=False,
            fraction=0.02,
            seed=RANDOM_SEED
        )
        .limit(MAX_TRAIN_ROWS)
    )

    # Sample validation transactions
    val_spark = (
        val_base
        .sample(
            withReplacement=False,
            fraction=0.50,
            seed=RANDOM_SEED
        )
        .limit(MAX_VAL_ROWS)
    )

    train_count = train_spark.count()
    val_count = val_spark.count()

    print("Training rows:", train_count)
    print("Validation rows:", val_count)

    if train_count < 1000:
        raise ValueError(
            "Insufficient training records. "
            "Increase the training sampling fraction."
        )

    if val_count < 100:
        raise ValueError(
            "Insufficient validation records. "
            "Check the date range or increase validation sampling."
        )

    train_pd = train_spark.toPandas()
    val_pd = val_spark.toPandas()

    print("Training data loaded.")
    print("Validation data loaded.")

    return train_pd, val_pd


# --------------------------------------------------
# 7. DATA PREPROCESSING
# --------------------------------------------------

def preprocess_data(train_pd, val_pd):

    print("\n[2/8] Preprocessing data...")

    train_pd = train_pd.copy()
    val_pd = val_pd.copy()

    categorical_columns = QUERY_CAT + ITEM_CAT
    numeric_columns = QUERY_NUM + ITEM_NUM

    # Categorical preprocessing
    vocabularies = {}

    for col in categorical_columns:

        train_values = (
            train_pd[col]
            .fillna("UNKNOWN")
            .astype(str)
        )

        val_pd[col] = (
            val_pd[col]
            .fillna("UNKNOWN")
            .astype(str)
        )

        unique_values = sorted(
            train_values.unique().tolist()
        )

        # Index 0 reserved for unknown values
        mapping = {
            value: index + 1
            for index, value in enumerate(unique_values)
        }

        vocabularies[col] = mapping

        train_pd[col] = (
            train_values.map(mapping)
            .fillna(0)
            .astype("int32")
        )

        val_pd[col] = (
            val_pd[col].map(mapping)
            .fillna(0)
            .astype("int32")
        )

    # Numerical preprocessing
    numeric_stats = {}

    for col in numeric_columns:

        train_pd[col] = pd.to_numeric(
            train_pd[col],
            errors="coerce"
        )

        val_pd[col] = pd.to_numeric(
            val_pd[col],
            errors="coerce"
        )

        median = train_pd[col].median()

        if pd.isna(median):
            median = 0.0

        train_pd[col] = train_pd[col].fillna(median)
        val_pd[col] = val_pd[col].fillna(median)

        mean = float(train_pd[col].mean())
        std = float(train_pd[col].std())

        if not np.isfinite(std) or std < 1e-8:
            std = 1.0

        numeric_stats[col] = {
            "median": float(median),
            "mean": mean,
            "std": std
        }

        train_pd[col] = (
            (train_pd[col] - mean) / std
        )

        val_pd[col] = (
            (val_pd[col] - mean) / std
        )

    train_pd[numeric_columns] = (
        train_pd[numeric_columns]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )

    val_pd[numeric_columns] = (
        val_pd[numeric_columns]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )

    print("Preprocessing completed.")

    return train_pd, val_pd, vocabularies, numeric_stats


# --------------------------------------------------
# 8. CREATE TOWER INPUTS
# --------------------------------------------------

def create_inputs(df, categorical_columns, numeric_columns, prefix):

    inputs = {}

    for col in categorical_columns:

        inputs[f"{prefix}_{col}"] = (
            df[col].to_numpy(dtype=np.int32)
        )

    if numeric_columns:

        inputs[f"{prefix}_numeric"] = (
            df[numeric_columns]
            .to_numpy(dtype=np.float32)
        )

    return inputs


# --------------------------------------------------
# 9. BUILD QUERY AND CANDIDATE TOWERS
# --------------------------------------------------

def build_tower(
    categorical_columns,
    numeric_columns,
    vocabularies,
    prefix
):

    inputs = {}
    embeddings = []

    for col in categorical_columns:

        input_name = f"{prefix}_{col}"

        inp = tf.keras.Input(
            shape=(),
            dtype=tf.int32,
            name=input_name
        )

        vocab_size = len(vocabularies[col]) + 1

        embedding = tf.keras.layers.Embedding(
            input_dim=max(vocab_size, 2),
            output_dim=EMBEDDING_DIM,
            name=f"{prefix}_{col}_embedding"
        )(inp)

        inputs[input_name] = inp
        embeddings.append(embedding)

    if numeric_columns:

        numeric_input = tf.keras.Input(
            shape=(len(numeric_columns),),
            dtype=tf.float32,
            name=f"{prefix}_numeric"
        )

        inputs[f"{prefix}_numeric"] = numeric_input

        embeddings.append(numeric_input)

    combined = tf.keras.layers.Concatenate()(
        embeddings
    )

    x = tf.keras.layers.Dense(
        128,
        activation="relu"
    )(combined)

    x = tf.keras.layers.Dropout(0.15)(x)

    x = tf.keras.layers.Dense(
        64,
        activation="relu"
    )(x)

    output = tf.keras.layers.Dense(
        EMBEDDING_DIM
    )(x)

    output = tf.keras.layers.UnitNormalization(
        axis=-1
    )(output)

    tower = tf.keras.Model(
        inputs=inputs,
        outputs=output,
        name=f"{prefix}_tower"
    )

    return tower


# --------------------------------------------------
# 10. TWO-TOWER MODEL WITH IN-BATCH NEGATIVES
# --------------------------------------------------

class TwoTowerTrainer(tf.keras.Model):

    def __init__(self, query_tower, candidate_tower):

        super().__init__()

        self.query_tower = query_tower
        self.candidate_tower = candidate_tower

        self.loss_tracker = tf.keras.metrics.Mean(
            name="loss"
        )

    @property
    def metrics(self):
        return [self.loss_tracker]

    def call(self, inputs, training=False):

        query_inputs = {
            key: inputs[key]
            for key in self.query_tower.input_names
        }

        candidate_inputs = {
            key: inputs[key]
            for key in self.candidate_tower.input_names
        }

        query_embeddings = self.query_tower(
            query_inputs,
            training=training
        )

        candidate_embeddings = self.candidate_tower(
            candidate_inputs,
            training=training
        )

        return query_embeddings, candidate_embeddings

    def calculate_loss(self, inputs, training):

        query_embeddings, candidate_embeddings = self(
            inputs,
            training=training
        )

        # Each positive pair is in the same batch position.
        # Other candidates in the batch become negatives.

        logits = tf.matmul(
            query_embeddings,
            candidate_embeddings,
            transpose_b=True
        )

        logits = logits / 0.07

        labels = tf.range(
            tf.shape(logits)[0]
        )

        loss = tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(
                labels,
                logits,
                from_logits=True
            )
        )

        return loss

    def train_step(self, data):

        inputs = data[0] if isinstance(data, tuple) else data

        with tf.GradientTape() as tape:

            loss = self.calculate_loss(
                inputs,
                training=True
            )

        gradients = tape.gradient(
            loss,
            self.trainable_variables
        )

        self.optimizer.apply_gradients(
            zip(gradients, self.trainable_variables)
        )

        self.loss_tracker.update_state(loss)

        return {
            "loss": self.loss_tracker.result()
        }

    def test_step(self, data):

        inputs = data[0] if isinstance(data, tuple) else data

        loss = self.calculate_loss(
            inputs,
            training=False
        )

        self.loss_tracker.update_state(loss)

        return {
            "loss": self.loss_tracker.result()
        }


# --------------------------------------------------
# 11. BUILD TRAINING DATASETS
# --------------------------------------------------

def make_dataset(df, training=True):

    query_inputs = create_inputs(
        df,
        QUERY_CAT,
        QUERY_NUM,
        "q"
    )

    candidate_inputs = create_inputs(
        df,
        ITEM_CAT,
        ITEM_NUM,
        "c"
    )

    combined = {
        **query_inputs,
        **candidate_inputs
    }

    dataset = tf.data.Dataset.from_tensor_slices(
        combined
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=min(len(df), 50000),
            seed=RANDOM_SEED
        )

    dataset = dataset.batch(
        BATCH_SIZE,
        drop_remainder=training
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# --------------------------------------------------
# 12. TRAIN THE MODEL
# --------------------------------------------------

def train_model(train_pd, val_pd, vocabularies):

    print("\n[3/8] Building Query Tower...")

    query_tower = build_tower(
        QUERY_CAT,
        QUERY_NUM,
        vocabularies,
        "q"
    )

    print("\n[4/8] Building Candidate Tower...")

    candidate_tower = build_tower(
        ITEM_CAT,
        ITEM_NUM,
        vocabularies,
        "c"
    )

    print("\n[5/8] Creating two-tower trainer...")

    trainer = TwoTowerTrainer(
        query_tower,
        candidate_tower
    )

    trainer.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        )
    )

    train_ds = make_dataset(
        train_pd,
        training=True
    )

    val_ds = make_dataset(
        val_pd,
        training=False
    )

    print("\n[6/8] Starting model training...")

    history = trainer.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        verbose=1
    )

    # Save towers
    query_tower.save(
        str(MODEL_DIR / "week2_query_tower.keras")
    )

    candidate_tower.save(
        str(MODEL_DIR / "week2_candidate_tower.keras")
    )

    # Save preprocessing information
    with open(
        MODEL_DIR / "week2_preprocessing.pkl",
        "wb"
    ) as f:

        pickle.dump(
            {
                "vocabularies": vocabularies,
                "query_cat": QUERY_CAT,
                "query_num": QUERY_NUM,
                "item_cat": ITEM_CAT,
                "item_num": ITEM_NUM
            },
            f
        )

    # Save history
    history_df = pd.DataFrame(
        history.history
    )

    history_df.to_csv(
        OUTPUT_DIR / "week2_training_history.csv",
        index=False
    )

    print("\nBoth towers saved successfully.")

    return query_tower, candidate_tower, history


# --------------------------------------------------
# 13. RECOMMENDATION EVALUATION
# --------------------------------------------------

def evaluate_model(
    query_tower,
    candidate_tower,
    train_pd,
    val_pd
):

    print("\n[7/8] Evaluating recommendation quality...")

    # Use a sampled candidate catalog from training
    # and add every validation positive item.

    train_items = (
        train_pd[ITEM_CAT + ITEM_NUM]
        .drop_duplicates(subset=["article_id"])
    )

    if len(train_items) > 5000:

        train_items = train_items.sample(
            n=5000,
            random_state=RANDOM_SEED
        )

    val_items = (
        val_pd[ITEM_CAT + ITEM_NUM]
        .drop_duplicates(subset=["article_id"])
    )

    catalog = pd.concat(
        [train_items, val_items],
        ignore_index=True
    )

    catalog = catalog.drop_duplicates(
        subset=["article_id"]
    ).reset_index(drop=True)

    # Encode candidate catalog
    # The data has already been encoded using training vocabularies.

    candidate_inputs = create_inputs(
        catalog,
        ITEM_CAT,
        ITEM_NUM,
        "c"
    )

    candidate_embeddings = candidate_tower.predict(
        candidate_inputs,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    candidate_ids = catalog[
        "article_id"
    ].to_numpy()

    candidate_index = {
        article_id: index
        for index, article_id in enumerate(candidate_ids)
    }

    # Validation query embeddings
    query_inputs = create_inputs(
        val_pd,
        QUERY_CAT,
        QUERY_NUM,
        "q"
    )

    query_embeddings = query_tower.predict(
        query_inputs,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    true_items = val_pd[
        "article_id"
    ].to_numpy()

    recalls = {5: [], 10: [], 20: []}
    ndcgs = {5: [], 10: [], 20: []}

    # Chunked evaluation prevents a huge similarity matrix.
    chunk_size = 128

    for start in range(0, len(query_embeddings), chunk_size):

        end = min(
            start + chunk_size,
            len(query_embeddings)
        )

        scores = np.matmul(
            query_embeddings[start:end],
            candidate_embeddings.T
        )

        batch_true = true_items[start:end]

        for row_index, true_item in enumerate(batch_true):

            target_index = candidate_index.get(
                true_item
            )

            if target_index is None:
                continue

            row_scores = scores[row_index]

            target_score = row_scores[target_index]

            # Rank of the correct article.
            rank = 1 + np.sum(
                row_scores > target_score
            )

            for k in [5, 10, 20]:

                hit = rank <= k

                recalls[k].append(
                    float(hit)
                )

                if hit:

                    ndcgs[k].append(
                        float(1.0 / np.log2(rank + 1))
                    )

                else:

                    ndcgs[k].append(0.0)

    metrics = {}

    for k in [5, 10, 20]:

        metrics[f"Recall@{k}"] = (
            float(np.mean(recalls[k]))
            if recalls[k] else 0.0
        )

        metrics[f"NDCG@{k}"] = (
            float(np.mean(ndcgs[k]))
            if ndcgs[k] else 0.0
        )

    metrics["validation_queries"] = len(val_pd)

    metrics["candidate_catalog_size"] = len(catalog)

    print("\nEvaluation results:")

    for name, value in metrics.items():

        print(f"{name}: {value}")

    with open(
        OUTPUT_DIR / "week2_evaluation.json",
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    return metrics


# --------------------------------------------------
# 14. MAIN PIPELINE
# --------------------------------------------------

def run_week2():

    print("\n===================================")
    print("H&M WEEK 2 TWO-TOWER PIPELINE")
    print("===================================")

    spark = create_spark()

    try:

        # Step 1
        train_pd, val_pd = load_data(spark)

    finally:

        spark.stop()

    # Step 2
    (
        train_pd,
        val_pd,
        vocabularies,
        numeric_stats
    ) = preprocess_data(
        train_pd,
        val_pd
    )

    # Save numerical preprocessing statistics
    with open(
        MODEL_DIR / "week2_numeric_stats.json",
        "w"
    ) as f:

        json.dump(
            numeric_stats,
            f,
            indent=4
        )

    # Step 3–6
    query_tower, candidate_tower, history = train_model(
        train_pd,
        val_pd,
        vocabularies
    )

    # Step 7
    metrics = evaluate_model(
        query_tower,
        candidate_tower,
        train_pd,
        val_pd
    )

    print("\n===================================")
    print("WEEK 2 PIPELINE COMPLETED")
    print("===================================")

    print("Models:", MODEL_DIR)
    print("Results:", OUTPUT_DIR)

    return metrics


if __name__ == "__main__":

    run_week2()
