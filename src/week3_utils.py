
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd

from .week3_config import (
    MODEL_DIR,
    QUERY_CAT,
    QUERY_NUM,
    ITEM_CAT,
    ITEM_NUM,
    EMBEDDING_DIM,
)


PREPROCESSING_PATH = MODEL_DIR / "week2_preprocessing.pkl"


# ============================================================
# 1. LOAD WEEK 2 PREPROCESSING ARTIFACTS
# ============================================================

@lru_cache(maxsize=1)
def load_week2_preprocessing():

    if not PREPROCESSING_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessing file not found: {PREPROCESSING_PATH}"
        )

    with open(PREPROCESSING_PATH, "rb") as f:
        prep = pickle.load(f)

    required_keys = [
        "vocabularies",
        "numeric_stats",
        "query_cat",
        "query_num",
        "item_cat",
        "item_num",
    ]

    missing = [
        key for key in required_keys
        if key not in prep
    ]

    if missing:
        raise KeyError(
            f"Missing preprocessing keys: {missing}"
        )

    return prep


# ============================================================
# 2. VALIDATE WEEK 2 FEATURE CONFIGURATION
# ============================================================

def validate_feature_configuration(prep, tower):

    if tower == "query":

        if QUERY_CAT != prep["query_cat"]:
            raise ValueError(
                "QUERY_CAT does not match Week 2 preprocessing.\n"
                f"Week 2: {prep['query_cat']}\n"
                f"Week 3: {QUERY_CAT}"
            )

        if QUERY_NUM != prep["query_num"]:
            raise ValueError(
                "QUERY_NUM does not match Week 2 preprocessing.\n"
                f"Week 2: {prep['query_num']}\n"
                f"Week 3: {QUERY_NUM}"
            )

    elif tower == "candidate":

        if ITEM_CAT != prep["item_cat"]:
            raise ValueError(
                "ITEM_CAT does not match Week 2 preprocessing.\n"
                f"Week 2: {prep['item_cat']}\n"
                f"Week 3: {ITEM_CAT}"
            )

        if ITEM_NUM != prep["item_num"]:
            raise ValueError(
                "ITEM_NUM does not match Week 2 preprocessing.\n"
                f"Week 2: {prep['item_num']}\n"
                f"Week 3: {ITEM_NUM}"
            )

    else:
        raise ValueError(
            "Tower must be 'query' or 'candidate'."
        )


# ============================================================
# 3. CATEGORICAL ENCODING
# ============================================================

def encode_categorical_column(series, vocabulary, column):

    if not isinstance(vocabulary, dict):
        raise TypeError(
            f"Vocabulary for {column} must be a dictionary."
        )

    values = series.fillna("Unknown").astype(str)

    encoded = values.map(vocabulary).fillna(0)

    return encoded.to_numpy(dtype=np.int32)


# ============================================================
# 4. NUMERIC STATISTICS
# ============================================================

def get_numeric_statistics(stats, column):
    """
    Supports common per-feature statistics formats:

    Format A:
        {
            "age": {
                "mean": 30,
                "std": 10,
                "median": 29
            }
        }

    Format B:
        {
            "age": {
                "mean": 30,
                "std": 10
            }
        }

    Format C:
        {
            "mean": {"age": 30},
            "std": {"age": 10}
        }

    Unsupported structures raise an error instead of
    silently applying incorrect normalization.
    """

    if not isinstance(stats, dict):
        raise TypeError(
            "numeric_stats must be a dictionary."
        )

    # Format A or B
    if column in stats:

        feature_stats = stats[column]

        if isinstance(feature_stats, dict):

            if "mean" in feature_stats and "std" in feature_stats:

                mean = float(feature_stats["mean"])
                std = float(feature_stats["std"])

                median = float(
                    feature_stats.get("median", mean)
                )

                return mean, std, median

    # Format C
    if (
        "mean" in stats
        and "std" in stats
        and isinstance(stats["mean"], dict)
        and isinstance(stats["std"], dict)
    ):

        if column in stats["mean"] and column in stats["std"]:

            mean = float(stats["mean"][column])
            std = float(stats["std"][column])

            median = mean

            if (
                "median" in stats
                and isinstance(stats["median"], dict)
            ):
                median = float(
                    stats["median"].get(column, mean)
                )

            return mean, std, median

    raise ValueError(
        f"Could not identify mean/std statistics for '{column}'. "
        f"Available statistics keys: {list(stats.keys())}"
    )


# ============================================================
# 5. NUMERIC NORMALIZATION
# ============================================================

def normalize_numeric_features(
    df,
    numeric_columns,
    numeric_stats
):

    numeric_values = []

    for column in numeric_columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        mean, std, median = get_numeric_statistics(
            numeric_stats,
            column
        )

        if not np.isfinite(mean):
            raise ValueError(
                f"Invalid mean for {column}"
            )

        if not np.isfinite(std) or abs(std) < 1e-8:
            raise ValueError(
                f"Invalid standard deviation for {column}: {std}"
            )

        if not np.isfinite(median):
            median = mean

        values = values.replace(
            [np.inf, -np.inf],
            np.nan
        ).fillna(median)

        normalized = (
            values.to_numpy(dtype=np.float32) - mean
        ) / std

        numeric_values.append(normalized)

    return np.column_stack(
        numeric_values
    ).astype(np.float32)


# ============================================================
# 6. CREATE CUSTOMER / ITEM MODEL INPUTS
# ============================================================

def make_tower_inputs(df, tower):

    prep = load_week2_preprocessing()

    vocabularies = prep["vocabularies"]
    numeric_stats = prep["numeric_stats"]

    validate_feature_configuration(
        prep,
        tower
    )

    if tower == "query":

        cat_cols = prep["query_cat"]
        num_cols = prep["query_num"]

        prefix = "q_"
        numeric_name = "q_numeric"

        expected_width = 10

    elif tower == "candidate":

        cat_cols = prep["item_cat"]
        num_cols = prep["item_num"]

        prefix = "c_"
        numeric_name = "c_numeric"

        expected_width = 1

    else:
        raise ValueError(
            "Tower must be 'query' or 'candidate'."
        )

    # Check required columns
    missing = [
        column
        for column in cat_cols + num_cols
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features for {tower} tower: {missing}"
        )

    inputs = {}

    # --------------------------------------------------------
    # CATEGORICAL INPUTS
    # --------------------------------------------------------

    for column in cat_cols:

        if column not in vocabularies:
            raise KeyError(
                f"Vocabulary missing for {column}"
            )

        model_input_name = prefix + column

        inputs[model_input_name] = (
            encode_categorical_column(
                df[column],
                vocabularies[column],
                column
            )
        )

    # --------------------------------------------------------
    # NUMERIC INPUTS
    # --------------------------------------------------------

    numeric = normalize_numeric_features(
        df,
        num_cols,
        numeric_stats
    )

    if numeric.shape[1] != expected_width:

        raise ValueError(
            f"{numeric_name} expected {expected_width} features, "
            f"received {numeric.shape[1]}"
        )

    inputs[numeric_name] = numeric

    return inputs


# ============================================================
# 7. NORMALIZE SPARK ROW / DICTIONARY FOR REDIS
# ============================================================

def normalize_profile_record(record):

    result = {}

    for key, value in record.items():

        if value is None:
            result[key] = None

        elif hasattr(value, "isoformat"):
            result[key] = value.isoformat()

        elif isinstance(value, np.integer):
            result[key] = int(value)

        elif isinstance(value, np.floating):
            result[key] = float(value)

        elif isinstance(value, np.ndarray):
            result[key] = value.tolist()

        else:
            result[key] = value

    return result


# ============================================================
# 8. VALIDATE EMBEDDING DIMENSION
# ============================================================

def validate_embedding(embedding):

    embedding = np.asarray(
        embedding,
        dtype=np.float32
    )

    if embedding.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding matrix, received {embedding.shape}"
        )

    if embedding.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Expected embedding dimension {EMBEDDING_DIM}, "
            f"received {embedding.shape[1]}"
        )

    if not np.isfinite(embedding).all():
        raise ValueError(
            "Embedding contains NaN or infinite values."
        )

    return embedding
