
import json
import pickle

from pathlib import Path

import faiss
import numpy as np
import redis
import tensorflow as tf

from redis.exceptions import ResponseError

from . import week4_config as config


class RecommendationService:

    def __init__(self):

        self.query_model = None
        self.prep = None
        self.redis_client = None
        self.index = None
        self.article_ids = []

        self.faiss_metric = None

    # --------------------------------------------------
    # LOAD ALL WEEK 2 AND WEEK 3 ARTIFACTS
    # --------------------------------------------------

    def load(self):

        print("Loading Week 4 recommendation service...")

        # 1. Load Week 2 query tower
        self.query_model = tf.keras.models.load_model(
            str(config.QUERY_MODEL_PATH),
            compile=False
        )

        print("Query tower loaded.")

        # 2. Load preprocessing
        with open(
            config.PREPROCESSING_PATH,
            "rb"
        ) as file:

            self.prep = pickle.load(file)

        print("Preprocessing configuration loaded.")

        # 3. Validate embedding dimension
        embedding_dim = self.prep.get("embedding_dim")

        if embedding_dim != config.EMBEDDING_DIM:

            raise ValueError(
                f"Preprocessing dimension is {embedding_dim}, "
                f"but config expects {config.EMBEDDING_DIM}."
            )

        # 4. Load FAISS index
        self.index = faiss.read_index(
            str(config.FAISS_INDEX_PATH)
        )

        print("FAISS index loaded.")

        if self.index.ntotal == 0:

            raise ValueError(
                "FAISS index contains no indexed articles."
            )

        if self.index.d != config.EMBEDDING_DIM:

            raise ValueError(
                f"Expected {config.EMBEDDING_DIM}D FAISS index, "
                f"got {self.index.d}D."
            )

        # 5. Detect FAISS metric
        self.faiss_metric = self.index.metric_type

        if self.faiss_metric not in (
            faiss.METRIC_INNER_PRODUCT,
            faiss.METRIC_L2
        ):

            raise ValueError(
                f"Unsupported FAISS metric: {self.faiss_metric}"
            )

        print(
            "FAISS metric:",
            "Inner Product"
            if self.faiss_metric == faiss.METRIC_INNER_PRODUCT
            else "L2 Distance"
        )

        # 6. Load article ID mapping
        with open(
            config.ARTICLE_IDS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            article_data = json.load(file)

        self.article_ids = self._parse_article_ids(
            article_data
        )

        if len(self.article_ids) != self.index.ntotal:

            raise ValueError(
                "Article ID mapping and FAISS index size mismatch. "
                f"IDs: {len(self.article_ids)}, "
                f"Index: {self.index.ntotal}"
            )

        print(
            f"{len(self.article_ids):,} article IDs loaded."
        )

        # 7. Validate model inputs
        expected_inputs = {
            tensor.name.split(":")[0]
            for tensor in self.query_model.inputs
        }

        required_inputs = {
            "q_customer_id",
            "q_age_bucket",
            "q_club_member_status",
            "q_fashion_news_frequency",
            "q_sales_channel",
            "q_numeric"
        }

        if expected_inputs != required_inputs:

            raise ValueError(
                "Unexpected query tower inputs.\n"
                f"Expected: {required_inputs}\n"
                f"Found: {expected_inputs}"
            )

        # 8. Connect Redis
        self.redis_client = redis.Redis.from_url(
            config.REDIS_URL,
            decode_responses=True
        )

        self.redis_client.ping()

        print("Redis connected successfully.")

        print("------------------------------------")
        print("WEEK 4 SERVICE LOADED SUCCESSFULLY")
        print("------------------------------------")

    # --------------------------------------------------
    # ARTICLE ID FORMAT HANDLING
    # --------------------------------------------------

    @staticmethod
    def _parse_article_ids(data):

        if isinstance(data, list):

            return [str(item) for item in data]

        if isinstance(data, dict):

            if "article_ids" in data:

                ids = data["article_ids"]

                if not isinstance(ids, list):

                    raise ValueError(
                        "'article_ids' must contain a list."
                    )

                return [str(item) for item in ids]

            # Support dictionaries such as:
            # {"0": "0108775015", "1": "0108775044"}

            if all(str(key).isdigit() for key in data):

                ordered = sorted(
                    data.items(),
                    key=lambda item: int(item[0])
                )

                return [
                    str(value)
                    for _, value in ordered
                ]

            # Other dictionaries: preserve JSON insertion order.
            return [
                str(value)
                for value in data.values()
            ]

        raise TypeError(
            "Unsupported article_ids.json format."
        )

    # --------------------------------------------------
    # REDIS PROFILE RETRIEVAL
    # --------------------------------------------------

    def _get_redis_record(self, key):

        # First try Redis string.
        try:

            value = self.redis_client.get(key)

            if value:

                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError:
                    parsed = None

                if isinstance(parsed, dict):
                    return parsed

                if parsed is not None:
                    raise ValueError(
                        f"Redis key {key} must contain a JSON object."
                    )

        except ResponseError:
            # Key may be a Redis hash.
            pass

        # Then try Redis hash.
        try:

            value = self.redis_client.hgetall(key)

            if value:
                return value

        except ResponseError:
            pass

        return None

    def get_customer(self, customer_id):

        key = config.CUSTOMER_PREFIX + str(customer_id)

        profile = self._get_redis_record(key)

        if profile is None:
            return None

        # Support nested structures such as:
        # {"features": {...}}
        # {"profile": {...}}

        for nested_key in ("features", "profile"):

            nested = profile.get(nested_key)

            if isinstance(nested, dict):

                profile = {
                    **profile,
                    **nested
                }

        return profile

    # --------------------------------------------------
    # ARTICLE METADATA
    # --------------------------------------------------

    def get_article_metadata(self, article_id):

        key = config.ARTICLE_PREFIX + str(article_id)

        metadata = self._get_redis_record(key)

        if metadata is None:
            return {}

        return metadata

    # --------------------------------------------------
    # CATEGORICAL ENCODING
    # --------------------------------------------------

    def encode_category(self, feature, value):

        vocab = self.prep["vocabularies"].get(
            feature,
            {}
        )

        if value is None:

            return 0

        # Support string or numeric category representations.
        encoded = vocab.get(str(value))

        if encoded is None:

            encoded = vocab.get(value)

        if encoded is None:

            return 0

        return int(encoded)

    # --------------------------------------------------
    # BUILD QUERY TOWER INPUTS
    # --------------------------------------------------

    def build_query_inputs(
        self,
        customer_id,
        profile
    ):

        profile = dict(profile)

        profile.setdefault(
            "customer_id",
            customer_id
        )

        query_cat = self.prep["query_cat"]

        query_num = self.prep["query_num"]

        stats = self.prep["numeric_stats"]

        input_names = {

            "customer_id": "q_customer_id",

            "age_bucket": "q_age_bucket",

            "club_member_status": "q_club_member_status",

            "fashion_news_frequency":
                "q_fashion_news_frequency",

            "sales_channel": "q_sales_channel"
        }

        inputs = {}

        # ------------------------------------------
        # CATEGORICAL FEATURES
        # ------------------------------------------

        for feature in query_cat:

            if feature not in input_names:

                raise ValueError(
                    f"Unknown categorical feature: {feature}"
                )

            model_name = input_names[feature]

            raw_value = profile.get(feature)

            encoded_value = self.encode_category(
                feature,
                raw_value
            )

            inputs[model_name] = np.asarray(
                [encoded_value],
                dtype=np.int32
            )

        # ------------------------------------------
        # NUMERICAL FEATURES
        # ------------------------------------------

        numeric_values = []

        for feature in query_num:

            if feature not in stats:

                raise ValueError(
                    f"Missing numerical statistics for {feature}"
                )

            stat = stats[feature]

            raw_value = profile.get(feature)

            try:

                if raw_value is None:
                    raise ValueError("Missing value")

                value = float(raw_value)

                if not np.isfinite(value):
                    raise ValueError("Invalid numeric value")

            except (TypeError, ValueError):

                value = float(stat["median"])

            mean = float(stat["mean"])

            std = float(stat["std"])

            if not np.isfinite(std) or std == 0:
                std = 1.0

            standardized = (
                value - mean
            ) / std

            numeric_values.append(
                standardized
            )

        inputs["q_numeric"] = np.asarray(
            [numeric_values],
            dtype=np.float32
        )

        # ------------------------------------------
        # VALIDATE MODEL INPUTS
        # ------------------------------------------

        expected = {
            tensor.name.split(":")[0]
            for tensor in self.query_model.inputs
        }

        if set(inputs.keys()) != expected:

            raise ValueError(
                "Query model input mismatch.\n"
                f"Created: {set(inputs.keys())}\n"
                f"Expected: {expected}"
            )

        return inputs

    # --------------------------------------------------
    # GENERATE CUSTOMER EMBEDDING
    # --------------------------------------------------

    def generate_customer_embedding(
        self,
        customer_id,
        profile
    ):

        query_inputs = self.build_query_inputs(
            customer_id,
            profile
        )

        embedding = self.query_model.predict(
            query_inputs,
            verbose=0
        )

        embedding = np.asarray(
            embedding,
            dtype=np.float32
        )

        if embedding.shape != (
            1,
            config.EMBEDDING_DIM
        ):

            raise ValueError(
                "Invalid customer embedding shape: "
                f"{embedding.shape}"
            )

        if not np.all(np.isfinite(embedding)):

            raise ValueError(
                "Customer embedding contains invalid values."
            )

        return embedding

    # --------------------------------------------------
    # FAISS SEARCH
    # --------------------------------------------------

    def search_articles(
        self,
        query_embedding,
        top_k
    ):

        query = query_embedding.copy()

        # For Inner Product, cosine similarity is valid
        # only if both query and indexed item vectors
        # were L2-normalized.

        if self.faiss_metric == faiss.METRIC_INNER_PRODUCT:

            norm = np.linalg.norm(
                query,
                axis=1,
                keepdims=True
            )

            query /= np.maximum(
                norm,
                1e-12
            )

        # For L2, preserve the original query vector.
        # Normalizing it here would change the distances.

        k = min(
            int(top_k),
            self.index.ntotal
        )

        scores, indices = self.index.search(
            query,
            k
        )

        results = []

        for score, position in zip(
            scores[0],
            indices[0]
        ):

            if position < 0:
                continue

            article_id = str(
                self.article_ids[int(position)]
            )

            metadata = self.get_article_metadata(
                article_id
            )

            # Flatten metadata for the frontend,
            # while retaining the complete product object.

            result = {
                "rank": len(results) + 1,
                "article_id": article_id,
                "score": float(score),
                "score_type": (
                    "inner_product"
                    if self.faiss_metric == faiss.METRIC_INNER_PRODUCT
                    else "squared_l2_distance"
                ),
                "product": metadata
            }

            for field in (
                "product_type_name",
                "product_group_name",
                "colour_group_name",
                "garment_group_name",
                "index_name",
                "image_url",
                "price"
            ):

                if field in metadata:

                    result[field] = metadata[field]

            results.append(result)

        return results

    # --------------------------------------------------
    # MAIN RECOMMENDATION FUNCTION
    # --------------------------------------------------

    def recommend(
        self,
        customer_id,
        top_k=10
    ):

        if self.query_model is None:
            raise RuntimeError(
                "Recommendation service has not been loaded."
            )

        if not str(customer_id).strip():

            raise ValueError(
                "Customer ID cannot be empty."
            )

        if isinstance(top_k, bool) or not isinstance(top_k, int):

            raise ValueError(
                "top_k must be an integer."
            )

        if top_k < 1 or top_k > 100:

            raise ValueError(
                "top_k must be between 1 and 100."
            )

        # 1. Retrieve customer profile
        profile = self.get_customer(customer_id)

        if profile is None:

            raise LookupError(
                f"Customer {customer_id} not found in Redis."
            )

        # 2. Generate customer embedding
        query_embedding = self.generate_customer_embedding(
            customer_id,
            profile
        )

        # 3. Search FAISS
        recommendations = self.search_articles(
            query_embedding,
            top_k
        )

        # 4. Return API-ready result
        return {

            "customer_id": str(customer_id),

            "embedding_dimension": config.EMBEDDING_DIM,

            "recommendation_count": len(recommendations),

            "strategy": "two_tower_faiss",

            "faiss_metric": (
                "inner_product"
                if self.faiss_metric == faiss.METRIC_INNER_PRODUCT
                else "squared_l2_distance"
            ),

            "recommendations": recommendations
        }
