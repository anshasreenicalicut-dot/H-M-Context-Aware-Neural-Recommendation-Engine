
import json
import numpy as np
import faiss

from .week3_config import (
    INDEX_DIR,
    ANN_M,
    ANN_EF_CONSTRUCTION,
    ANN_EF_SEARCH,
)


def build_and_save_hnsw(vectors, article_ids):

    # --------------------------------------------------
    # 1. VALIDATE INPUTS
    # --------------------------------------------------

    vectors = np.asarray(vectors, dtype=np.float32)
    article_ids = [str(x) for x in article_ids]

    if vectors.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding matrix, got {vectors.shape}"
        )

    if len(vectors) == 0:
        raise ValueError("No item vectors available.")

    if len(vectors) != len(article_ids):
        raise ValueError(
            f"Embedding count ({len(vectors)}) does not "
            f"match article ID count ({len(article_ids)})."
        )

    if len(set(article_ids)) != len(article_ids):
        raise ValueError("Duplicate article IDs detected.")

    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    # --------------------------------------------------
    # 2. NORMALIZE EMBEDDINGS
    # --------------------------------------------------

    vectors = np.ascontiguousarray(vectors.copy())

    norms = np.linalg.norm(vectors, axis=1)

    if np.any(norms < 1e-12):
        raise ValueError("Zero-length item embedding detected.")

    faiss.normalize_L2(vectors)

    dimension = vectors.shape[1]

    print("\n========== FAISS INDEX BUILD ==========")
    print("Number of items:", len(article_ids))
    print("Embedding dimension:", dimension)

    # --------------------------------------------------
    # 3. BUILD HNSW INDEX
    # --------------------------------------------------

    index = faiss.IndexHNSWFlat(
        dimension,
        ANN_M,
        faiss.METRIC_INNER_PRODUCT
    )

    index.hnsw.efConstruction = ANN_EF_CONSTRUCTION
    index.hnsw.efSearch = ANN_EF_SEARCH

    index.add(vectors)

    # --------------------------------------------------
    # 4. SAVE INDEX AND ARTICLE IDS
    # --------------------------------------------------

    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    index_path = INDEX_DIR / "items_hnsw.index"
    ids_path = INDEX_DIR / "article_ids.json"

    faiss.write_index(index, str(index_path))

    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(article_ids, f, ensure_ascii=False)

    print("\nFAISS index successfully created.")
    print("Total indexed items:", index.ntotal)
    print("Embedding dimensions:", index.d)
    print("Index path:", index_path)
    print("Article mapping:", ids_path)

    return index, article_ids, index_path, ids_path


# ======================================================
# LOAD SAVED INDEX
# ======================================================

def load_hnsw_index():

    index_path = INDEX_DIR / "items_hnsw.index"
    ids_path = INDEX_DIR / "article_ids.json"

    if not index_path.exists():
        raise FileNotFoundError(
            "FAISS index not found. Run Week 3 export first."
        )

    if not ids_path.exists():
        raise FileNotFoundError(
            "Article ID mapping not found."
        )

    index = faiss.read_index(str(index_path))

    with open(ids_path, "r", encoding="utf-8") as f:
        article_ids = json.load(f)

    if index.ntotal != len(article_ids):
        raise ValueError(
            "FAISS index count does not match article ID mapping."
        )

    print("\nFAISS index loaded successfully.")
    print("Indexed items:", index.ntotal)
    print("Dimensions:", index.d)

    return index, article_ids


# ======================================================
# TOP-K SIMILARITY SEARCH
# ======================================================

def search_top_k(
    index,
    article_ids,
    query_vector,
    top_k=10
):

    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if index.ntotal != len(article_ids):
        raise ValueError("Index and article mapping are inconsistent.")

    query = np.asarray(
        query_vector,
        dtype=np.float32
    ).reshape(1, -1)

    if query.shape[1] != index.d:
        raise ValueError(
            f"Query dimension {query.shape[1]} does not "
            f"match index dimension {index.d}."
        )

    if not np.isfinite(query).all():
        raise ValueError("Query embedding contains invalid values.")

    if np.linalg.norm(query) < 1e-12:
        raise ValueError("Query embedding has zero length.")

    query = np.ascontiguousarray(query.copy())

    faiss.normalize_L2(query)

    k = min(top_k, index.ntotal)

    scores, positions = index.search(query, k)

    results = []

    for score, position in zip(scores[0], positions[0]):

        if position < 0:
            continue

        results.append({
            "article_id": article_ids[int(position)],
            "similarity": float(score)
        })

    return results
