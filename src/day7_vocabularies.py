import json
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from .config import *
from .spark_session import get_spark

def build_vocab(source_df, id_col, index_col, output_path):
    ids = (source_df.select(F.trim(F.col(id_col)).alias(id_col))
           .filter(F.col(id_col).isNotNull() & (F.col(id_col) != ""))
           .distinct())
    # ID 0 is reserved for OOV; known IDs begin at 1.
    vocab = ids.withColumn(index_col, F.row_number().over(Window.orderBy(F.col(id_col))).cast("long"))
    vocab.write.mode("overwrite").parquet(str(output_path))
    return vocab

def run():
    spark = get_spark("Week1_Day7_Vocabularies")
    customers = spark.read.options(**CSV_OPTIONS).option("inferSchema", "false").csv(str(CUSTOMERS_CSV))
    articles = spark.read.options(**CSV_OPTIONS).option("inferSchema", "false").csv(str(ARTICLES_CSV))

    user_path, item_path = VOCAB / "user_vocabulary", VOCAB / "item_vocabulary"
    user_path.parent.mkdir(parents=True, exist_ok=True)
    users = build_vocab(customers, "customer_id", "user_idx", user_path)
    items = build_vocab(articles, "article_id", "item_idx", item_path)

    summary = {
        "oov_index": 0,
        "known_user_count": users.count(),
        "known_item_count": items.count(),
        "user_embedding_input_dim": users.count() + 1,
        "item_embedding_input_dim": items.count() + 1
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "day7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("User vocabulary:"); users.show(5, truncate=False)
    print("Item vocabulary:"); items.show(5, truncate=False)
    spark.stop()

if __name__ == "__main__":
    run()
