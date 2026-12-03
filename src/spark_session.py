
from pyspark.sql import SparkSession


def get_spark():

    spark = (
        SparkSession.builder
        .appName("ContextAwareNeuralRecommendation")
        .master("local[2]")

        # Distributed processing
        .config("spark.sql.shuffle.partitions", "48")
        .config("spark.default.parallelism", "4")

        # Adaptive query execution
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.sql.adaptive.skewJoin.enabled", "true")
        .config(
            "spark.sql.adaptive.advisoryPartitionSizeInBytes",
            "64m"
        )

        # Input partition optimization
        .config("spark.sql.files.maxPartitionBytes", "64m")

        # Parquet
        .config("spark.sql.parquet.compression.codec", "snappy")

        # Avoid oversized query plans in logs
        .config("spark.sql.debug.maxToStringFields", "100")

        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    print("\nSPARK SESSION INITIALIZED")
    print("Spark version:", spark.version)
    print("Master:", spark.sparkContext.master)
    print(
        "Driver memory:",
        spark.sparkContext.getConf().get(
            "spark.driver.memory", "Check JVM configuration"
        )
    )
    print(
        "Shuffle partitions:",
        spark.conf.get("spark.sql.shuffle.partitions")
    )

    return spark
