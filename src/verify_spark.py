
from pyspark.sql import SparkSession
import os

print("HADOOP_HOME:", os.environ.get("HADOOP_HOME"))

spark = (
    SparkSession.builder
    .appName("HadoopVerification")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:
    print("\nHADOOP VERSION:")
    print(
        spark._jvm.org.apache.hadoop.util.VersionInfo.getVersion()
    )

    print("\nNATIVE LIBRARY STATUS:")
    print(
        spark._jvm.org.apache.hadoop.util.NativeCodeLoader
        .isNativeCodeLoaded()
    )

    print("\nTESTING PARQUET WRITE:")

    test_path = "outputs/hadoop_test"

    test_df = spark.range(10)

    test_df.write.mode("overwrite").parquet(test_path)

    print("Parquet write successful!")

    print("\nTESTING PARQUET READ:")

    result = spark.read.parquet(test_path)

    result.show()

    print("PARQUET READ SUCCESSFUL!")

finally:
    spark.stop()
