from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, current_timestamp, to_timestamp
from pyspark.sql.types import StructType, StructField, StringType, BooleanType
from schema_manager import SchemaManager

spark = (
    SparkSession.builder
    .appName("IoT-Schema-Drift-Pipeline")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    .config("spark.jars.packages", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0,io.delta:delta-spark_2.12:3.1.0")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

manager = SchemaManager(schema_dir="schemas")

eval_schema = StructType([
    StructField("is_valid", BooleanType(), False),
    StructField("error", StringType(), True),
    StructField("payload", StringType(), False)
])

@udf(returnType=eval_schema)
def validate_and_normalize_udf(raw_val: str):
    return manager.evaluate_record(raw_val)

def process_micro_batch(batch_df, batch_id: int):
    if batch_df.isEmpty():
        return

    evaluated_df = batch_df.withColumn("eval", validate_and_normalize_udf(col("raw_json")))
    valid_df = evaluated_df.filter(col("eval.is_valid") == True)
    dlq_df = (
        evaluated_df.filter(col("eval.is_valid") == False)
        .select(
            col("raw_json"),
            col("eval.error").alias("failure_reason"),
            current_timestamp().alias("failed_at")
        )
    )

    if not dlq_df.isEmpty():
        dlq_df.write.format("delta").mode("append").save("warehouse/iot_dlq")

    if not valid_df.isEmpty():
        json_rdd = valid_df.select("eval.payload").rdd.map(lambda r: r[0])
        structured_df = spark.read.json(json_rdd)
        analytics_df = (
            structured_df
            .withColumn("event_timestamp", to_timestamp(col("timestamp")))
            .withColumn("ingested_at", current_timestamp())
            .drop("timestamp")
        )
        (
            analytics_df.write
            .format("delta")
            .mode("append")
            .option("mergeSchema", "true")
            .save("warehouse/iot_telemetry_silver")
        )
        print(f"Batch {batch_id}: Committed {analytics_df.count()} records to Delta Lakehouse.")

if __name__ == "__main__":
    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", "localhost:9092")
        .option("subscribe", "iot-telemetry")
        .option("startingOffsets", "latest")
        .load()
    )
    parsed_stream = raw_stream.selectExpr("CAST(value AS STRING) as raw_json")
    query = (
        parsed_stream.writeStream
        .foreachBatch(process_micro_batch)
        .option("checkpointLocation", "checkpoints/iot_pipeline")
        .trigger(processingTime="5 seconds")
        .start()
    )
    query.awaitTermination()
