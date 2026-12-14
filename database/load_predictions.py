from pyspark.sql import SparkSession
from pyspark.ml.linalg import DenseVector, SparseVector
from pymongo import MongoClient

# -----------------------------
# Start Spark
# -----------------------------
spark = SparkSession.builder \
    .appName("HeatShield_MongoDB_Load") \
    .getOrCreate()

print("\n========== HEATSHIELD MONGODB LOAD ==========\n")

# -----------------------------
# Read predictions from HDFS
# -----------------------------
input_path = "hdfs://localhost:9000/heatshield/predictions/"

df = spark.read.parquet(input_path)

print("Records read from HDFS:", df.count())

print("\nPrediction data:")
df.show(5, truncate=False)

# -----------------------------
# Convert Spark DataFrame
# to Pandas
# -----------------------------
pandas_df = df.toPandas()

# -----------------------------
# Convert Spark vectors
# to normal Python lists
# -----------------------------
if "probability" in pandas_df.columns:
    pandas_df["probability"] = pandas_df["probability"].apply(
        lambda x: x.toArray().tolist()
        if isinstance(x, (DenseVector, SparseVector))
        else x
    )

# Convert prediction from float to integer
if "prediction" in pandas_df.columns:
    pandas_df["prediction"] = pandas_df["prediction"].astype(int)

# -----------------------------
# Connect to MongoDB
# -----------------------------
client = MongoClient("mongodb://localhost:27017/")

db = client["HeatShield"]
collection = db["heat_predictions"]

# Remove previous records
collection.delete_many({})

# -----------------------------
# Convert to dictionaries
# -----------------------------
records = pandas_df.to_dict("records")

# -----------------------------
# Insert into MongoDB
# -----------------------------
if records:
    collection.insert_many(records)

print("\nRecords inserted into MongoDB:", len(records))

# -----------------------------
# Verify
# -----------------------------
mongo_count = collection.count_documents({})

print("MongoDB document count:", mongo_count)

print("\n========== MONGODB LOAD COMPLETED ==========\n")

client.close()
spark.stop()