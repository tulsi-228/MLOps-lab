from pyspark.sql import SparkSession
from pymongo import MongoClient

# =========================================================
# SPARK SESSION
# =========================================================

spark = (
    SparkSession.builder
    .appName("LoadHeatShieldClusters")
    .master("local[*]")
    .getOrCreate()
)

# =========================================================
# READ K-MEANS OUTPUT FROM HDFS
# =========================================================

cluster_path = "hdfs://localhost:9000/heatshield/clusters/"

df = spark.read.csv(
    cluster_path,
    header=True,
    inferSchema=True
)

print("Cluster data loaded from HDFS")
print("Total records:", df.count())
print("Columns:", df.columns)
# =========================================================
# CONVERT TO PANDAS
# =========================================================

pandas_df = df.toPandas()

# =========================================================
# MONGODB CONNECTION
# =========================================================

client = MongoClient("mongodb://localhost:27017/")

db = client["HeatShield"]
collection = db["clusters"]

# Clear previous data
collection.delete_many({})

# Convert records to dictionaries
records = pandas_df.to_dict("records")

# Insert
if records:
    collection.insert_many(records)

print("Clusters inserted into MongoDB:", len(records))

# =========================================================
# VERIFY
# =========================================================

print(
    "MongoDB cluster document count:",
    collection.count_documents({})
)

print("\nCluster distribution:")
for cluster in sorted(pandas_df["Cluster"].unique()):
    count = len(
        pandas_df[pandas_df["Cluster"] == cluster]
    )
    print(f"Cluster {cluster}: {count}")

client.close()

spark.stop()

print("\nCluster loading completed successfully!")