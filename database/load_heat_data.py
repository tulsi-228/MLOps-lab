from pyspark.sql import SparkSession
from pymongo import MongoClient

# -----------------------------
# Start Spark
# -----------------------------
spark = SparkSession.builder \
    .appName("HeatShield_Complete_Data_Load") \
    .getOrCreate()

print("\n========== HEATSHIELD COMPLETE DATA LOAD ==========\n")

# -----------------------------
# Read complete heat-risk data
# -----------------------------
input_path = "hdfs://localhost:9000/heatshield/heat_risk/"

df = spark.read.option("header", True).option("inferSchema", True).csv(input_path)
print("Total records:", df.count())

# -----------------------------
# Select dashboard columns
# -----------------------------
columns = [
    "LST_C",
    "NDVI",
    "NDBI",
    "NDWI",
    "Albedo",
    "Built_Fraction",
    "Population",
    "Elevation",
    "latitude",
    "longitude",
    "year",
    "Heat_Risk_Score",
    "Risk_Category"
]

df = df.select(*columns)

print("\nData preview:")
df.show(5, truncate=False)

# -----------------------------
# Convert to Pandas
# -----------------------------
pandas_df = df.toPandas()

# -----------------------------
# Connect to MongoDB
# -----------------------------
client = MongoClient("mongodb://localhost:27017/")

db = client["HeatShield"]
collection = db["heat_data"]

# Remove old data if rerunning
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

# -----------------------------
# Risk distribution
# -----------------------------
print("\nRisk distribution in MongoDB:")

for category in ["LOW", "MODERATE", "HIGH", "EXTREME"]:
    count = collection.count_documents({"Risk_Category": category})
    print(f"{category:10s}: {count}")

print("\n========== COMPLETE DATA LOAD FINISHED ==========\n")

client.close()
spark.stop()