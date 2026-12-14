from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.sql.functions import col

# ============================================================
# 1. CREATE SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("HeatShield_KMeans")
    .master("local[2]")
    .getOrCreate()
)

print("=" * 70)
print("HEATSHIELD - K-MEANS URBAN HEAT CLUSTERING")
print("=" * 70)


# ============================================================
# 2. READ HEAT RISK DATA FROM HDFS
# ============================================================

input_path = "hdfs://localhost:9000/heatshield/heat_risk/"

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(input_path)
)

print("\nData loaded from HDFS")
print("Number of records:", df.count())


# ============================================================
# 3. SELECT FEATURES FOR CLUSTERING
# ============================================================

features = [
    "LST_C",
    "NDVI",
    "NDBI",
    "NDWI",
    "Albedo",
    "Built_Fraction",
    "Population",
    "Elevation"
]

print("\nFeatures used for K-Means:")
for feature in features:
    print("-", feature)


# ============================================================
# 4. COMBINE FEATURES INTO A VECTOR
# ============================================================

assembler = VectorAssembler(
    inputCols=features,
    outputCol="raw_features"
)

assembled_df = assembler.transform(df)


# ============================================================
# 5. STANDARDIZE FEATURES
# ============================================================

scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="scaled_features",
    withMean=True,
    withStd=True
)

scaler_model = scaler.fit(assembled_df)

scaled_df = scaler_model.transform(assembled_df)


# ============================================================
# 6. TRAIN K-MEANS
# ============================================================

k = 4

kmeans = KMeans(
    k=k,
    seed=42,
    featuresCol="scaled_features",
    predictionCol="Cluster"
)

model = kmeans.fit(scaled_df)


# ============================================================
# 7. GENERATE CLUSTER PREDICTIONS
# ============================================================

clustered_df = model.transform(scaled_df)


# ============================================================
# 8. DISPLAY CLUSTER DISTRIBUTION
# ============================================================

print("\nCluster Distribution:")

clustered_df.groupBy(
    "Cluster"
).count().orderBy(
    "Cluster"
).show()


# ============================================================
# 9. ANALYZE CLUSTERS
# ============================================================

print("\nCluster Characteristics:")

clustered_df.groupBy(
    "Cluster"
).agg(
    {"LST_C": "avg",
     "NDVI": "avg",
     "NDBI": "avg",
     "NDWI": "avg",
     "Built_Fraction": "avg",
     "Population": "avg",
     "Heat_Risk_Score": "avg"}
).orderBy(
    "Cluster"
).show(truncate=False)


# ============================================================
# 10. DISPLAY SAMPLE CLUSTERED LOCATIONS
# ============================================================

print("\nSample Clustered Locations:")

clustered_df.select(
    "latitude",
    "longitude",
    "LST_C",
    "NDVI",
    "Built_Fraction",
    "Heat_Risk_Score",
    "Risk_Category",
    "Cluster"
).show(15, truncate=False)


# ============================================================
# 11. SHOW K-MEANS CENTERS
# ============================================================

print("\nK-Means Cluster Centers:")

centers = model.clusterCenters()

for i, center in enumerate(centers):
    print(f"\nCluster {i}:")
    print(center)


# ============================================================
# 12. SAVE CLUSTERED DATA TO HDFS
# ============================================================

output_path = "hdfs://localhost:9000/heatshield/clusters/"

(
    clustered_df
    .drop("raw_features", "scaled_features")
    .write
    .mode("overwrite")
    .option("header", True)
    .csv(output_path)
)

print("\nClustered data saved to:")
print(output_path)


# ============================================================
# 13. FINAL MESSAGE
# ============================================================

print("\nFinal number of records:", clustered_df.count())

print("\n" + "=" * 70)
print("K-MEANS CLUSTERING COMPLETED SUCCESSFULLY!")
print("=" * 70)

spark.stop()