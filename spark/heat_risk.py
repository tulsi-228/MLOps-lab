from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    min as spark_min,
    max as spark_max,
    round as spark_round
)

# ============================================================
# 1. CREATE SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("HeatShield_HeatRisk")
    .master("local[2]")
    .getOrCreate()
)

print("=" * 70)
print("HEATSHIELD - HEAT RISK SCORE GENERATION")
print("=" * 70)


# ============================================================
# 2. READ PROCESSED DATA FROM HDFS
# ============================================================

input_path = "hdfs://localhost:9000/heatshield/processed/"

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(input_path)
)

print("\nProcessed data loaded from HDFS.")
print("Number of records:", df.count())

print("\nInput columns:")
print(df.columns)


# ============================================================
# 3. FUNCTION FOR MIN-MAX NORMALIZATION
# ============================================================

def normalize(column_name):

    stats = df.select(
        spark_min(col(column_name)).alias("min_value"),
        spark_max(col(column_name)).alias("max_value")
    ).collect()[0]

    minimum = stats["min_value"]
    maximum = stats["max_value"]

    if maximum == minimum:
        return col(column_name) * 0

    return (
        (col(column_name) - minimum)
        / (maximum - minimum)
    )


# ============================================================
# 4. NORMALIZE HEAT-RELATED FEATURES
# ============================================================

# Higher LST = higher heat risk
df = df.withColumn(
    "LST_Risk",
    normalize("LST_C")
)

# Higher NDBI = more built-up surface = higher risk
df = df.withColumn(
    "NDBI_Risk",
    normalize("NDBI")
)

# Higher Built_Fraction = more built-up area = higher risk
df = df.withColumn(
    "Built_Risk",
    normalize("Built_Fraction")
)

# Higher Population = greater exposed population
df = df.withColumn(
    "Population_Risk",
    normalize("Population")
)

# Lower NDVI = less vegetation = higher risk
df = df.withColumn(
    "Vegetation_Risk",
    1 - normalize("NDVI")
)

# Lower NDWI = less surface moisture = higher risk
df = df.withColumn(
    "Moisture_Risk",
    1 - normalize("NDWI")
)


# ============================================================
# 5. CALCULATE HEAT RISK SCORE
# ============================================================

df = df.withColumn(
    "Heat_Risk_Score",
    (
        0.35 * col("LST_Risk") +
        0.15 * col("Vegetation_Risk") +
        0.15 * col("NDBI_Risk") +
        0.15 * col("Built_Risk") +
        0.10 * col("Moisture_Risk") +
        0.10 * col("Population_Risk")
    ) * 100
)

# Round score to 2 decimal places
df = df.withColumn(
    "Heat_Risk_Score",
    spark_round(col("Heat_Risk_Score"), 2)
)


# ============================================================
# 6. CREATE RISK CATEGORY
# ============================================================

df = df.withColumn(
    "Risk_Category",
    (
        __import__("pyspark").sql.functions.when(
            col("Heat_Risk_Score") <= 25,
            "LOW"
        )
        .when(
            col("Heat_Risk_Score") <= 50,
            "MODERATE"
        )
        .when(
            col("Heat_Risk_Score") <= 75,
            "HIGH"
        )
        .otherwise("EXTREME")
    )
)


# ============================================================
# 7. DISPLAY RESULTS
# ============================================================

print("\nSample Heat Risk Results:")

df.select(
    "latitude",
    "longitude",
    "LST_C",
    "NDVI",
    "NDBI",
    "Built_Fraction",
    "Population",
    "Heat_Risk_Score",
    "Risk_Category"
).show(10, truncate=False)


# ============================================================
# 8. RISK CATEGORY DISTRIBUTION
# ============================================================

print("\nRisk Category Distribution:")

df.groupBy(
    "Risk_Category"
).count().orderBy(
    "Risk_Category"
).show()


# ============================================================
# 9. TOP 10 HOTSPOTS
# ============================================================

print("\nTop 10 Heat Hotspots:")

df.select(
    "latitude",
    "longitude",
    "LST_C",
    "NDVI",
    "NDBI",
    "Built_Fraction",
    "Heat_Risk_Score",
    "Risk_Category"
).orderBy(
    col("Heat_Risk_Score").desc()
).show(10, truncate=False)


# ============================================================
# 10. SAVE HEAT RISK DATA TO HDFS
# ============================================================

output_path = "hdfs://localhost:9000/heatshield/heat_risk/"

(
    df.write
    .mode("overwrite")
    .option("header", True)
    .csv(output_path)
)

print("\nHeat Risk data saved to:")
print(output_path)


# ============================================================
# 11. FINAL INFORMATION
# ============================================================

print("\nFinal number of records:", df.count())

print("\nFinal columns:")
print(df.columns)

print("\n" + "=" * 70)
print("HEAT RISK SCORE GENERATION COMPLETED SUCCESSFULLY!")
print("=" * 70)

spark.stop()