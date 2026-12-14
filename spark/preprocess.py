from pyspark.sql import SparkSession
from pyspark.sql.functions import col

# --------------------------------------------------
# 1. CREATE SPARK SESSION
# --------------------------------------------------

spark = (
    SparkSession.builder
    .appName("HeatShield_Preprocessing")
    .master("local[2]")
    .getOrCreate()
)

print("=" * 60)
print("HEATSHIELD - PYSPARK PREPROCESSING")
print("=" * 60)

# --------------------------------------------------
# 2. READ DATA FROM HDFS
# --------------------------------------------------

input_path = "hdfs://localhost:9000/heatshield/raw/HeatShield_Ahmedabad_2025.csv"

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(input_path)
)

print("\nOriginal Data:")
df.show(5)

print("\nOriginal Schema:")
df.printSchema()

print("\nOriginal Row Count:", df.count())

# --------------------------------------------------
# 3. REMOVE UNNECESSARY COLUMNS
# --------------------------------------------------

df = df.drop("system:index", ".geo")

print("\nAfter removing technical columns:")
df.show(5)

# --------------------------------------------------
# 4. CHECK MISSING VALUES
# --------------------------------------------------

print("\nMissing Values:")

for column in df.columns:
    missing = df.filter(
        col(column).isNull() | col(column).isNaN()
    ).count()

    print(f"{column}: {missing}")

# --------------------------------------------------
# 5. REMOVE DUPLICATE RECORDS
# --------------------------------------------------

before_duplicates = df.count()

df = df.dropDuplicates()

after_duplicates = df.count()

print("\nDuplicate Records Removed:",
      before_duplicates - after_duplicates)

# --------------------------------------------------
# 6. DISPLAY BASIC STATISTICS
# --------------------------------------------------

print("\nBasic Statistics:")
df.describe().show()

# --------------------------------------------------
# 7. SAVE PROCESSED DATA TO HDFS
# --------------------------------------------------

output_path = "hdfs://localhost:9000/heatshield/processed/"

(
    df.write
    .mode("overwrite")
    .option("header", True)
    .csv(output_path)
)

print("\nProcessed data saved to:")
print(output_path)

print("\nFinal Row Count:", df.count())

print("=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 60)

spark.stop()