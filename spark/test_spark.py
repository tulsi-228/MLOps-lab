from pyspark.sql import SparkSession


spark = (
    SparkSession.builder
    .appName("HeatShield")
    .master("local[2]")
    .getOrCreate()
)

print("=" * 50)
print("HEATSHIELD SPARK TEST")
print("=" * 50)
print("Spark Version:", spark.version)

data = [
    ("Ahmedabad", 42.1),
    ("Ahmedabad", 39.5),
    ("Ahmedabad", 36.8),
]

df = spark.createDataFrame(
    data,
    ["city", "temperature"]
)

print("\nSample Data:")
df.show()

print("Average Temperature:")
df.selectExpr("avg(temperature) as average_temperature").show()

spark.stop()

print("Spark test completed successfully!")