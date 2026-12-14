from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ---------------------------------------------------------
# 1. Start Spark
# ---------------------------------------------------------

spark = SparkSession.builder \
    .appName("HeatShield_Risk_Prediction") \
    .getOrCreate()

print("\n========== HEATSHIELD RISK PREDICTION ==========\n")

# ---------------------------------------------------------
# 2. Read clustered / risk data from HDFS
# ---------------------------------------------------------

input_path = "hdfs://localhost:9000/heatshield/clusters/"

df = spark.read.option("header", True).option("inferSchema", True).csv(input_path)
print("Total records:", df.count())

# ---------------------------------------------------------
# 3. Select only required columns
# ---------------------------------------------------------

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

df = df.select(
    *features,
    "Risk_Category"
)

# ---------------------------------------------------------
# 4. Remove EXTREME category
# ---------------------------------------------------------
# Current dataset has 0 EXTREME records.

df = df.filter(df.Risk_Category != "EXTREME")

print("\nRisk distribution:")
df.groupBy("Risk_Category").count().orderBy("Risk_Category").show()

# ---------------------------------------------------------
# 5. Convert Risk_Category to numerical labels
# ---------------------------------------------------------

label_indexer = StringIndexer(
    inputCol="Risk_Category",
    outputCol="label"
)

df = label_indexer.fit(df).transform(df)

# ---------------------------------------------------------
# 6. Combine features into one vector
# ---------------------------------------------------------

assembler = VectorAssembler(
    inputCols=features,
    outputCol="features"
)

df = assembler.transform(df)

# ---------------------------------------------------------
# 7. Train-test split
# ---------------------------------------------------------

train_data, test_data = df.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("\nTraining records:", train_data.count())
print("Testing records:", test_data.count())

# ---------------------------------------------------------
# 8. Create Decision Tree model
# ---------------------------------------------------------

dt = DecisionTreeClassifier(
    featuresCol="features",
    labelCol="label",
    maxDepth=5,
    seed=42
)

# ---------------------------------------------------------
# 9. Train model
# ---------------------------------------------------------

model = dt.fit(train_data)

print("\nDecision Tree model trained successfully!")

# ---------------------------------------------------------
# 10. Make predictions
# ---------------------------------------------------------

predictions = model.transform(test_data)

print("\nSample predictions:")
predictions.select(
    "Risk_Category",
    "label",
    "prediction",
    "probability"
).show(10, truncate=False)

# ---------------------------------------------------------
# 11. Evaluate model
# ---------------------------------------------------------

accuracy_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="accuracy"
)

f1_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="f1"
)

precision_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="weightedPrecision"
)

recall_evaluator = MulticlassClassificationEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="weightedRecall"
)

accuracy = accuracy_evaluator.evaluate(predictions)
f1 = f1_evaluator.evaluate(predictions)
precision = precision_evaluator.evaluate(predictions)
recall = recall_evaluator.evaluate(predictions)

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

# ---------------------------------------------------------
# 12. Confusion matrix
# ---------------------------------------------------------

print("\n========== CONFUSION MATRIX ==========")

confusion_matrix = predictions.groupBy(
    "label",
    "prediction"
).count().orderBy(
    "label",
    "prediction"
)

confusion_matrix.show()

# ---------------------------------------------------------
# 13. Feature importance
# ---------------------------------------------------------

print("\n========== FEATURE IMPORTANCE ==========")

for feature, importance in zip(
    features,
    model.featureImportances
):
    print(f"{feature:20s} : {importance:.4f}")

# ---------------------------------------------------------
# 14. Save predictions
# ---------------------------------------------------------

output_path = "hdfs://localhost:9000/heatshield/predictions/"

predictions.select(
    *features,
    "Risk_Category",
    "prediction",
    "probability"
).write.mode("overwrite").parquet(output_path)

print("\nPredictions saved to:")
print(output_path)

# ---------------------------------------------------------
# 15. Save model
# ---------------------------------------------------------

model_path = "models/decision_tree"

model.write().overwrite().save(model_path)

print("\nModel saved to:")
print(model_path)

print("\n========== COMPLETED ==========\n")

spark.stop()