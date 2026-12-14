import os

# Use the HeatShield virtual environment
venv_python = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".venv",
        "Scripts",
        "python.exe"
    )
)

os.environ["PYSPARK_PYTHON"] = venv_python
os.environ["PYSPARK_DRIVER_PYTHON"] = venv_python

from pyspark.sql import SparkSession
from pyspark.ml.classification import DecisionTreeClassificationModel
from pyspark.ml.linalg import Vectors


_spark = None
_model = None


def get_spark():
    global _spark

    if _spark is None:
        _spark = (
            SparkSession.builder
            .appName("HeatShieldPrediction")
            .master("local[*]")
            .config("spark.driver.host", "127.0.0.1")
            .getOrCreate()
        )

    return _spark


def get_model():
    global _model

    if _model is None:

        model_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "models",
                "decision_tree"
            )
        )

        _model = DecisionTreeClassificationModel.load(model_path)

    return _model


def predict_risk(
    LST_C,
    NDVI,
    NDBI,
    NDWI,
    Albedo,
    Built_Fraction,
    Population,
    Elevation
):

    spark = get_spark()
    model = get_model()

    # IMPORTANT:
    # These features MUST be in the exact same order
    # used while training the Decision Tree.
    feature_vector = Vectors.dense([
        float(LST_C),
        float(NDVI),
        float(NDBI),
        float(NDWI),
        float(Albedo),
        float(Built_Fraction),
        float(Population),
        float(Elevation)
    ])

    data = [(feature_vector,)]

    input_df = spark.createDataFrame(
        data,
        ["features"]
    )

    # Run the Decision Tree
    prediction_df = model.transform(input_df)

    result = prediction_df.select(
        "prediction",
        "probability"
    ).collect()[0]

    prediction_index = int(result["prediction"])

    probabilities = result["probability"].toArray()

    # IMPORTANT:
    # Our training used StringIndexer.
    # The label mapping was:
    #
    # 0 = HIGH
    # 1 = MODERATE
    # 2 = LOW
    #
    # We use this mapping explicitly because the saved
    # DecisionTreeClassificationModel does not contain
    # the StringIndexer stage.

    label_mapping = {
        0: "HIGH",
        1: "MODERATE",
        2: "LOW"
    }

    predicted_label = label_mapping[prediction_index]

    confidence = float(probabilities[prediction_index])

    return predicted_label, confidence