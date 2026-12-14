import streamlit as st
import pandas as pd
from pymongo import MongoClient
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
import plotly.express as px

# Prediction module
from prediction import predict_risk


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="HeatShield",
    page_icon="🔥",
    layout="wide"
)


# =========================================================
# MONGODB CONNECTION
# =========================================================

@st.cache_data
def load_data():

    client = MongoClient("mongodb://localhost:27017/")

    db = client["HeatShield"]
    collection = db["heat_data"]

    data = list(collection.find({}, {"_id": 0}))

    client.close()

    return pd.DataFrame(data)




@st.cache_data
def load_cluster_data():

    client = MongoClient("mongodb://localhost:27017/")

    db = client["HeatShield"]
    collection = db["clusters"]

    data = list(collection.find({}, {"_id": 0}))

    client.close()

    return pd.DataFrame(data)


df = load_data()
cluster_df = load_cluster_data()
# =========================================================
# TITLE
# =========================================================

st.title("🔥 HeatShield")

st.subheader(
    "Big Data Driven Hyperlocal Urban Heat Risk "
    "Prediction & Mitigation System"
)

st.markdown(
    """
    HeatShield analyzes environmental, urbanization and
    population-related data to identify areas with elevated
    urban heat risk and support data-driven mitigation decisions.
    """
)


# =========================================================
# CHECK DATA
# =========================================================

if df.empty:

    st.error("No data found in MongoDB.")
    st.stop()


st.success(
    f"Successfully loaded {len(df):,} heat-risk records from MongoDB."
)


# =========================================================
# KPI CALCULATIONS
# =========================================================

total_locations = len(df)

high_risk = len(
    df[df["Risk_Category"] == "HIGH"]
)

moderate_risk = len(
    df[df["Risk_Category"] == "MODERATE"]
)

low_risk = len(
    df[df["Risk_Category"] == "LOW"]
)

extreme_risk = len(
    df[df["Risk_Category"] == "EXTREME"]
)

average_temperature = df["LST_C"].mean()

average_risk = df["Heat_Risk_Score"].mean()


# =========================================================
# KPI CARDS
# =========================================================

col1, col2, col3, col4, col5, col6 = st.columns(6)

col1.metric(
    "📍 Locations",
    f"{total_locations:,}"
)

col2.metric(
    "🌡️ Avg LST",
    f"{average_temperature:.2f} °C"
)

col3.metric(
    "🔥 Avg Risk",
    f"{average_risk:.2f}"
)

col4.metric(
    "🔴 High Risk",
    f"{high_risk:,}"
)

col5.metric(
    "🟡 Moderate",
    f"{moderate_risk:,}"
)

col6.metric(
    "🟢 Low Risk",
    f"{low_risk:,}"
)


# =========================================================
# PREDICTION SECTION
# =========================================================

# =========================================================
# PREDICTION SECTION
# =========================================================

st.divider()

st.header("🤖 AI Heat Risk Prediction")

st.markdown(
    """
    Enter environmental and urban characteristics of a location.
    The trained Spark Decision Tree model will classify the
    location as **LOW, MODERATE, or HIGH** heat risk.
    """
)


# =========================================================
# PREDICTION INPUTS
# =========================================================

pred_col1, pred_col2, pred_col3, pred_col4 = st.columns(4)


with pred_col1:

    input_lst = st.number_input(
        "🌡️ LST (°C)",
        min_value=20.0,
        max_value=60.0,
        value=45.0,
        step=0.1,
        key="input_lst"
    )

    input_ndvi = st.number_input(
        "🌱 NDVI",
        min_value=-1.0,
        max_value=1.0,
        value=0.2,
        step=0.01,
        key="input_ndvi"
    )


with pred_col2:

    input_ndbi = st.number_input(
        "🏙️ NDBI",
        min_value=-1.0,
        max_value=1.0,
        value=0.0,
        step=0.01,
        key="input_ndbi"
    )

    input_ndwi = st.number_input(
        "💧 NDWI",
        min_value=-1.0,
        max_value=1.0,
        value=-0.3,
        step=0.01,
        key="input_ndwi"
    )


with pred_col3:

    input_albedo = st.number_input(
        "☀️ Albedo",
        min_value=0.0,
        max_value=1.0,
        value=0.18,
        step=0.01,
        key="input_albedo"
    )

    input_built = st.number_input(
        "🏢 Built Fraction",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
        key="input_built"
    )


with pred_col4:

    input_population = st.number_input(
        "👥 Population",
        min_value=0.0,
        max_value=5000.0,
        value=500.0,
        step=10.0,
        key="input_population"
    )

    input_elevation = st.number_input(
        "⛰️ Elevation (m)",
        min_value=0.0,
        max_value=500.0,
        value=45.0,
        step=1.0,
        key="input_elevation"
    )


st.markdown("###")


# =========================================================
# INITIALIZE SESSION STATE
# =========================================================

if "prediction_result" not in st.session_state:

    st.session_state.prediction_result = None


# =========================================================
# PREDICT BUTTON
# =========================================================

if st.button(
    "🔥 Predict Heat Risk",
    type="primary",
    width="stretch"
):

    try:

        with st.spinner(
            "Running Spark Decision Tree prediction..."
        ):

            predicted_label, confidence = predict_risk(
                input_lst,
                input_ndvi,
                input_ndbi,
                input_ndwi,
                input_albedo,
                input_built,
                input_population,
                input_elevation
            )


        # Save result so it stays visible
        st.session_state.prediction_result = {
            "label": predicted_label,
            "confidence": confidence
        }


    except Exception as e:

        st.session_state.prediction_result = {
            "error": str(e)
        }


# =========================================================
# DISPLAY PREDICTION RESULT
# =========================================================

if st.session_state.prediction_result is not None:

    result = st.session_state.prediction_result


    # -----------------------------------------------------
    # ERROR
    # -----------------------------------------------------

    if "error" in result:

        st.error(
            f"❌ Prediction failed: {result['error']}"
        )

        st.exception(
            Exception(result["error"])
        )


    # -----------------------------------------------------
    # SUCCESS
    # -----------------------------------------------------

    else:

        predicted_label = result["label"]
        confidence = result["confidence"]


        st.success(
            "✅ AI prediction completed successfully!"
        )


        result_col1, result_col2 = st.columns(2)


        with result_col1:

            st.metric(
                "🔥 Predicted Heat Risk",
                predicted_label
            )


        with result_col2:

            st.metric(
                "🎯 Model Confidence",
                f"{confidence:.2%}"
            )


        # -------------------------------------------------
        # RISK INTERPRETATION
        # -------------------------------------------------

        if predicted_label == "HIGH":

            st.error(
                """
                🔴 **HIGH RISK**

                This location should be prioritized for
                heat mitigation measures such as tree
                plantation, cool roofs, shading and
                heat-resilient urban infrastructure.
                """
            )


        elif predicted_label == "MODERATE":

            st.warning(
                """
                🟡 **MODERATE RISK**

                Preventive heat mitigation measures are
                recommended to prevent the area from
                becoming a higher-risk hotspot.
                """
            )


        elif predicted_label == "LOW":

            st.success(
                """
                🟢 **LOW RISK**

                Current environmental and urban conditions
                indicate relatively lower heat risk.
                """
            )

    
   
# =========================================================
# INTERACTIVE HEAT MAP
# =========================================================

st.divider()

st.header("🗺️ Ahmedabad Urban Heat Risk Map")

st.markdown(
    """
    Explore the spatial distribution of urban heat risk.
    Use the filters to focus on specific risk categories
    and heat-risk score ranges.
    """
)


# =========================================================
# MAP FILTERS
# =========================================================

filter_col1, filter_col2, filter_col3 = st.columns(3)


with filter_col1:

    selected_risk = st.selectbox(
        "🔥 Risk Category",
        [
            "ALL",
            "LOW",
            "MODERATE",
            "HIGH",
            "EXTREME"
        ]
    )


with filter_col2:

    min_score, max_score = st.slider(
        "📊 Heat Risk Score",
        min_value=0.0,
        max_value=100.0,
        value=(0.0, 100.0),
        step=1.0
    )


with filter_col3:

    marker_limit = st.selectbox(
        "📍 Clickable Hotspots",
        [50, 100, 300],
        index=1
    )


# =========================================================
# FILTER DATA
# =========================================================

filtered_df = df[
    (df["Heat_Risk_Score"] >= min_score) &
    (df["Heat_Risk_Score"] <= max_score)
].copy()


if selected_risk != "ALL":

    filtered_df = filtered_df[
        filtered_df["Risk_Category"] == selected_risk
    ]


# =========================================================
# FILTER SUMMARY
# =========================================================

summary_col1, summary_col2, summary_col3 = st.columns(3)

summary_col1.metric(
    "Filtered Locations",
    f"{len(filtered_df):,}"
)

if len(filtered_df) > 0:

    summary_col2.metric(
        "Average Risk",
        f"{filtered_df['Heat_Risk_Score'].mean():.2f}"
    )

    summary_col3.metric(
        "Maximum Risk",
        f"{filtered_df['Heat_Risk_Score'].max():.2f}"
    )

else:

    summary_col2.metric(
        "Average Risk",
        "—"
    )

    summary_col3.metric(
        "Maximum Risk",
        "—"
    )


# =========================================================
# CREATE MAP
# =========================================================

if len(filtered_df) == 0:

    st.warning(
        "No locations match the selected filters. "
        "Please broaden the risk category or score range."
    )

else:

    # -----------------------------------------------------
    # MAP CENTER
    # -----------------------------------------------------

    map_center = [
        filtered_df["latitude"].mean(),
        filtered_df["longitude"].mean()
    ]


    heat_map = folium.Map(
        location=map_center,
        zoom_start=11,
        tiles="CartoDB positron"
    )


    # -----------------------------------------------------
    # HEATMAP DATA
    # -----------------------------------------------------

    heat_data = []

    for _, row in filtered_df.iterrows():

        heat_data.append([
            row["latitude"],
            row["longitude"],
            row["Heat_Risk_Score"]
        ])


    # -----------------------------------------------------
    # ADD HEATMAP
    # -----------------------------------------------------

    HeatMap(
        heat_data,
        radius=18,
        blur=20,
        min_opacity=0.35,
        max_zoom=13
    ).add_to(heat_map)


    # -----------------------------------------------------
    # TOP CLICKABLE HOTSPOTS
    # -----------------------------------------------------

    top_locations = filtered_df.nlargest(
        marker_limit,
        "Heat_Risk_Score"
    )


    # -----------------------------------------------------
    # RISK COLORS
    # -----------------------------------------------------

    risk_colors = {
        "LOW": "green",
        "MODERATE": "orange",
        "HIGH": "red",
        "EXTREME": "darkred"
    }


    # -----------------------------------------------------
    # ADD CLICKABLE HOTSPOTS
    # -----------------------------------------------------

    for _, row in top_locations.iterrows():

        risk = row["Risk_Category"]

        color = risk_colors.get(
            risk,
            "blue"
        )


        popup_text = f"""
        <b>🔥 HeatShield Hotspot</b><br><br>

        <b>Risk Category:</b> {risk}<br>
        <b>Heat Risk Score:</b> {row["Heat_Risk_Score"]:.2f}<br>
        <b>LST:</b> {row["LST_C"]:.2f} °C<br>
        <b>NDVI:</b> {row["NDVI"]:.3f}<br>
        <b>NDBI:</b> {row["NDBI"]:.3f}<br>
        <b>NDWI:</b> {row["NDWI"]:.3f}<br>
        <b>Built Fraction:</b> {row["Built_Fraction"]:.3f}<br>
        <b>Population:</b> {row["Population"]:.2f}<br>
        <b>Elevation:</b> {row["Elevation"]} m<br>
        <b>Latitude:</b> {row["latitude"]:.5f}<br>
        <b>Longitude:</b> {row["longitude"]:.5f}
        """


        folium.CircleMarker(
            location=[
                row["latitude"],
                row["longitude"]
            ],
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.8,
            popup=folium.Popup(
                popup_text,
                max_width=350
            )
        ).add_to(heat_map)


    # -----------------------------------------------------
    # DISPLAY MAP
    # -----------------------------------------------------

    st_folium(
        heat_map,
        width="stretch",
        height=650
    )


# =========================================================
# ANALYTICS
# =========================================================

st.divider()

st.header("📊 HeatShield Analytics")

st.markdown(
    """
    Explore relationships between environmental,
    urbanization and population variables and the
    calculated heat-risk score.
    """
)

# =========================================================
# DECISION TREE MODEL PERFORMANCE
# =========================================================

st.divider()

st.header("🌳 Decision Tree Model Performance")

st.markdown(
    """
    The Decision Tree classifier predicts the heat-risk category
    using environmental and urban features such as LST, NDVI,
    NDBI, NDWI, Albedo, Built Fraction, Population and Elevation.
    """
)

# Model performance metrics
st.subheader("📊 Model Evaluation Metrics")

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Accuracy",
    "93.84%"
)

metric2.metric(
    "Precision",
    "93.85%"
)

metric3.metric(
    "Recall",
    "93.84%"
)

metric4.metric(
    "F1 Score",
    "93.80%"
)


# ---------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------

st.subheader("🔲 Confusion Matrix")

confusion_data = pd.DataFrame(
    {
        "Actual LOW": [455, 24, 1],
        "Actual MODERATE": [27, 428, 0],
        "Actual HIGH": [7, 0, 16]
    },
    index=[
        "Predicted LOW",
        "Predicted MODERATE",
        "Predicted HIGH"
    ]
)

st.dataframe(
    confusion_data,
    width="stretch"
)

st.caption(
    "The confusion matrix shows how the Decision Tree classified "
    "LOW, MODERATE and HIGH heat-risk locations."
)


# ---------------------------------------------------------
# FEATURE IMPORTANCE
# ---------------------------------------------------------

st.subheader("⭐ Feature Importance")

feature_importance = pd.DataFrame(
    {
        "Feature": [
            "NDVI",
            "LST_C",
            "Built_Fraction",
            "NDBI",
            "NDWI",
            "Albedo",
            "Population",
            "Elevation"
        ],
        "Importance": [
            0.4944,
            0.2790,
            0.1647,
            0.0619,
            0.0000,
            0.0000,
            0.0000,
            0.0000
        ]
    }
)

fig_importance = px.bar(
    feature_importance,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Decision Tree Feature Importance",
    text="Importance"
)

fig_importance.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)

st.plotly_chart(
    fig_importance,
    width="stretch"
)


# ---------------------------------------------------------
# MODEL INTERPRETATION
# ---------------------------------------------------------

st.subheader("🧠 Model Interpretation")

st.info(
    """
    **NDVI** is the most influential feature in the trained
    Decision Tree model, followed by **LST** and **Built Fraction**.

    This indicates that vegetation condition, land surface
    temperature and degree of urban development play an important
    role in distinguishing heat-risk categories.

    The model was trained using the original environmental and
    urban features rather than the calculated Heat Risk Score,
    avoiding direct leakage of the target variable.
    """
)

# =========================================================
# ANALYTICS FILTERS
# =========================================================

analytics_col1, analytics_col2 = st.columns(2)


with analytics_col1:

    analytics_risk = st.selectbox(
        "Analytics Risk Category",
        [
            "ALL",
            "LOW",
            "MODERATE",
            "HIGH",
            "EXTREME"
        ],
        key="analytics_risk"
    )


with analytics_col2:

    analytics_sample = st.selectbox(
        "Analytics Sample Size",
        [500, 1000, 2000, 5000],
        index=3
    )


# =========================================================
# ANALYTICS DATA
# =========================================================

analytics_df = df.copy()


if analytics_risk != "ALL":

    analytics_df = analytics_df[
        analytics_df["Risk_Category"] == analytics_risk
    ]


if len(analytics_df) > analytics_sample:

    analytics_df = analytics_df.sample(
        analytics_sample,
        random_state=42
    )


# =========================================================
# RISK DISTRIBUTION
# =========================================================

st.subheader("🔥 Risk Category Distribution")

risk_distribution = (
    analytics_df["Risk_Category"]
    .value_counts()
    .reindex(
        ["LOW", "MODERATE", "HIGH", "EXTREME"],
        fill_value=0
    )
    .reset_index()
)

risk_distribution.columns = [
    "Risk Category",
    "Count"
]


fig_risk = px.bar(
    risk_distribution,
    x="Risk Category",
    y="Count",
    title="Heat Risk Category Distribution"
)

st.plotly_chart(
    fig_risk,
    width="stretch"
)


# =========================================================
# LST VS RISK
# =========================================================

st.subheader("🌡️ LST vs Heat Risk")

fig_lst = px.scatter(
    analytics_df,
    x="LST_C",
    y="Heat_Risk_Score",
    color="Risk_Category",
    hover_data=[
        "latitude",
        "longitude",
        "NDVI",
        "Built_Fraction"
    ],
    title="Land Surface Temperature vs Heat Risk"
)

st.plotly_chart(
    fig_lst,
    width="stretch"
)


# =========================================================
# NDVI VS RISK
# =========================================================

st.subheader("🌱 NDVI vs Heat Risk")

fig_ndvi = px.scatter(
    analytics_df,
    x="NDVI",
    y="Heat_Risk_Score",
    color="Risk_Category",
    hover_data=[
        "latitude",
        "longitude",
        "LST_C"
    ],
    title="Vegetation Index vs Heat Risk"
)

st.plotly_chart(
    fig_ndvi,
    width="stretch"
)


# =========================================================
# BUILT FRACTION VS RISK
# =========================================================

st.subheader("🏢 Built Fraction vs Heat Risk")

fig_built = px.scatter(
    analytics_df,
    x="Built_Fraction",
    y="Heat_Risk_Score",
    color="Risk_Category",
    hover_data=[
        "latitude",
        "longitude",
        "LST_C",
        "NDVI"
    ],
    title="Built Fraction vs Heat Risk"
)

st.plotly_chart(
    fig_built,
    width="stretch"
)


# =========================================================
# POPULATION VS RISK
# =========================================================

st.subheader("👥 Population vs Heat Risk")

fig_population = px.scatter(
    analytics_df,
    x="Population",
    y="Heat_Risk_Score",
    color="Risk_Category",
    hover_data=[
        "latitude",
        "longitude",
        "LST_C",
        "Built_Fraction"
    ],
    title="Population Exposure vs Heat Risk"
)

st.plotly_chart(
    fig_population,
    width="stretch"
)

# =========================================================
# K-MEANS CLUSTER ANALYSIS
# =========================================================

st.divider()

st.header("🤖 K-Means Urban Heat Clustering")

st.markdown(
    """
    K-Means clustering groups locations with similar
    environmental, urbanization and population characteristics.
    This helps identify different types of urban heat zones.
    """
)

if cluster_df.empty:

    st.warning("No K-Means cluster data found.")

else:

    # -----------------------------------------------------
    # CLUSTER SUMMARY
    # -----------------------------------------------------

    cluster_summary = (
        cluster_df
        .groupby("Cluster")
        .agg(
            Locations=("Cluster", "count"),
            Avg_LST=("LST_C", "mean"),
            Avg_NDVI=("NDVI", "mean"),
            Avg_Built_Fraction=("Built_Fraction", "mean"),
            Avg_Population=("Population", "mean"),
            Avg_Heat_Risk=("Heat_Risk_Score", "mean")
        )
        .reset_index()
    )

    cluster_summary["Cluster"] = (
        cluster_summary["Cluster"].astype(int)
    )

    # -----------------------------------------------------
    # CLUSTER DISTRIBUTION
    # -----------------------------------------------------

    st.subheader("📊 Cluster Distribution")

    fig_cluster_count = px.bar(
        cluster_summary,
        x="Cluster",
        y="Locations",
        title="Number of Locations in Each K-Means Cluster",
        text="Locations"
    )

    st.plotly_chart(
        fig_cluster_count,
        width="stretch"
    )

    # -----------------------------------------------------
    # CLUSTER HEAT RISK
    # -----------------------------------------------------

    st.subheader("🔥 Average Heat Risk by Cluster")

    fig_cluster_risk = px.bar(
        cluster_summary,
        x="Cluster",
        y="Avg_Heat_Risk",
        title="Average Heat Risk Score by Cluster",
        text="Avg_Heat_Risk"
    )

    st.plotly_chart(
        fig_cluster_risk,
        width="stretch"
    )

    # -----------------------------------------------------
    # ENVIRONMENTAL CHARACTERISTICS
    # -----------------------------------------------------

    st.subheader("🌱 Environmental Characteristics")

    fig_cluster_env = px.scatter(
        cluster_df.sample(
            min(2000, len(cluster_df)),
            random_state=42
        ),
        x="NDVI",
        y="LST_C",
        color="Cluster",
        size="Built_Fraction",
        hover_data=[
            "Heat_Risk_Score",
            "Population",
            "NDBI",
            "NDWI"
        ],
        title="K-Means Clusters: Vegetation vs Surface Temperature"
    )

    st.plotly_chart(
        fig_cluster_env,
        width="stretch"
    )

    # -----------------------------------------------------
    # CLUSTER SUMMARY TABLE
    # -----------------------------------------------------

    st.subheader("📋 Cluster Characteristics")

    display_cluster_summary = cluster_summary.copy()

    display_cluster_summary.columns = [
        "Cluster",
        "Locations",
        "Avg LST (°C)",
        "Avg NDVI",
        "Avg Built Fraction",
        "Avg Population",
        "Avg Heat Risk"
    ]

    display_cluster_summary[
        [
            "Cluster",
            "Locations",
            "Avg LST (°C)",
            "Avg NDVI",
            "Avg Built Fraction",
            "Avg Population",
            "Avg Heat Risk"
        ]
    ] = display_cluster_summary[
        [
            "Cluster",
            "Locations",
            "Avg LST (°C)",
            "Avg NDVI",
            "Avg Built Fraction",
            "Avg Population",
            "Avg Heat Risk"
        ]
    ].round(2)

    st.dataframe(
        display_cluster_summary,
        width="stretch"
    )

    # -----------------------------------------------------
    # CLUSTER INTERPRETATION
    # -----------------------------------------------------

    st.subheader("🧠 Cluster Interpretation")

    st.info(
        """
        **Cluster 0 — Cooler / Greener Areas**

        Generally characterized by lower surface temperature,
        higher vegetation and lower urbanization.

        **Cluster 1 — Warm / Transitional Areas**

        Represents intermediate environmental and urban
        characteristics.

        **Cluster 2 — Hot / Built-up Areas**

        Characterized by higher built fraction, lower vegetation
        and relatively higher heat exposure.

        **Cluster 3 — Dense Urban / High Exposure**

        Represents locations with high population exposure,
        high built fraction and higher overall heat risk.
        """
    )
# =========================================================
# RISK DISTRIBUTION SUMMARY
# =========================================================

st.divider()

st.header("📈 Overall Risk Distribution")

risk_counts = (
    df["Risk_Category"]
    .value_counts()
    .reindex(
        ["LOW", "MODERATE", "HIGH", "EXTREME"],
        fill_value=0
    )
)

st.bar_chart(risk_counts)


# =========================================================
# DATA TABLE
# =========================================================

st.divider()

st.header("📋 Heat Risk Data")

display_columns = [
    "LST_C",
    "NDVI",
    "NDBI",
    "NDWI",
    "Built_Fraction",
    "Population",
    "Elevation",
    "latitude",
    "longitude",
    "Heat_Risk_Score",
    "Risk_Category"
]

st.dataframe(
    df[display_columns],
    width="stretch"
)