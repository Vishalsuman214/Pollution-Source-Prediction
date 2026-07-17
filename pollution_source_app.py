import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px


# ==========================
# Helpers
# ==========================

def load_model():
    # Resolve path relative to this file so it works on Streamlit Cloud.
    import os

    model_path = os.path.join(
        os.path.dirname(__file__), "saved_models", "RandomForestRegressor.pkl"
    )
    with open(model_path, "rb") as f:
        return pickle.load(f)



def aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good 🟢"
    if aqi <= 100:
        return "Satisfactory 🟡"
    if aqi <= 200:
        return "Moderate 🟠"
    if aqi <= 300:
        return "Poor 🔴"
    if aqi <= 400:
        return "Very Poor 🟣"
    return "Severe ⚫"


def dominant_pollutant_source(dominant: str) -> tuple[str, str]:
    source_map = {
        "PM2.5": "Construction Dust / Road Dust",
        "PM10": "Construction Dust / Road Dust",
        "NO2": "Traffic Emissions",
        "SO2": "Industrial Emissions",
        "CO": "Vehicle Exhaust",
        "O3": "Photochemical Pollution",
    }
    source = source_map.get(dominant, "Mixed Source")

    color_map = {
        "Construction Dust / Road Dust": "#FFB74D",
        "Traffic Emissions": "#EF5350",
        "Industrial Emissions": "#C2185B",
        "Vehicle Exhaust": "#E65100",
        "Photochemical Pollution": "#AB47BC",
        "Mixed Source": "#90A4AE",
    }
    return source, color_map.get(source, "#90A4AE")


def pollutant_bar(df_row: pd.DataFrame):
    labels = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
    values = [float(df_row[l].iloc[0]) for l in labels]
    plot_df = pd.DataFrame({"Pollutant": labels, "Value": values})

    fig = px.bar(
        plot_df,
        x="Pollutant",
        y="Value",
        color="Pollutant",
        title="Input Pollutant Levels",
        text_auto=".2f",
    )
    fig.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=50, b=10),
        height=320,
    )
    fig.update_traces(marker_line_width=0)
    return fig


@st.cache_resource
def get_model():
    return load_model()


model = get_model()


# ==========================
# Page configuration
# ==========================

st.set_page_config(
    page_title="Pollution Source Prediction",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Air Pollution Source Prediction")
st.markdown("Predict **AQI** and identify the dominant pollutant + likely source.")
st.divider()


# ==========================
# Sidebar (inputs)
# ==========================

st.sidebar.header("Enter Pollution Parameters")

hour = st.sidebar.slider("Hour", 0, 23, 12)

city_options = [
    "Ahmedabad",
    "Bengaluru",
    "Chennai",
    "Delhi",
    "Hyderabad",
    "Jaipur",
    "Kolkata",
    "Lucknow",
    "Mumbai",
    "Pune",
]

city_label = st.sidebar.selectbox("City", city_options)
city_mapping = {
    "Ahmedabad": 0,
    "Bengaluru": 1,
    "Chennai": 2,
    "Delhi": 3,
    "Hyderabad": 4,
    "Jaipur": 5,
    "Kolkata": 6,
    "Lucknow": 7,
    "Mumbai": 8,
    "Pune": 9,
}
city = city_mapping[city_label]

pm25 = st.sidebar.number_input("PM2.5", value=120.0, step=1.0)
pm10 = st.sidebar.number_input("PM10", value=180.0, step=1.0)
no2 = st.sidebar.number_input("NO2", value=60.0, step=1.0)
so2 = st.sidebar.number_input("SO2", value=20.0, step=0.1)
co = st.sidebar.number_input("CO", value=2.0, step=0.01)
o3 = st.sidebar.number_input("O3", value=70.0, step=0.1)

temperature = st.sidebar.number_input("Temperature", value=28.0)
humidity = st.sidebar.number_input("Humidity", value=60.0)
windspeed = st.sidebar.number_input("Wind Speed", value=5.0)
pressure = st.sidebar.number_input("Pressure", value=1012.0)

rainfall = st.sidebar.number_input("Rainfall", value=0.0)
visibility = st.sidebar.number_input("Visibility", value=8.0)
uv = st.sidebar.number_input("UV Index", value=5.0)

year = st.sidebar.number_input("Year", value=2026)
month = st.sidebar.number_input("Month", value=7)
day = st.sidebar.number_input("Day", value=6)
dayofweek = st.sidebar.number_input("Day Of Week", value=0)

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

reset_col1, _ = st.sidebar.columns([1, 1])
with reset_col1:
    if st.button("Reset", use_container_width=True):
        st.session_state.last_prediction = None

predict_pressed = st.sidebar.button("Predict AQI", use_container_width=True)


# ==========================
# Main layout
# ==========================

if predict_pressed:
    with st.spinner("Predicting AQI..."):
        input_data = pd.DataFrame(
            [
                [
                    hour,
                    city,
                    pm25,
                    pm10,
                    no2,
                    so2,
                    co,
                    o3,
                    temperature,
                    humidity,
                    windspeed,
                    pressure,
                    rainfall,
                    visibility,
                    uv,
                    year,
                    month,
                    day,
                    dayofweek,
                ]
            ],
            columns=[
                "Hour",
                "City",
                "PM2.5",
                "PM10",
                "NO2",
                "SO2",
                "CO",
                "O3",
                "Temperature",
                "Humidity",
                "WindSpeed",
                "Pressure",
                "Rainfall",
                "Visibility",
                "UV_Index",
                "Year",
                "Month",
                "Day",
                "DayOfWeek",
            ],
        )

        prediction = float(model.predict(input_data)[0])
        category = aqi_category(prediction)

        pollutants = {
            "PM2.5": pm25,
            "PM10": pm10,
            "NO2": no2,
            "SO2": so2,
            "CO": co,
            "O3": o3,
        }
        dominant = max(pollutants, key=pollutants.get)
        source, badge_color = dominant_pollutant_source(dominant)

        st.session_state.last_prediction = {
            "aqi": prediction,
            "category": category,
            "dominant": dominant,
            "source": source,
            "badge_color": badge_color,
            "inputs": pollutants,
        }


# If prediction exists show dashboard
if st.session_state.last_prediction is not None:
    data = st.session_state.last_prediction
    aqi = data["aqi"]
    category = data["category"]
    dominant = data["dominant"]
    source = data["source"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted AQI", f"{aqi:.2f}")
    c2.metric("AQI Category", category)
    c3.metric("Dominant Pollutant", dominant)
    c4.markdown(
        f"""
        <div style='padding:10px;border-radius:12px;background:#0B1320;color:white;'>
            <div style='font-size:12px;opacity:0.9'>Likely Source</div>
            <div style='font-size:16px;font-weight:700'>{source}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    tabs = st.tabs(["Prediction", "Insights", "How it works"])

    with tabs[0]:
        st.subheader("AQI Snapshot")

        # Gauge-like indicator (Plotly)
        fig_gauge = px.bar(
            x=["AQI"],
            y=[aqi],
            title="AQI Snapshot",
            text=[f"{aqi:.2f}"],
        )
        fig_gauge.update_traces(marker_color="#1E88E5")
        fig_gauge.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=60, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)


        st.subheader("Dominant Pollutant & Source")
        badge = f"<span style='display:inline-block;padding:8px 12px;border-radius:999px;background:{data['badge_color']};color:black;font-weight:700;'>{source}</span>"
        st.markdown(badge, unsafe_allow_html=True)
        st.success(f"Dominant pollutant: {dominant}")

    with tabs[1]:
        st.subheader("Pollutant Levels (inputs)")
        df_row = pd.DataFrame([{**data["inputs"]}])
        st.plotly_chart(pollutant_bar(df_row), use_container_width=True)

        st.subheader("Category meaning")
        st.info(
            "Good (0-50), Satisfactory (51-100), Moderate (101-200), Poor (201-300), "
            "Very Poor (301-400), Severe (401+)"
        )

    with tabs[2]:
        st.subheader("How it works")
        st.markdown(
            """
            1) You enter current air measurements (PM2.5, PM10, NO2, SO2, CO, O3) + weather/time context.
            2) A trained ML regressor predicts the **AQI**.
            3) We map the predicted AQI to a category.
            4) We find the dominant pollutant (highest of provided pollutants) and show a likely source.
            """
        )
        st.caption("Note: Source text is an interpretation based on dominant pollutant, not a direct sensor).")

