
# client.py

#%%
import streamlit as st
import requests

#%% Page configuration

st.set_page_config(
    page_title="Vehicle MPG Predictor",
    layout="wide"
)

#%% API URL

API_URL = "http://127.0.0.1:8000"

#%% Title

st.title("🚗 Vehicle Fuel Efficiency Predictor")

st.write(
    """
    Select a vehicle's characteristics below to predict
    its combined fuel efficiency using Random Forest Regression.
    """
)

st.divider()

#%% Retrieve dropdown options

try:

    response = requests.get(
        f"{API_URL}/options",
        timeout=10
    )

    response.raise_for_status()

    options = response.json()

except requests.exceptions.RequestException as e:

    st.error("Unable to connect to the FastAPI server.")

    st.code(str(e))

    st.stop()


#%% Vehicle characteristics

st.subheader("Vehicle Characteristics")

col1, col2 = st.columns(2)

with col1:

    vehicle_model = st.selectbox(
        "Vehicle Model",
        options["model"]
    )

    year = st.selectbox(
        "Model Year",
        options["year"]
    )

    displacement = st.selectbox(
        "Engine Displacement (L)",
        options["displ"]
    )

    cylinders = st.selectbox(
        "Number of Cylinders",
        options["cylinders"]
    )


with col2:

    drive = st.selectbox(
        "Drive Type",
        options["drive"]
    )

    transmission = st.selectbox(
        "Transmission",
        options["trany"]
    )

    vehicle_class = st.selectbox(
        "Vehicle Class",
        options["VClass"]
    )

    fuel_type = st.selectbox(
        "Fuel Type",
        options["fuelType1"]
    )


#%% Prediction

st.divider()

if st.button(
    "Predict MPG",
    type="primary",
    use_container_width=True
):

    input_data = {

        "model": vehicle_model,
        "year": int(year),
        "displ": float(displacement),
        "cylinders": float(cylinders),

        "drive": drive,
        "trany": transmission,
        "VClass": vehicle_class,
        "fuelType1": fuel_type

    }

    try:

        response = requests.post(
            f"{API_URL}/predict",
            json=input_data,
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        predicted_mpg = result["predicted_mpg"]

        st.success("Prediction completed!")

        st.subheader("Predicted Fuel Efficiency")

        st.metric(
            label="Predicted Combined MPG",
            value=f"{predicted_mpg} MPG"
        )

    except requests.exceptions.RequestException as e:

        st.error("Prediction failed.")

        if e.response is not None:

            st.code(e.response.text)

        else:

            st.code(str(e))
