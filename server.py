
# server.py

#%%
import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

#%% Initialize API

app = FastAPI(
    title="Vehicle MPG Prediction API",
    description="Random Forest Vehicle MPG Prediction",
    version="1.0"
)

#%% Load trained model

model = joblib.load(
    "models/random_forest_model.pkl"
)

#%% Load preprocessing objects

preprocessing_objects = joblib.load(
    "vehicles_preprocessing_objects.pkl"
)

encoder = preprocessing_objects["encoder"]
x_scaler = preprocessing_objects["x_scaler"]
y_scaler = preprocessing_objects["y_scaler"]

#%% Load original dataset

df = pd.read_csv("vehicles.csv")

#%% Define features

numeric_features = [
    "year",
    "displ",
    "cylinders"
]

categorical_features = [
    "drive",
    "trany",
    "VClass",
    "fuelType1",
    "model"
]

#%% Define user input structure

class VehicleInput(BaseModel):

    year: int
    displ: float
    cylinders: float

    drive: str
    trany: str
    VClass: str
    fuelType1: str
    model: str


#%% Homepage

@app.get("/")
def home():

    return {
        "message": "Vehicle MPG Prediction API is running"
    }


#%% Retrieve dropdown options

@app.get("/options")
def get_options():

    options = {}

    for feature in numeric_features + categorical_features:

        values = (
            df[feature]
            .dropna()
            .unique()
            .tolist()
        )

        options[feature] = sorted(values)

    return options


#%% Prediction endpoint

@app.post("/predict")
def predict(vehicle: VehicleInput):

    try:

        # Create input DataFrame
        input_df = pd.DataFrame([{

            "year": vehicle.year,
            "displ": vehicle.displ,
            "cylinders": vehicle.cylinders,

            "drive": vehicle.drive,
            "trany": vehicle.trany,
            "VClass": vehicle.VClass,
            "fuelType1": vehicle.fuelType1,
            "model": vehicle.model

        }])

        # Separate numerical features
        X_numeric = input_df[numeric_features].to_numpy()

        # Separate categorical features
        X_categorical = input_df[categorical_features]

        # One-hot encode categorical features
        X_encoded = encoder.transform(X_categorical)

        # Combine numerical and categorical features
        X_combined = np.hstack([
            X_numeric,
            X_encoded
        ])

        # Scale ONLY the first three numerical columns
        X_combined[:, :3] = x_scaler.transform(
            X_combined[:, :3]
        )

        # Make prediction
        prediction_scaled = model.predict(X_combined)

        # Convert prediction back to MPG
        prediction = y_scaler.inverse_transform(
            prediction_scaled.reshape(-1, 1)
        )

        predicted_mpg = float(prediction[0][0])

        return {
            "predicted_mpg": round(predicted_mpg, 2),
            "unit": "MPG"
        }

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )
