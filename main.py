
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

app = FastAPI(title="K-Means Clustering API")

# Load trained model
model = joblib.load("model.joblib")


# Input validation
class PredictionInput(BaseModel):
    feature1: float
    feature2: float


# Home endpoint
@app.get("/")
def home():
    return {"message": "K-Means API is running successfully"}


# Prediction endpoint
@app.post("/predict")
def predict(data: PredictionInput):

    input_data = np.array([
        [data.feature1, data.feature2]
    ])

    prediction = model.predict(input_data)

    return {
        "input": data.model_dump(),
        "predicted_cluster": int(prediction[0])
    }
