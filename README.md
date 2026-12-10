
# Day 11 - K-Means Clustering with FastAPI

## AIM
To implement K-Means clustering using Scikit-learn Pipeline and deploy the model using FastAPI.

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Joblib
- FastAPI
- Uvicorn

## Features
1. K-Means Clustering
2. Elbow Method
3. StandardScaler
4. Scikit-learn Pipeline
5. Model Saving and Loading
6. FastAPI Prediction Endpoint
7. Pydantic Input Validation

## How to Run

Install dependencies:

    python -m pip install -r requirements.txt

Run the model:

    python model.py

Start FastAPI:

    python -m uvicorn main:app --reload

Open API documentation:

    http://127.0.0.1:8000/docs

## API Endpoint

POST /predict

Example Input:

    {
        "feature1": 2.5,
        "feature2": 3.5
    }

## Output
The API predicts the cluster for the given input values.

## Result
K-Means clustering was successfully implemented using Pipeline and deployed using FastAPI.
