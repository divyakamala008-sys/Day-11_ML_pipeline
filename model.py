
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

import joblib

# Generate dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    random_state=42
)

# Elbow Method
inertia = []

for k in range(1, 11):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)

plt.plot(range(1, 11), inertia, marker='o')
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()

# Create Pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('kmeans', KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    ))
])

# Train model
pipeline.fit(X)

# Predict clusters
predictions = pipeline.predict(X)

# Evaluate model
score = silhouette_score(
    pipeline.named_steps['scaler'].transform(X),
    predictions
)

print("K-Means Clustering")
print("Total Samples:", len(X))
print("Number of Clusters:", len(set(predictions)))
print("Silhouette Score:", score)

# Save model
joblib.dump(pipeline, "model.joblib")

print("Model saved successfully!")
