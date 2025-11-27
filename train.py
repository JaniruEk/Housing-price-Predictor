import joblib
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans

from src.paths import DATA_FILE, FEATURE_FILE, MODEL_FILE, SCALER_FILE, CLUSTER_FILE, CLUSTERED_CSV

# Columns with yes/no values retained in the model
BINARY_COLUMNS = [
    "mainroad",
    "basement",
    "hotwaterheating",
    "airconditioning",
]

# Columns to drop prior to training because they are optional inputs
EXCLUDED_COLUMNS = [
    "guestroom",
    "prefarea",
    "furnishingstatus",
]


def train_model() -> None:
    """Train the linear regression model and persist artifacts."""
    print("Loading dataset...")
    df = pd.read_csv(DATA_FILE)

    # Drop optional columns if present
    existing_excluded = [col for col in EXCLUDED_COLUMNS if col in df.columns]
    if existing_excluded:
        df = df.drop(columns=existing_excluded)

    # Convert yes/no categorical columns to binary
    for column in BINARY_COLUMNS:
        if column in df.columns:
            df[column] = df[column].map({"yes": 1, "no": 0})

    # Separate features and target
    X = df.drop(columns=["price"])
    y = df["price"]

    feature_names = X.columns.tolist()

    # Scale numeric features to 0-1 range
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    # Train LightGBM regression model
    print("Training the LightGBM model...")
    model = LGBMRegressor(random_state=42, n_estimators=200)
    model.fit(X_scaled, y)

    # Fit KMeans clustering on scaled features
    n_clusters = 5
    print(f"Fitting KMeans clustering (n_clusters={n_clusters})...")
    clusterer = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = clusterer.fit_predict(X_scaled)

    # Persist artifacts
    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(feature_names, FEATURE_FILE)
    joblib.dump(clusterer, CLUSTER_FILE)

    # Save a CSV with cluster labels for inspection and UI filtering
    clustered = X.copy()
    clustered["price"] = y
    clustered["cluster"] = cluster_labels
    clustered.to_csv(CLUSTERED_CSV, index=False)

    print(f"Success! Model, scaler, features and clusterer saved to '{MODEL_FILE.name}', '{CLUSTER_FILE.name}'.")


if __name__ == "__main__":
    train_model()