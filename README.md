# Housing Price Prediction & Market Segmentation

This project predicts house prices and provides market-segmentation insights using a LightGBM regression model and KMeans clustering. It includes a FastAPI backend that serves predictions and a Streamlit frontend for interactive exploration, prediction and cluster-based market statistics.

**Key features**
- Predict house prices using a trained LightGBM model.
- Segment the housing market using KMeans clusters on scaled features.
- Interactive Streamlit UI with:
  - Predict tab to enter house attributes and get a price estimate (and cluster assignment).
  - Market Stats tab with per-cluster summaries, histograms, representative listings, and automatic textual insights.
- Model artifacts saved under `models/` (model, scaler, feature names, clusterer, clustered CSV).

**Repository layout**
- `app.py` — single-entry script: runs Streamlit UI (default) or FastAPI (`python app.py api`).
- `train.py` — training script: fits LightGBM regressor, scales features, computes KMeans clusters, and saves artifacts to `models/`.
- `src/paths.py` — path constants for data and model artifacts.
- `src/predictor.py` — model/scaler/feature loader and prediction helpers (includes `predict_cluster`).
- `src/api.py` — FastAPI app exposing `/predict` endpoint.
- `models/` — generated artifacts (created by `train.py`):
  - `house_model.pkl`, `scaler.pkl`, `features.pkl`, `clusterer.pkl`, `clustered.csv`
- `Housing.csv` — dataset used for training (CSV file expected at project root).
- `requirements.txt` — Python dependencies.

Getting started
---------------
Prerequisites:
- Python 3.8+ (project tested with Python 3.13 in this workspace)
- pip

Install dependencies:

```powershell
C:/Python313/python.exe -m pip install -r requirements.txt
```

Training the model (produces artifacts under `models/`):

```powershell
C:/Python313/python.exe train.py
```

This will:
- Load `Housing.csv`.
- Drop optional fields (`guestroom`, `prefarea`, `furnishingstatus`) if present.
- Convert yes/no columns to binary.
- Scale numeric features with `MinMaxScaler`.
- Train a LightGBM regressor and save it to `models/house_model.pkl`.
- Fit KMeans on the scaled features and save `models/clusterer.pkl` and `models/clustered.csv`.

Run the API (used by the UI):

```powershell
C:/Python313/python.exe app.py api
# or directly:
C:/Python313/python.exe -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

Run the Streamlit UI:

```powershell
C:/Python313/python.exe -m streamlit run app.py
```

Open `http://localhost:8501` in your browser to use the UI. The UI will call the FastAPI backend at `http://localhost:8000` by default.

How to use the app
------------------
- Predict tab: enter house attributes (area, bedrooms, bathrooms, stories, parking, and yes/no features) and click **Predict Price**. The UI will display the predicted price and the cluster assignment (if clustering exists).
- Market Stats tab: explore overall market-level statistics or filter by cluster to see per-segment histograms, representative listings, and automatic insights (features that differ from the market average).

API
---
- `POST /predict` — accepts a JSON payload with feature names matching `models/features.pkl` and returns `{ "prediction": <float> }`.


Model artifacts
---------------
The following artifacts are written to the `models/` directory by `train.py`:
- `house_model.pkl` — LightGBM model (joblib)
- `scaler.pkl` — MinMaxScaler (joblib)
- `features.pkl` — list of feature names used by the model (joblib)
- `clusterer.pkl` — KMeans clusterer (joblib)
- `clustered.csv` — CSV of input samples with a `cluster` column for UI/analysis



