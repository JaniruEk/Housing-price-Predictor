from functools import lru_cache
from typing import Dict, List, Tuple, Optional

import joblib
import pandas as pd
from pathlib import Path

from .paths import FEATURE_FILE, MODEL_FILE, SCALER_FILE, CLUSTER_FILE


@lru_cache(maxsize=1)
def load_artifacts() -> Tuple[object, object, List[str], Optional[object]]:
    """Load trained model, scaler, feature names, and optional clusterer."""
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    feature_names = joblib.load(FEATURE_FILE)
    clusterer = None
    if Path(CLUSTER_FILE).exists():
        try:
            clusterer = joblib.load(CLUSTER_FILE)
        except Exception:
            clusterer = None
    return model, scaler, feature_names, clusterer


def get_feature_names() -> List[str]:
    """Expose feature names for UI and validation."""
    _, _, feature_names, _ = load_artifacts()
    return feature_names


def predict_price(payload: Dict[str, float]) -> float:
    """Return the predicted price for the provided payload."""
    model, scaler, feature_names, _ = load_artifacts()

    features = pd.DataFrame([payload])
    features = features[feature_names]
    transformed = scaler.transform(features)

    prediction = model.predict(transformed)[0]
    return float(prediction)


def predict_cluster(payload: Dict[str, float]) -> Optional[int]:
    """Return the cluster index for the provided payload (if a clusterer exists)."""
    _, scaler, feature_names, clusterer = load_artifacts()
    if clusterer is None:
        return None
    features = pd.DataFrame([payload])
    features = features[feature_names]
    transformed = scaler.transform(features)
    cluster = int(clusterer.predict(transformed)[0])
    return cluster
