import sys
import os
import requests
import streamlit as st
import uvicorn
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import numpy as np

from src.api import app as fastapi_app
from src.predictor import get_feature_names, predict_cluster
from src.paths import DATA_FILE, MODELS_DIR, CLUSTERED_CSV

# Expose FastAPI instance for uvicorn discovery
app = fastapi_app


def _bool_input(label: str) -> int:
    return 1 if st.selectbox(label, ["yes", "no"]) == "yes" else 0


def _collect_user_input() -> dict:
    st.sidebar.header("House Attributes")

    area = st.sidebar.number_input("Area (sq ft)", min_value=200, max_value=15000, value=2000, step=50)
    bedrooms = st.sidebar.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
    bathrooms = st.sidebar.number_input("Bathrooms", min_value=1, max_value=10, value=2, step=1)
    stories = st.sidebar.number_input("Stories", min_value=1, max_value=4, value=2, step=1)
    parking = st.sidebar.number_input("Parking Spaces", min_value=0, max_value=5, value=1, step=1)

    mainroad = _bool_input("Main Road")
    basement = _bool_input("Basement")
    hotwaterheating = _bool_input("Hot Water Heating")
    airconditioning = _bool_input("Air Conditioning")

    return {
        "area": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "stories": stories,
        "mainroad": mainroad,
        "basement": basement,
        "hotwaterheating": hotwaterheating,
        "airconditioning": airconditioning,
        "parking": parking,
    }


def run_streamlit() -> None:
    API_URL = os.getenv("HOUSING_API_URL", "http://localhost:8000")
    st.title("🏠 Housing Price Prediction")
    st.caption("Powered by FastAPI and Streamlit")
    # Two tabs: Prediction and Market Statistics
    tab1, tab2 = st.tabs(["Predict", "Market Stats"])

    with tab1:
        feature_names = get_feature_names()
        st.write("Model expects the following features:")
        st.code(", ".join(feature_names), language="text")

        payload = _collect_user_input()

        if st.button("Predict Price"):
            try:
                response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                response.raise_for_status()
                prediction = response.json()["prediction"]
                st.success(f"Estimated House Price: ₹{prediction:,.0f}")
                # Show cluster assignment (local, using artifacts)
                cluster = predict_cluster(payload)
                if cluster is not None:
                    st.info(f"This house falls into cluster #{cluster} — view Market Stats for cluster-specific charts.")
                else:
                    st.info("No clusterer available (train with clustering to enable segmentation).")
            except requests.RequestException as exc:
                st.error(f"API request failed: {exc}")
            except KeyError:
                st.error("Unexpected response structure from API.")

    with tab2:
        st.header("Market Statistics")
        try:
            df = pd.read_csv(DATA_FILE)
        except Exception as e:
            st.error(f"Could not load data file: {e}")
            return

        # Load clustered CSV if present and allow filtering
        if CLUSTERED_CSV.exists():
            clustered = pd.read_csv(CLUSTERED_CSV)
            st.sidebar.header("Cluster filter")
            clusters = sorted(clustered["cluster"].unique().tolist())
            sel = st.sidebar.multiselect("Show clusters", clusters, default=clusters)
            df_display = clustered[clustered["cluster"].isin(sel)]
        else:
            df_display = df

        # Basic statistics
        price = df_display["price"].dropna()
        stats = price.describe()
        st.subheader("Price Summary")
        st.table(stats.to_frame(name="value"))

        # If clustered data exists, show cluster overview and insights
        if CLUSTERED_CSV.exists():
            st.subheader("Cluster Overview")
            # compute overview metrics per cluster
            overview = clustered.groupby("cluster").agg(
                samples=("price", "count"),
                mean_price=("price", "mean"),
                median_price=("price", "median"),
                std_price=("price", "std"),
                mean_area=("area", "mean"),
                mean_bedrooms=("bedrooms", "mean"),
            )
            overview = overview.reset_index().sort_values(by="mean_price", ascending=False)
            st.dataframe(overview)

            st.markdown("---")

            st.subheader("Cluster Drilldown")
            chosen = st.selectbox("Select cluster to inspect", options=overview["cluster"].tolist())
            cluster_df = clustered[clustered["cluster"] == chosen]

            # Cluster basic stats
            cols = st.columns(4)
            cols[0].metric("Cluster", f"#{chosen}")
            cols[1].metric("Samples", f"{len(cluster_df)}")
            cols[2].metric("Mean Price", f"₹{cluster_df['price'].mean():,.0f}")
            cols[3].metric("Median Price", f"₹{cluster_df['price'].median():,.0f}")

            # Price distribution within cluster
            st.subheader("Price Distribution (Cluster)")
            fig_c, ax_c = plt.subplots()
            ax_c.hist(cluster_df["price"].dropna(), bins=30, color="#ff7f0e", edgecolor="white")
            ax_c.set_xlabel("Price")
            ax_c.set_ylabel("Count")
            st.pyplot(fig_c)

            # Compare cluster to overall: mean differences
            st.subheader("Cluster vs Overall")
            numeric = clustered.select_dtypes(include=[np.number]).drop(columns=["cluster"]).columns.tolist()
            overall_means = clustered[numeric].mean()
            cluster_means = cluster_df[numeric].mean()
            diff = (cluster_means - overall_means).sort_values(ascending=False)
            df_diff = diff.to_frame(name="cluster_minus_overall").reset_index().rename(columns={"index": "feature"})
            st.table(df_diff.head(10))

            # Representative examples (closest to centroid)
            st.subheader("Representative Listings (closest to cluster centroid)")
            centroid = cluster_df[numeric].mean().values
            dists = np.linalg.norm(cluster_df[numeric].values - centroid, axis=1)
            rep = cluster_df.assign(_dist=dists).sort_values("_dist").head(5).drop(columns=["_dist"]) 
            st.dataframe(rep)

            # Generate textual insights: pick top positive/negative features by z-score
            st.subheader("Automatic Insights")
            insights = []
            overall_std = clustered[numeric].std().replace(0, 1)
            z = (cluster_means - overall_means) / overall_std
            strong = z[abs(z) > 0.5].sort_values(ascending=False)
            for feature, val in strong.items():
                if val > 0:
                    insights.append(f"Cluster {chosen} tends to have higher {feature} than average ({val:.2f} stds above).")
                else:
                    insights.append(f"Cluster {chosen} tends to have lower {feature} than average ({abs(val):.2f} stds below).")
            if not insights:
                st.info("No strong differences detected vs overall market (threshold: 0.5 std).")
            else:
                for s in insights:
                    st.write("- ", s)

        # Key metrics
        cols = st.columns(4)
        cols[0].metric("Mean", f"₹{price.mean():,.0f}")
        cols[1].metric("Median", f"₹{price.median():,.0f}")
        cols[2].metric("Std Dev", f"₹{price.std():,.0f}")
        cols[3].metric("Samples", f"{len(price)}")

        # Histogram
        st.subheader("Price Distribution")
        fig, ax = plt.subplots()
        ax.hist(price, bins=40, color="#4c78a8", edgecolor="white")
        ax.set_xlabel("Price")
        ax.set_ylabel("Count")
        st.pyplot(fig)

        # Boxplot
        st.subheader("Price Boxplot")
        fig2, ax2 = plt.subplots()
        ax2.boxplot(price, vert=False)
        ax2.set_xlabel("Price")
        st.pyplot(fig2)

        # Scatter price vs area
        if "area" in df.columns:
            st.subheader("Price vs Area")
            fig3, ax3 = plt.subplots()
            ax3.scatter(df["area"], df["price"], alpha=0.6)
            ax3.set_xlabel("Area (sq ft)")
            ax3.set_ylabel("Price")
            st.pyplot(fig3)

        # Correlations
        st.subheader("Feature Correlations")
        numeric = df.select_dtypes(include=[np.number])
        corr = numeric.corr()
        st.dataframe(corr)

        # Model coefficient importance (if model available)
        model_file = MODELS_DIR / "house_model.pkl"
        feat_file = MODELS_DIR / "features.pkl"
        if model_file.exists() and feat_file.exists():
            try:
                model = joblib.load(model_file)
                feat_names = joblib.load(feat_file)
                if hasattr(model, "coef_"):
                    coefs = np.array(model.coef_).ravel()
                    df_imp = pd.DataFrame({"feature": feat_names, "coef": coefs})
                    df_imp["abs_coef"] = df_imp["coef"].abs()
                    df_imp = df_imp.sort_values(by="abs_coef", ascending=False).reset_index(drop=True)
                    st.subheader("Model Coefficients (importance)")
                    st.table(df_imp.head(10).drop(columns=["abs_coef"]))
            except Exception as e:
                st.warning(f"Could not load model/importances: {e}")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "api":
        uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
    else:
        run_streamlit()


if __name__ == "__main__":
    main()
