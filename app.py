"""Smart City Accident Risk Predictor - local Streamlit dashboard.

All predictions, metrics and explanations come from models trained locally by
`train_ml.py` and `train_dl.py`. No API keys, paid services or external AI calls.

Run:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import folium
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import HeatMap
from sklearn.metrics import average_precision_score, precision_recall_curve

from evaluation import confusion_matrix_figure, metrics_comparison_table
from predictor import RISK_BANDS, AccidentRiskPredictor, assign_risk_level
from preprocessing import load_dataset
from utils.common import DATA_DIR, GENUINE_SOURCES, MODELS_DIR, REPORTS_DIR, read_json, utc_now_iso, write_json

st.set_page_config(page_title="Smart City Accident Risk Predictor", page_icon="🚦", layout="wide")


# ----------------------------------------------------------------------------------
# Cached resource loading
# ----------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading locally trained models...")
def get_predictor() -> AccidentRiskPredictor:
    return AccidentRiskPredictor(MODELS_DIR)


@st.cache_data(show_spinner="Loading demo dataset...")
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def provenance_banner(provenance: dict[str, Any]) -> None:
    kind = provenance.get("dataset_kind", "unknown")
    name = provenance.get("dataset_name", "Unnamed dataset")
    rows = provenance.get("rows")
    rows_str = f"{int(rows):,}" if isinstance(rows, (int, float)) else "?"
    if kind == "synthetic_demo":
        st.warning(
            f"**SYNTHETIC DEMO DATA — NOT REAL ACCIDENT RECORDS** · {name} · "
            f"Samples: {rows_str} · "
            "Generated locally by `utils/generate_demo_data.py` for pipeline demonstration only. "
            "For real decisions, load a licensed genuine dataset (see README.md)."
        )
    elif kind == "genuine":
        st.info(
            f"**GENUINE PUBLIC DATA** · {name} · Samples: {rows_str} · "
            f"Source: {provenance.get('source_url', provenance.get('source', 'documented'))} · "
            f"Licence: {provenance.get('license', 'see README.md')} · "
            f"Label: {provenance.get('target_definition', 'see provenance JSON')}"
        )
    else:
        st.info(f"**USER-SUPPLIED CSV** · {name} · Samples: {rows_str} · Licence/provenance is the user's responsibility.")


def risk_color(prob: float) -> str:
    if prob >= 0.80:
        return "#b2182b"
    if prob >= 0.50:
        return "#ef8a62"
    if prob >= 0.20:
        return "#fddc6c"
    return "#67a9cf"


def build_folium_map(hotspots: pd.DataFrame, scored: pd.DataFrame) -> str:
    center_lat = float(hotspots["latitude"].median()) if len(hotspots) and hotspots["latitude"].notna().any() else 37.77
    center_lon = float(hotspots["longitude"].median()) if len(hotspots) and hotspots["longitude"].notna().any() else -122.42
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles="CartoDB positron")

    fg = folium.FeatureGroup(name="Segment risk hotspots")
    heat_data: list[list[float]] = []
    for _, row in hotspots.iterrows():
        lat, lon = row.get("latitude"), row.get("longitude")
        if pd.isna(lat) or pd.isna(lon):
            continue
        risk = float(row["mean_risk"])
        label = row.get("segment_id", row.get("district", "area"))
        popup = folium.Popup(
            f"<b>{label}</b><br>Mean predicted risk: {risk:.3f}<br>"
            f"Max risk: {float(row['max_risk']):.3f}<br>"
            f"High-risk observations: {int(row['high_risk_count']):,} / {int(row['observations']):,}",
            max_width=280,
        )
        folium.CircleMarker(
            location=[float(lat), float(lon)],
            radius=6 + 20 * risk,
            color=risk_color(risk),
            fill=True,
            fill_color=risk_color(risk),
            fill_opacity=0.65,
            popup=popup,
            tooltip=f"{label}: {risk:.3f}",
        ).add_to(fg)
        heat_data.append([float(lat), float(lon), risk])
    fg.add_to(fmap)

    if heat_data:
        HeatMap(heat_data, radius=18, blur=14, max_zoom=13, name="Risk density heatmap").add_to(fmap)

    # Individual high-risk observations, capped for browser performance
    high = scored[scored["risk_probability"] >= 0.50].head(400)
    layer = folium.FeatureGroup(name="Individual high-risk observations (sample)")
    for _, row in high.iterrows():
        if pd.isna(row.get("latitude")) or pd.isna(row.get("longitude")):
            continue
        folium.CircleMarker(
            location=[float(row["latitude"]), float(row["longitude"])],
            radius=3,
            color="#b2182b",
            fill=True,
            fill_opacity=0.7,
            tooltip=f"p={float(row['risk_probability']):.3f} | {row.get('weather_condition', '')}",
        ).add_to(layer)
    layer.add_to(fmap)
    folium.LayerControl().add_to(fmap)
    return fmap.get_root().render()


def export_html_report(
    provenance: dict[str, Any],
    evaluation: dict[str, Any],
    comparison: pd.DataFrame,
    hotspots: pd.DataFrame,
    importance: pd.DataFrame | None,
) -> str:
    """Build a self-contained HTML report with genuine computed figures and provenance."""
    sections = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Accident Risk Report</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:32px auto;color:#222}"
        "table{border-collapse:collapse;width:100%;margin:12px 0}th,td{border:1px solid #ddd;padding:8px;text-align:left}"
        "th{background:#f3f5f8}.warn{background:#fff4d6;padding:12px;border-left:4px solid #e09f3e}</style>",
        "</head><body><h1>Smart City Accident Risk Predictor — Validation Report</h1>",
        f"<p>Generated (UTC): {utc_now_iso()}</p>",
    ]
    if provenance.get("dataset_kind") == "synthetic_demo":
        sections.append(
            "<div class='warn'><b>DATA DISCLAIMER:</b> This report was produced with "
            "<b>SYNTHETIC DEMO DATA</b> generated locally. It is not evidence about real-world "
            "accident rates and must not be used for safety-critical decisions.</div>"
        )
    sections.append("<h2>Dataset provenance</h2><table>")
    for k, v in provenance.items():
        sections.append(f"<tr><td><b>{k}</b></td><td>{v}</td></tr>")
    sections.append("</table>")

    sections.append("<h2>Test-set performance</h2>")
    sections.append(comparison.to_html())
    sections.append("<h2>Confusion matrices (held-out test)</h2>")
    for name, item in evaluation.get("models", {}).items():
        cm = item.get("test", {}).get("confusion_matrix")
        if cm:
            sections.append(f"<h3>{name}</h3><table><tr><th></th><th>Pred Low</th><th>Pred High</th></tr>"
                            f"<tr><th>Actual Low</th><td>{cm[0][0]}</td><td>{cm[0][1]}</td></tr>"
                            f"<tr><th>Actual High</th><td>{cm[1][0]}</td><td>{cm[1][1]}</td></tr></table>")
    sections.append("<h2>Top predicted risk hotspots</h2>")
    sections.append(hotspots.head(20).to_html(index=False))
    if importance is not None and len(importance):
        sections.append("<h2>Top SHAP features (mean |SHAP|)</h2>")
        sections.append(importance.head(20).to_html(index=False))
    sections.append("<h2>Reproducibility</h2><pre>python utils/generate_demo_data.py\n"
                    "python train_ml.py\npython train_dl.py\nstreamlit run app.py</pre>")
    sections.append("</body></html>")
    return "\n".join(sections)


def main() -> None:
    st.title("🚦 Smart City Accident Risk Predictor")
    st.caption(
        "Local-only machine learning & chronological LSTM forecasting · "
        "Random Forest · XGBoost · Keras LSTM · SHAP · Folium · Plotly"
    )
    st.info(
        "Predictions are **estimated risk probabilities** from locally trained models, not guaranteed accident outcomes. "
        "Use them only as decision-support signals together with domain review and real operational data."
    )
    predictor = get_predictor()
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    if not predictor.available_models and not predictor.has_lstm:
        st.error(
            "No trained models found in `models/`. Run `python train_ml.py` (and optionally "
            "`python train_dl.py`) before launching the dashboard."
        )
        st.stop()

    # ---- Sidebar: dataset & model controls -----------------------------------------
    st.sidebar.header("Data source")
    demo_path = DATA_DIR / "smart_city_demo.csv"
    nyc_path = DATA_DIR / "nyc_motor_vehicle_collisions.csv"
    us_path = DATA_DIR / "us_accidents_genuine.csv"
    choices = ["Synthetic demo (labelled)"]
    if nyc_path.exists():
        choices.append("NYC Motor Vehicle Collisions (genuine)")
    if us_path.exists():
        choices.append("US Accidents (genuine, CC0)")
    choices.append("Upload CSV (this session)")
    source = st.sidebar.radio("Dataset", choices)
    uploaded = None
    if source == "Upload CSV (this session)":
        uploaded = st.file_uploader("Upload a CSV with a timestamp column", type=["csv"])

    if source == "Synthetic demo (labelled)" and demo_path.exists():
        df_raw = load_csv(str(demo_path))
        prov = read_json(demo_path.with_name("smart_city_demo_provenance.json"))
    elif source.startswith("NYC") and nyc_path.exists():
        df_raw = load_csv(str(nyc_path))
        prov = read_json(nyc_path.with_name("nyc_motor_vehicle_collisions_provenance.json"))
    elif source.startswith("US Accidents") and us_path.exists():
        df_raw = load_csv(str(us_path))
        prov = read_json(us_path.with_name("us_accidents_genuine_provenance.json"))
    elif uploaded is not None:
        df_raw = pd.read_csv(uploaded, low_memory=False)
        prov = {
            "dataset_name": uploaded.name,
            "dataset_kind": "user_upload_unverified",
            "rows": len(df_raw),
            "license": "User-supplied; user must verify source and licence",
        }
    else:
        st.warning("Selected dataset file is missing. Generate it with `python utils/generate_demo_data.py` or upload a CSV.")
        st.stop()

    provenance_banner(prov)
    model_options = [m for m in ["RandomForest", "XGBoost", "best"] if m in predictor.available_models]
    if predictor.has_lstm:
        model_options.append("Chronological LSTM")
    if not model_options:
        model_options = ["None"]
    selected_model = st.sidebar.selectbox("Model for dashboard scoring", model_options, index=0)
    ml_model = selected_model if selected_model in predictor.available_models else (predictor.available_models[0] if predictor.available_models else "best")
    st.sidebar.markdown(
        "[Data sources & licences](https://data.cityofnewyork.us/Transportation/"
        "Motor-Vehicle-Collisions-Crashes/h9gi-nx95)"
    )
    with st.sidebar.expander("Genuine dataset sources"):
        for name, meta in GENUINE_SOURCES.items():
            st.markdown(f"**{name}** — {meta['license']}\n\n{meta['url']}\n\n{meta['notes']}")

    # ---- Prepare scoring (cap rows for interactive responsiveness) ------------------
    score_cap = st.sidebar.slider("Rows to score in dashboard", 1000, 30000, 8000, step=1000)
    scoring_df = df_raw.head(score_cap).copy()
    input_warnings = predictor.validate_input(scoring_df)
    with st.expander("Input validation / data quality notes", expanded=bool(input_warnings)):
        if input_warnings:
            for w in input_warnings:
                st.warning(w)
        else:
            st.success("No obvious input-range issues detected in the scored sample.")
        st.caption(
            "Missing values are imputed using statistics learned from the training split only. "
            "Out-of-range numeric values are clamped to documented realistic bounds before scoring."
        )

    with st.spinner("Scoring selected dataset locally..."):
        try:
            if selected_model == "Chronological LSTM":
                if not predictor.has_lstm:
                    raise RuntimeError("LSTM artefacts not found. Run 'python train_dl.py' first.")
                scored = predictor.predict_lstm(scoring_df)
            else:
                scored = predictor.predict_tabular(scoring_df, model_name=ml_model)
            if scored.empty:
                st.error("Scoring produced no rows. Check that the dataset contains valid timestamps and enough history per segment.")
                st.stop()
            hotspots = predictor.hotspots(scored, top_n=60)
            st.session_state["prediction_history"].append({
                "timestamp_utc": utc_now_iso(),
                "source": source,
                "model": selected_model,
                "rows_scored": int(len(scored)),
                "mean_risk_probability": float(scored["risk_probability"].mean()),
                "high_risk_rows": int((scored["risk_probability"] >= 0.50).sum()),
            })
            st.session_state["prediction_history"] = st.session_state["prediction_history"][-50:]
        except Exception as exc:
            st.error(
                "Scoring failed. Common causes: missing/invalid timestamp column, too few rows per segment for LSTM "
                f"sequences (needs > {predictor.sequence_length} rows per segment), or malformed values. Details: {exc}"
            )
            st.stop()

    ml_eval_path = MODELS_DIR / "evaluation_report.json"
    dl_eval_path = MODELS_DIR / "dl_evaluation_report.json"
    comparison_path = REPORTS_DIR / "model_comparison_chronological.json"
    ml_eval = read_json(ml_eval_path) if ml_eval_path.exists() else {}
    dl_eval = read_json(dl_eval_path) if dl_eval_path.exists() else {}
    chrono_cmp = read_json(comparison_path) if comparison_path.exists() else {}

    tab_overview, tab_map, tab_upload, tab_shap, tab_report = st.tabs(
        ["📊 Overview & Analysis", "🗺️ Hotspot Map", "📁 Upload & Predict", "🧠 SHAP Explanations", "📄 Comparison & Report"]
    )

    # ---------------------------------------------------------------- TAB 1 ---------
    with tab_overview:
        col1, col2, col3, col4 = st.columns(4)
        selected_eval = ml_eval.get("models", {}).get(ml_model, {}).get("test", {})
        col1.metric("Mean predicted risk", f"{scored['risk_probability'].mean():.3f}")
        col2.metric("High-risk predictions", f"{int(scored['predicted_high_risk'].sum()):,}")
        if selected_eval:
            col3.metric("Test PR-AUC", f"{selected_eval['pr_auc']:.4f}")
            col4.metric("Test F1-score", f"{selected_eval['f1_score']:.4f}")
        else:
            col3.metric("Test PR-AUC", "—")
            col4.metric("Test F1-score", "—")

        left, right = st.columns(2)
        with left:
            st.subheader("Predicted risk level distribution")
            dist = scored["risk_level"].value_counts().reindex(list(RISK_BANDS.keys()), fill_value=0)
            st.plotly_chart(
                px.bar(x=dist.index, y=dist.values, color=dist.index, color_discrete_map={
                    "Low": "#67a9cf", "Moderate": "#fddc6c", "High": "#ef8a62", "Critical": "#b2182b"
                }, labels={"x": "Risk band", "y": "Observations"}, height=360),
                width="stretch",
            )
        with right:
            st.subheader("Top hotspot segments")
            top = hotspots[["segment_id" if "segment_id" in hotspots else "district", "mean_risk", "observations"]].head(12)
            st.plotly_chart(
                px.bar(top, x="mean_risk", y=top.columns[0], orientation="h",
                       color="mean_risk", color_continuous_scale="Reds", height=360),
                width="stretch",
            )

        st.subheader("Traffic / Weather / Road / Time risk analysis")
        analysis_dim = st.selectbox(
            "Group risk by",
            [c for c in ["weather_condition", "road_type", "hour", "is_rush_hour", "is_weekend",
                         "district", "congestion_index", "visibility_km"] if c in scored.columns],
        )
        if scored[analysis_dim].nunique() > 20:
            tmp = scored.copy()
            tmp[analysis_dim] = pd.qcut(tmp[analysis_dim], q=8, duplicates="drop").astype(str)
            grouped = tmp.groupby(analysis_dim, observed=True)["risk_probability"].agg(["mean", "size"]).reset_index()
        else:
            grouped = scored.groupby(analysis_dim, observed=True)["risk_probability"].agg(["mean", "size"]).reset_index()
        st.plotly_chart(
            px.bar(grouped, x=analysis_dim, y="mean", color="mean", color_continuous_scale="YlOrRd",
                   title=f"Mean predicted accident risk by {analysis_dim}", height=380),
            width="stretch",
        )

        if selected_eval.get("confusion_matrix"):
            st.subheader("Held-out test confusion matrix")
            st.plotly_chart(confusion_matrix_figure(selected_eval["confusion_matrix"], f"{ml_model} — Test set"),
                            width="stretch")

        holdout_path = MODELS_DIR / "test_holdout.joblib"
        if holdout_path.exists() and ml_model in predictor.models:
            holdout = joblib.load(holdout_path)
            y_true = holdout["y_test"]
            y_prob = predictor.models[ml_model].predict_proba(holdout["X_test"])[:, 1]
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            fig = go.Figure(go.Scatter(x=recall, y=precision, mode="lines", name=ml_model))
            fig.update_layout(title="Precision–Recall curve (held-out test)", xaxis_title="Recall",
                              yaxis_title="Precision", height=380)
            fig.add_annotation(x=0.75, y=0.15, text=f"PR-AUC = {average_precision_score(y_true, y_prob):.4f}",
                               showarrow=False, xref="paper", yref="paper")
            st.plotly_chart(fig, width="stretch")

    # ---------------------------------------------------------------- TAB 2 ---------
    with tab_map:
        st.subheader("Interactive accident risk hotspots")
        st.caption("Folium map of predicted risk by road segment/district. Layers can be toggled.")
        map_html = build_folium_map(hotspots, scored)
        st.components.v1.html(map_html, height=620, scrolling=True)
        st.download_button(
            "Download hotspot map (HTML)", map_html.encode("utf-8"),
            file_name="accident_risk_hotspots.html", mime="text/html",
        )
        st.dataframe(hotspots.head(30), width="stretch")

    # ---------------------------------------------------------------- TAB 3 ---------
    with tab_upload:
        st.subheader("Upload a CSV for genuine local risk scoring")
        st.write(
            "Required: a `timestamp` column (aliases: `Start_Time`, `crash_date`, `datetime`) and "
            "any available canonical features (`latitude`, `longitude`, `traffic_volume`, "
            "`avg_speed`, `weather_condition`, ...). Missing features are imputed with training medians."
        )
        up = st.file_uploader("CSV upload", type=["csv"], key="predict_upload")
        if up is not None:
            up_df = pd.read_csv(up, low_memory=False)
            st.success(f"Loaded {len(up_df):,} rows from {up.name}")
            try:
                mode = st.radio("Scoring mode", ["Tabular ML (row-wise)", "Chronological LSTM (sequence forecast)"],
                                horizontal=True)
                if mode.startswith("Tabular"):
                    preds = predictor.predict_tabular(up_df.head(50000), model_name=ml_model)
                else:
                    preds = predictor.predict_lstm(up_df.head(50000))
                st.metric("Mean risk probability", f"{preds['risk_probability'].mean():.4f}")
                st.dataframe(preds[["timestamp", "segment_id", "risk_probability", "risk_level"]].head(200),
                             width="stretch")
                st.plotly_chart(
                    px.histogram(preds, x="risk_probability", nbins=40, color="risk_level", height=350),
                    width="stretch",
                )
                st.download_button(
                    "Download predictions (CSV)", preds.to_csv(index=False).encode("utf-8"),
                    file_name="accident_risk_predictions.csv", mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Prediction error: {exc}")

    # ---------------------------------------------------------------- TAB 4 ---------
    with tab_shap:
        st.subheader("SHAP model explanations")
        st.caption(
            "Genuine SHAP TreeExplainer values computed from the selected trained tree model "
            "(no synthetic or hardcoded importances)."
        )
        if ml_model not in predictor.models:
            st.info("Train a tree model first: `python train_ml.py`")
        else:
            n_explain = st.slider("Background rows for SHAP", 20, 200, 80, step=20)
            try:
                with st.spinner("Computing SHAP values locally..."):
                    importance = predictor.global_importance(scoring_df, model_name=ml_model, max_samples=n_explain)
                st.plotly_chart(
                    px.bar(importance.head(20), x="mean_abs_shap", y="feature", orientation="h",
                           color="mean_abs_shap", color_continuous_scale="Blues",
                           title="Global feature importance (mean |SHAP|)", height=520),
                    width="stretch",
                )
                row_idx = st.number_input("Observation index to explain", 0, min(199, len(scoring_df) - 1), 0)
                local = predictor.feature_contributions(scoring_df, row_index=int(row_idx), model_name=ml_model)
                st.plotly_chart(
                    px.bar(local.head(15), x="shap_value", y="feature", orientation="h",
                           color="shap_value", color_continuous_scale="RdBu",
                           title=f"Local SHAP contributions for row {row_idx}", height=460),
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"SHAP explanation failed: {exc}")
            if predictor.has_lstm:
                with st.expander("LSTM DeepExplainer SHAP (experimental)"):
                    try:
                        dl_imp = predictor.lstm_shap_importance(scoring_df.head(200))
                        st.plotly_chart(
                            px.bar(dl_imp.head(15), x="mean_abs_shap", y="feature", orientation="h",
                                   title="LSTM mean |SHAP| over timesteps", height=400),
                            width="stretch",
                        )
                    except Exception as exc:
                        st.info(f"LSTM SHAP unavailable for this input: {exc}")

    # ---------------------------------------------------------------- TAB 5 ---------
    with tab_report:
        st.subheader("Model comparison & exportable report")
        eval_rows: dict[str, dict] = {}
        for name, item in ml_eval.get("models", {}).items():
            eval_rows[name] = item.get("test", {})
        if dl_eval.get("test"):
            eval_rows["Chronological LSTM"] = dl_eval["test"]
        if eval_rows:
            comparison = metrics_comparison_table(eval_rows)
            st.dataframe(comparison.style.format("{:.4f}"), width="stretch")
            for name, item in ml_eval.get("models", {}).items():
                cv = item.get("cv", {})
                if cv:
                    st.write(
                        f"**{name} {cv.get('folds')}-fold CV** — "
                        f"PR-AUC {cv['pr_auc']['mean']:.4f} ± {cv['pr_auc']['std']:.4f}, "
                        f"F1 {cv['f1']['mean']:.4f} ± {cv['f1']['std']:.4f}"
                    )
        else:
            comparison = pd.DataFrame()
            st.info("No evaluation report yet. Run `python train_ml.py`.")

        try:
            global_imp = predictor.global_importance(scoring_df, model_name=ml_model, max_samples=80)
        except Exception:
            global_imp = None
        html_report = export_html_report(prov, ml_eval, comparison, hotspots, global_imp)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (REPORTS_DIR / "accident_risk_report.html").write_text(html_report, encoding="utf-8")
        st.download_button(
            "Download HTML report", html_report.encode("utf-8"),
            file_name="accident_risk_report.html", mime="text/html",
        )
        st.download_button(
            "Download evaluation metrics (JSON)",
            json.dumps({"provenance": prov, "ml_evaluation": ml_eval, "dl_evaluation": dl_eval},
                       indent=2, default=str).encode("utf-8"),
            file_name="evaluation_summary.json", mime="application/json",
        )


if __name__ == "__main__":
    main()
