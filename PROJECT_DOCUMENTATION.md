# Project Documentation — Smart City Accident Risk Predictor

## Architecture (simple)
- **Data layer** (data/, utils/): generates/loads CSVs + provenance JSON. generate_demo_data.py makes a labelled synthetic panel; etch_real_data.py downloads/normalises genuine public data (NYC Open Data) with no API key.
- **Preprocessing** (preprocessing.py): schema/alias coercion, validation-friendly canonical columns, feature engineering (time cyclical, rush/night/weekend, speed/congestion/weather interactions, past-only lags/rolling per segment), train-only FeaturePipeline (median impute + scale numerics, impute+one-hot categoricals), stratified and chronological split helpers, and LSTM sequence builder.
- **ML training** (	rain_ml.py): fits RandomForest + XGBoost on stratified 70/15/15 split; 3-fold stratified CV on train only; optional RandomizedSearchCV; selects best by validation PR-AUC; saves models/pipeline/holdout/metadata/evaluation.
- **DL training** (	rain_dl.py): builds per-segment 12-step sequences (past features -> next risk), strict chronological 70/15/15 split, class weights, EarlyStopping/Checkpoint on val PR-AUC, evaluates best checkpoint on future test window; saves Keras model + metadata.
- **Evaluation** (evaluation.py): computes accuracy/precision/recall/F1/PR-AUC/ROC-AUC/confusion matrix from real predictions; comparison table/plots.
- **Inference** (predictor.py): loads saved artefacts, validates/clamps inputs, engineers features, returns risk probability + risk band (Low/Moderate/High/Critical) separately; SHAP TreeExplainer/DeepExplainer; hotspot aggregation. No hardcoded predictions.
- **Dashboard** (pp.py): Streamlit UI for overview analytics, Folium hotspot map, CSV upload scoring, SHAP explanations, model comparison and HTML/JSON report export. Local only.
- **Tests** (	ests/): pytest covers generation/schema, preprocessing/splits/sequences, metric correctness, ML train+SHAP+inference, DL chronological smoke, real-data normalisers, invalid input/model loading.

## Module-by-module

### utils/common.py
Constants (canonical columns, feature lists, sources/licences), paths, set_seed, JSON helpers, provenance stamp. Ensures reproducibility and documented data provenance.

### utils/generate_demo_data.py
Creates a **synthetic demo** hourly segment×time panel using an explicit latent logistic risk process (weather/traffic/time/road effects + noise). Writes CSV + provenance (dataset_kind=synthetic_demo). Not real accidents.

### utils/fetch_real_data.py
Downloads genuine public data (NYC Socrata CSV endpoint via equests, no API key) or normalises a user-downloaded US Accidents CSV. Maps to canonical schema, defines target explicitly, writes provenance (source URL, licence, target definition). Excludes post-crash leakage fields.

### preprocessing.py
- coerce_to_canonical: maps aliases (Start_Time/Severity/Weather_Condition etc.), parses timestamps, enforces binary target when required, fills missing canonical columns.
- engineer_features: calendar/cyclical features, rush/night/weekend, speed/congestion/weather/visibility interactions, past-only lag/rolling stats per segment (no target leakage, no future).
- FeaturePipeline: fit on train only; impute+scale numerics, impute+one-hot categoricals; saves/loads via joblib.
- stratified_split / chronological_split: non-overlapping splits.
- uild_sequences: per-segment sliding windows of past L rows -> label at end row; returns aligned indices.

### 	rain_ml.py
Loads data, engineers features, stratified split, fits pipeline on train, trains RF+XGBoost (class-imbalance aware), CV on train, optional tuning, evaluates on val/test, selects best by validation PR-AUC, saves artefacts + JSON reports.

### 	rain_dl.py
Chronological split by timestamp; pipeline fit on train period; builds sequences; trains 2-layer LSTM with class weights and early stopping/checkpoint on val PR-AUC; reloads best checkpoint; evaluates val/test; saves model + metadata/report.

### evaluation.py
compute_metrics returns thresholded metrics + PR-AUC/ROC-AUC/confusion matrix/classification report. cross_validate_estimator uses StratifiedKFold. Plot/report helpers produce figures from real values.

### predictor.py
Loads models/pipelines. Validates inputs (required timestamp, realistic bounds clamped with warnings), prepares features, predicts probabilities via predict_proba/Keras model, assigns risk bands, computes SHAP explanations and spatial hotspot aggregates.

### pp.py
Streamlit dashboard. Shows provenance banner (synthetic vs genuine vs user upload), validation warnings, scoring (tabular or LSTM), analytics charts, Folium hotspot map, CSV upload/predict/download, SHAP plots, model comparison (native + fair chronological window report) and exportable HTML/JSON report + prediction history. Includes disclaimer: probabilities are model estimates, not guaranteed outcomes.

## Data leakage & evaluation controls
- Target never used as an input feature; post-crash NYC contributing-factor fields excluded.
- Lags/rolling features use past-only windows per segment.
- Scalers/imputers/encoders fit on training data only.
- ML: stratified train/val/test + CV on train; model selection on validation; test reported once.
- DL: strict chronological split (future holdout) + sequence windows ending before prediction time.

## Limitations
- Demo dataset is synthetic (not real accidents). Genuine NYC sample lacks weather/traffic sensors (imputed) and uses injury/fatality proxy target.
- Class imbalance and time distribution shift reduce PR-AUC/F1 on future windows; accuracy can be misleading.
- Probabilities are **uncalibrated model scores** (relative risk ranking), not certified real-world frequencies.
- Not for safety-critical or automated enforcement decisions without local validation and domain review.
