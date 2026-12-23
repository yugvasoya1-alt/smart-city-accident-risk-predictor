# Model artefacts directory

Created by `python train_ml.py` and `python train_dl.py`:

- `feature_pipeline.joblib`, `dl_feature_pipeline.joblib` — fitted sklearn preprocessing
- `random_forest.joblib`, `xgboost.joblib`, `best_model.joblib` — trained tree classifiers
- `lstm_model.keras` — best chronological Keras LSTM checkpoint (by validation PR-AUC)
- `test_holdout.joblib` — held-out tabular test features and labels (for PR curve)
- `training_metadata.json`, `dl_training_metadata.json` — splits, CV scores, parameters
- `evaluation_report.json`, `dl_evaluation_report.json` — genuine test/validation metrics
