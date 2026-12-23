import pandas as pd
import pytest

from predictor import AccidentRiskPredictor
from preprocessing import coerce_to_canonical


def test_predictor_loads_saved_models_and_predicts():
    p = AccidentRiskPredictor("models", load_deep=False)
    assert "XGBoost" in p.available_models
    demo = pd.read_csv("data/smart_city_demo.csv").head(60)
    scored = p.predict_tabular(demo, model_name="best")
    assert len(scored) == 60
    assert scored["risk_probability"].between(0, 1).all()
    assert set(scored["risk_level"]).issubset({"Low", "Moderate", "High", "Critical"})


def test_invalid_csv_missing_timestamp_raises():
    with pytest.raises(ValueError):
        coerce_to_canonical(pd.DataFrame({"foo": [1, 2], "accident_risk": [0, 1]}))


def test_invalid_csv_missing_target_when_required_raises():
    with pytest.raises(ValueError):
        coerce_to_canonical(pd.DataFrame({"timestamp": ["2024-01-01"], "foo": [1]}), require_target=True)


def test_predictor_rejects_empty_and_unknown_model():
    p = AccidentRiskPredictor("models", load_deep=False)
    with pytest.raises(ValueError):
        p.predict_tabular(pd.DataFrame(), model_name="best")
    with pytest.raises(Exception):
        p.predict_tabular(pd.read_csv("data/smart_city_demo.csv").head(5), model_name="Nope")


def test_input_validation_warns_out_of_range():
    p = AccidentRiskPredictor("models", load_deep=False)
    warnings = p.validate_input(pd.DataFrame({"timestamp": ["2024-01-01 00:00:00"], "speed_limit": [9999]}))
    assert any("speed_limit" in w for w in warnings)
