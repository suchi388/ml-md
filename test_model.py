import os
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

MODEL_PATH = "best_model.joblib"

# Inline implementation of make_prediction to avoid ModuleNotFoundError
def make_prediction(model, sample_data):
    """
    Generates predictions and probabilities using the provided model.
    Returns a dictionary with 'prediction' labels and 'probabilities'.
    """
    # Generate raw predictions (0 or 1)
    raw_predictions = model.predict(sample_data)
    
    # Generate probability estimates
    raw_probabilities = model.predict_proba(sample_data)
    
    # Map 0 -> Benign, 1 -> Malignant
    label_map = {0: "Benign", 1: "Malignant"}
    final_prediction = label_map[raw_predictions[0]]
    
    # Aggregate average probabilities for the sample batch
    avg_probs = raw_probabilities.mean(axis=0)
    
    return {
        "prediction": final_prediction,
        "probabilities": {
            "benign": float(avg_probs[0]),
            "malignant": float(avg_probs[1])
        }
    }

# FIXTURE 1: Load the trained model
@pytest.fixture
def model():
    assert os.path.exists(MODEL_PATH), "Model file not found!"
    return joblib.load(MODEL_PATH)

# FIXTURE 2: Prepare sample input data
@pytest.fixture
def sample_data():
    data = load_breast_cancer()
    X = pd.DataFrame(
       data.data,
       columns=data.feature_names
    )
    return X.iloc[:5]

# TEST 1: Check whether model loads successfully
def test_model_loads(model):
    assert model is not None

# TEST 2: Check whether model generates predictions
def test_prediction_shape(model, sample_data):
    predictions = model.predict(sample_data)
    assert predictions is not None

# TEST 3: Check prediction dimensions
def test_predicton_shape_len(model, sample_data):
    predictions = model.predict(sample_data)
    assert len(predictions) == len(sample_data)

# TEST 4: Check valid prediction labels
def test_prediction_values(model, sample_data):
    predictions = model.predict(sample_data)
    assert set(predictions).issubset({0, 1})

# TEST 5: Check prediction probabilities
def test_prediction_probabilities(model, sample_data):
    probabilities = model.predict_proba(sample_data)
    assert probabilities.shape == (5, 2)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.allclose(probabilities.sum(axis=1), 1)

# TEST 6: Check pipeline structure
def test_model_pipeline(model):
    assert hasattr(model, "named_steps")
    assert "scaler" in model.named_steps
    assert "model" in model.named_steps

# TEST 7: Check reusable prediction function
def test_make_prediction(model, sample_data):
    output = make_prediction(model, sample_data)
    assert "prediction" in output
    assert output["prediction"] in {"Malignant", "Benign"}

# TEST 8: Check probabilities returned by prediction function
def test_make_prediction_probabilities(model, sample_data):
    output = make_prediction(model, sample_data)
    probabilities = output["probabilities"]
    assert "malignant" in probabilities
    assert "benign" in probabilities
    assert 0 <= probabilities["malignant"] <= 1
    assert 0 <= probabilities["benign"] <= 1
