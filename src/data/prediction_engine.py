# src/data/prediction_engine.py
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_PATH = Path(r"D:\Cotton Updated Project\data\processed\feature_engineering\cotton_rf_model.pkl")
FEATURE_LIST_PATH = Path(r"D:\Cotton Updated Project\data\processed\feature_engineering\cotton_rf_feature_order.txt")

def load_model(model_path=MODEL_PATH):
    model = joblib.load(model_path)
    return model

def load_feature_list(path=FEATURE_LIST_PATH):
    with open(path, "r") as f:
        features = [l.strip() for l in f.readlines() if l.strip()]
    return features

def predict_yield(feature_row: pd.Series, model=None, model_path=MODEL_PATH):
    if model is None:
        model = load_model(model_path)
    # feature_row is pandas Series aligned with model features
    X = feature_row.values.reshape(1, -1)
    pred = model.predict(X)
    return float(pred[0])
