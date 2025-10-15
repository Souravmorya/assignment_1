# app/utils.py
import joblib
import numpy as np

def load_model(model_path):
    return joblib.load(model_path)

def preprocess_input(data):
    """
    Expects data to be a list of features. Example: [5.1, 3.5, 1.4, 0.2]
    """
    return np.array(data).reshape(1, -1)
