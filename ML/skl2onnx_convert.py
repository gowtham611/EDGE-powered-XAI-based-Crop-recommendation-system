# skl2onnx_convert_safe.py
import joblib
import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import pickle

# Load model and label encoder
model = joblib.load("rf_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")  # encoder used in train_model.py

# Determine number of input features
# If you have saved the feature list or X columns, better to load them here.
# For example: load X columns saved to a pickle file. Otherwise set n_features manually.
n_features = 7  # adjust if needed

initial_type = [("float_input", FloatTensorType([None, n_features]))]

# Optional conversion options:
# - `zipmap` set to False makes probabilities a tensor instead of a map / dict
options = {id(model): {"zipmap": False}}

onnx_model = convert_sklearn(model, initial_types=initial_type, options=options)

with open("crop_model1.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

# Save label classes for mapping model outputs back to crop names
with open("label_classes.pkl", "wb") as f:
    pickle.dump(label_encoder.classes_, f)

print("Saved crop_model.onnx and label_classes.pkl")