from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import joblib

# Load the model
model = joblib.load("rf_model.pkl")

# Define input shape
initial_type = [('float_input', FloatTensorType([None, 7]))]  # 7 features

# Convert to ONNX format
onnx_model = convert_sklearn(model, initial_types=initial_type)

# Save the ONNX model
with open("crop_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())