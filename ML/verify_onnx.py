# verify_onnx.py
import onnxruntime as ort
import numpy as np
import joblib
import pickle

# input sample matching training features e.g. [N, P, K, temperature, humidity, ph, rainfall]
sample = np.array([[90.0, 42.0, 43.0, 20.0, 80.0, 6.5, 200.0]], dtype=np.float32)

# load model
sess = ort.InferenceSession("crop_model.onnx", providers=['CPUExecutionProvider'])

# Inspect input name(s)
input_name = sess.get_inputs()[0].name
print("ONNX model input name:", input_name)

# Run. If you used options={'zipmap': False}, probabilities are returned as a tensor (not a dict)
outputs = sess.run(None, {input_name: sample})
# Typical output layout for a classifier converted by skl2onnx:
# outputs[0] -> predicted label(s) (int64)
# outputs[1] -> probability array (float32) shape (1, n_classes)
print("Raw outputs:")
for i, out in enumerate(outputs):
    print(i, type(out), np.array(out).shape)

pred_label_numeric = outputs[1].ravel()[0]
print("pred_label_numeric:", pred_label_numeric)

# Map numeric label back to string label
# Option A: load the label encoder used during training
label_encoder = joblib.load("label_encoder.pkl")
pred_label_name = label_encoder.inverse_transform([pred_label_numeric])[0]
print("Predicted crop:", pred_label_name)

# Option B: or if you saved label classes as string list
# import pickle
# classes = pickle.load(open('label_classes.pkl','rb'))
# pred_label_name = classes[pred_label_numeric]