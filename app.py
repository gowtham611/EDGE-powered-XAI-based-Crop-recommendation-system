import gradio as gr
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load model (e.g., RandomForestClassifier)
model = joblib.load("rf_model.pkl")

# Sample data format: [N, P, K, temperature, humidity, pH, rainfall]
CROP_LABELS = ["apple",
"banana",
"blackgram",
"chickpea",
"coconut",
"coffee",
"cotton",
"grapes",
"jute",
"kidneybeans",
"lentil ",
"maize ",
"mango ",
"mothbeans ",
"mungbean ",
"muskmelon ",
"orange ",
"papaya ",
"pigeonpeas ",
"pomegranate ",
"rice ",
"watermelon"] 

# Create SHAP explainer
explainer = shap.Explainer(model)


def predict_with_explanation(N, P, K, temperature, humidity, ph, rainfall):
    # Define the feature names exactly as they were used during training
    feature_names = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    
    # Prepare the input as a DataFrame with the correct column names (case-sensitive)
    input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]], columns=feature_names)
    
    # Perform prediction using the model
    pred = int(model.predict(input_data)[0])
    # Map the prediction to the crop label
    label = CROP_LABELS[pred].strip()
    
    # SHAP explanation for the input data
    shap_values = explainer.shap_values(input_data)

    # Check the type of shap_values and handle accordingly
    #print("shap_values type:", type(shap_values))
    #if isinstance(shap_values, list):
    #    print("shap_values[pred] shape:", np.shape(shap_values[pred]))
    #    print("shap_values[pred][0] shape:", np.shape(shap_values[pred][0]))
    #else:
    #    print("shap_values shape:", np.shape(shap_values))
    #    print("shap_values[0] shape:", np.shape(shap_values[0]))
    
    shap_value = shap_values[0][:, pred]  # shape: (7,)

    # Generate SHAP bar plot and save as image
    plt.figure(figsize=(8, 4))
    shap.bar_plot(shap_value, feature_names=feature_names, show=False)
    plot_path = "plotsave/shap_explanation.png"
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()

    # Generate SHAP explanation as text
    explanation = f"Explanation for predicted crop: {label}\n"
    
    # Loop through each feature to display its contribution (positive or negative)
    for feature, shap_val in zip(feature_names, shap_value):
        explanation += f"{feature}: {'Increased' if shap_val > 0 else 'Decreased'} by {abs(shap_val):.4f}\n"
    
    # Check terminal output for debugging
    print(explanation)
    # Return the explanation and the path to the SHAP plot
    return label, plot_path




# Gradio inputs
inputs = [
    gr.Number(label="Nitrogen (N)"),
    gr.Number(label="Phosphorus (P)"),
    gr.Number(label="Potassium (K)"),
    gr.Number(label="Temperature (°C)"),
    gr.Number(label="Humidity (%)"),
    gr.Number(label="pH"),
    gr.Number(label="Rainfall (mm)")
]

# Gradio interface
demo = gr.Interface(
    fn=predict_with_explanation,
    inputs=inputs,
    outputs=[
        gr.Text(label="Prediction"),
        gr.Image(type="filepath", label="SHAP Explanation")
    ],
    title="Crop Recommendation System with SHAP",
    description="Predict the best crop and see which features contributed most to the prediction."
)

demo.launch(share=True)  # Set share=True to allow public access
