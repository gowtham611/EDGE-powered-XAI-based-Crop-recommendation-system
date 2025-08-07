import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
from sklearn.preprocessing import StandardScaler

crop = pd.read_csv('Crop_Recommendation.csv')
crop.head()
crop.describe()
crop.isnull().sum()
print(type(crop))


le = LabelEncoder()

le.fit(crop['label'])

crop['crop_encoded'] = le.fit_transform(crop['label'])

crop_label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
#le.classes = contains the original crop names
#le.transform = contains the unique labels in the order they were transformed
#zip = combines the two lists into a dictionary


print("Crop to Label Mapping:")
for crop_name, label in crop_label_mapping.items():
    print(f"{crop_name} → {label}")

crop
print(type(crop))

X = crop.drop(columns=['label', 'crop_encoded'])
y = crop['crop_encoded']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


Decison = DecisionTreeClassifier(random_state=42)
Decison.fit(X_train, y_train)
y_pred = Decison.predict(X_test)
print("Decision Tree Classifier Accuracy: ", accuracy_score(y_test, y_pred) * 100)

XGBoost = RandomForestClassifier(random_state=42)
XGBoost.fit(X_train, y_train)  
y_pred = XGBoost.predict(X_test)
print("XGBoost Classifier Accuracy: ", accuracy_score(y_test, y_pred) * 100)

joblib.dump(model, 'rf_model.pkl')
joblib.dump(le, 'label_encoder.pkl')
joblib.dump(Decison, 'Decision_model.pkl')
joblib.dump(XGBoost, 'XGBoost_model.pkl')

accuracy = model.score(X_test, y_test)
print("Random forest models accuracy - " ,accuracy *100)
print("CLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))
print("CONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred))

print("enter the N, P, K, temperature, humidity, ph, rainfall")
N = float(input("Enter N: "))
P = float(input("Enter P: "))
K = float(input("Enter K: "))
temperature = float(input("Enter temperature: "))
humidity = float(input("Enter humidity: "))
ph = float(input("Enter ph: "))
rainfall = float(input("Enter rainfall: "))
predict_data = pd.DataFrame(
    [[N, P, K, temperature, humidity, ph, rainfall]],
    columns=X.columns  # Use the same feature names as training
)
print(predict_data)


predict_crop = model.predict(predict_data)
predict_crop_label = le.inverse_transform(predict_crop)[0]
result_df = pd.DataFrame({
    "Predicted Crop": [predict_crop_label]
})
print(result_df)


