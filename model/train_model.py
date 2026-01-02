import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("../data/lungcancer.csv")

# Encode categorical columns
le_gender = LabelEncoder()
le_target = LabelEncoder()

data['GENDER'] = le_gender.fit_transform(data['GENDER'])
data['LUNG_CANCER'] = le_target.fit_transform(data['LUNG_CANCER'])

# Split features & target
X = data.drop('LUNG_CANCER', axis=1)
y = data['LUNG_CANCER']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train KNN model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Save model & scaler
joblib.dump(model, "knn_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le_gender, "gender_encoder.pkl")

print("Model files saved successfully!")
