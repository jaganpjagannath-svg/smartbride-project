import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("dataset/credit_card_approval_dataset_.csv")

# Convert categorical values
df["Owns_Car"] = df["Owns_Car"].map({"Yes": 1, "No": 0})
df["Owns_House"] = df["Owns_House"].map({"Yes": 1, "No": 0})
df["Past_Due_Loan"] = df["Past_Due_Loan"].map({"Yes": 1, "No": 0})
df["Approved"] = df["Approved"].map({"Yes": 1, "No": 0})
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

employment_map = {
    "Working": 0,
    "Private": 1,
    "Government": 2,
    "Business": 3,
    "Student": 4,
    "Unemployed": 5
}

df["Employment_Type"] = df["Employment_Type"].map(employment_map)

credit_map = {
    "Bad": 0,
    "Average": 1,
    "Good": 2
}

df["Credit_History"] = df["Credit_History"].map(credit_map)

# Features & Target
X = df.drop("Approved", axis=1)
y = df["Approved"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy : {accuracy*100:.2f}%")

# Save Model
joblib.dump(model, "saved_models/model.pkl")

print("Model Saved Successfully!")