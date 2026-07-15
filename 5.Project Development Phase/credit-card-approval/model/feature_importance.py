import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load Dataset
df = pd.read_csv("dataset/credit_card_approval_dataset_.csv")

# Encoding
df["Owns_Car"] = df["Owns_Car"].map({"Yes":1,"No":0})
df["Owns_House"] = df["Owns_House"].map({"Yes":1,"No":0})
df["Past_Due_Loan"] = df["Past_Due_Loan"].map({"Yes":1,"No":0})
df["Approved"] = df["Approved"].map({"Yes":1,"No":0})
df["Gender"] = df["Gender"].map({"Male":1,"Female":0})

employment_map = {
    "Working":0,
    "Private":1,
    "Government":2,
    "Business":3,
    "Student":4,
    "Unemployed":5
}

credit_map = {
    "Bad":0,
    "Average":1,
    "Good":2
}

df["Employment_Type"] = df["Employment_Type"].map(employment_map)
df["Credit_History"] = df["Credit_History"].map(credit_map)

# Features & Target
X = df.drop("Approved", axis=1)
y = df["Approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Feature Importance
importance = model.feature_importances_

plt.figure(figsize=(10,5))
plt.bar(X.columns, importance)
plt.xticks(rotation=45)
plt.title("Feature Importance")
plt.tight_layout()

plt.savefig("static/feature_importance.png")
plt.show()

print("Feature Importance Graph Saved Successfully!")
