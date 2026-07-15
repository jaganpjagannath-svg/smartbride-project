import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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

X = df.drop("Approved", axis=1)
y = df["Approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42)
}

best_accuracy = 0
best_model = None

print("="*50)

for name, model in models.items():

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    print(f"{name} Accuracy : {accuracy*100:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model

print("="*50)
print("Best Accuracy :", best_accuracy*100)

joblib.dump(best_model, "saved_models/best_model.pkl")

print("Best Model Saved Successfully!")
