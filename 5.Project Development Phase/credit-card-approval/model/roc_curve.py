import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc

# Load Dataset
df = pd.read_csv("dataset/credit_card_approval_dataset_.csv")

# Encoding
df["Owns_Car"] = df["Owns_Car"].map({"Yes":1,"No":0})
df["Owns_House"] = df["Owns_House"].map({"Yes":1,"No":0})
df["Past_Due_Loan"] = df["Past_Due_Loan"].map({"Yes":1,"No":0})
df["Approved"] = df["Approved"].map({"Yes":1,"No":0})
df["Gender"] = df["Gender"].map({"Male":1,"Female":0})

employment = {
    "Working":0,
    "Private":1,
    "Government":2,
    "Business":3,
    "Student":4,
    "Unemployed":5
}

credit = {
    "Bad":0,
    "Average":1,
    "Good":2
}

df["Employment_Type"] = df["Employment_Type"].map(employment)
df["Credit_History"] = df["Credit_History"].map(credit)

X = df.drop("Approved", axis=1)
y = df["Approved"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_prob = model.predict_proba(X_test)[:,1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1],[0,1],'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.savefig("static/roc_curve.png")
plt.show()

print("ROC Curve Saved Successfully!")