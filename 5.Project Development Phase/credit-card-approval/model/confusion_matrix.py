import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load Dataset
df = pd.read_csv("dataset/credit_card_approval_dataset_.csv")

# Encoding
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

credit_map = {
    "Bad": 0,
    "Average": 1,
    "Good": 2
}

df["Employment_Type"] = df["Employment_Type"].map(employment_map)
df["Credit_History"] = df["Credit_History"].map(credit_map)

# Features and Target
X = df.drop("Approved", axis=1)
y = df["Approved"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Display
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Rejected", "Approved"]
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig("static/confusion_matrix.png")

plt.show()

print("Confusion Matrix saved successfully!")