import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
print("Loading dataset...")

df = pd.read_csv("dataset/credit_card_approval_dataset_.csv")

print("Dataset Loaded Successfully!")

print(df.head())
print("=" * 50)
print("First 5 Records")
print(df.head())

print("=" * 50)
print("Dataset Shape")
print(df.shape)

print("=" * 50)
print("Column Names")
print(df.columns)

print("=" * 50)
print("Dataset Information")
df.info()

print("=" * 50)
print("Missing Values")
print(df.isnull().sum())

print("=" * 50)
print("Statistical Summary")
print(df.describe())
print("\nRemoving Duplicate Records...")
df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)

# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Convert Yes/No columns into 1/0
df["Owns_Car"] = df["Owns_Car"].map({"Yes": 1, "No": 0})
df["Owns_House"] = df["Owns_House"].map({"Yes": 1, "No": 0})
df["Past_Due_Loan"] = df["Past_Due_Loan"].map({"Yes": 1, "No": 0})
df["Approved"] = df["Approved"].map({"Yes": 1, "No": 0})

# Convert Gender
df["Gender"] = df["Gender"].map({"Male": 1, "Female": 0})

# Convert Employment Type
employment_map = {
    "Working": 0,
    "Private": 1,
    "Government": 2,
    "Business": 3,
    "Student": 4,
    "Unemployed": 5
}

df["Employment_Type"] = df["Employment_Type"].map(employment_map)

# Convert Credit History
credit_map = {
    "Bad": 0,
    "Average": 1,
    "Good": 2
}

df["Credit_History"] = df["Credit_History"].map(credit_map)

print("\nPreprocessed Dataset:")
print(df.head())
# Features (Input)
X = df.drop("Approved", axis=1)

# Target (Output)
y = df["Approved"]

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)
# Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
# Create Model
model = LogisticRegression(max_iter=1000)

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Logistic Regression Accuracy:", accuracy)