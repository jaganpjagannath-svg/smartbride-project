from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("saved_models/model.pkl")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    Gender = int(request.form["Gender"])
    Income = float(request.form["Income"])
    Employment_Type = int(request.form["Employment_Type"])
    Family_Members = int(request.form["Family_Members"])
    Owns_Car = int(request.form["Owns_Car"])
    Owns_House = int(request.form["Owns_House"])
    Credit_History = int(request.form["Credit_History"])
    Past_Due_Loan = int(request.form["Past_Due_Loan"])

    # Applicant_ID కోసం dummy value
    Applicant_ID = 1

    features = np.array([[
        Applicant_ID,
        Gender,
        Income,
        Employment_Type,
        Family_Members,
        Owns_Car,
        Owns_House,
        Credit_History,
        Past_Due_Loan
    ]])

    prediction = model.predict(features)

    if prediction[0] == 1:
        result = "Credit Card Approved"
    else:
        result = "Credit Card Rejected"

    return render_template("index.html", prediction_text=result)


if __name__ == "__main__":
    app.run(debug=True)