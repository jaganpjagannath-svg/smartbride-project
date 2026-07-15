import matplotlib.pyplot as plt

models = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "XGBoost"
]

accuracy = [
    94.5,
    91.0,
    97.0,
    98.0
]

plt.figure(figsize=(8,5))
plt.bar(models, accuracy)

plt.title("Model Accuracy Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")

for i, value in enumerate(accuracy):
    plt.text(i, value + 0.2, str(value) + "%", ha="center")

plt.ylim(0,100)

plt.savefig("static/accuracy_graph.png")

plt.show()