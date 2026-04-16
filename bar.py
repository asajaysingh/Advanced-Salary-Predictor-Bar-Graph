import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data.csv")

# Create target column
df["high_salary"] = df["salary"].apply(lambda x: 1 if x >= 50000 else 0)

# Features and target
X = df[["age", "experience"]]
y = df["high_salary"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# User Input
age = int(input("Enter Age: "))
exp = int(input("Enter Experience: "))

# Prediction
pred = model.predict([[age, exp]])[0]
proba = model.predict_proba([[age, exp]])[0]

result = "High Salary 💰" if pred == 1 else "Low Salary"

print("Prediction:", result)
print("Confidence:", round(max(proba) * 100, 2), "%")

# Bar Graph
labels = ["Low Salary", "High Salary"]
values = [proba[0] * 100, proba[1] * 100]

plt.figure(figsize=(8,5))
bars = plt.bar(labels, values)
plt.title("Salary Prediction Probability")
plt.ylabel("Confidence %")
plt.ylim(0, 100)

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 1,
             f"{height:.1f}%", ha='center')

plt.savefig("output_graph.png")
plt.show()