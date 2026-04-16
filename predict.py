import joblib

# Load model
model = joblib.load("model.pkl")

#user input
age = int(input("Enter age: "))
experience = int(input("Enter years of experience: "))

# Predict 
prediction = model.predict([[age, experience]])

# Output result
if prediction[0] == 1:
    print("The model predicts: High Salary (>= $50,000)")
else:    print("The model predicts: Low Salary (< $50,000)")