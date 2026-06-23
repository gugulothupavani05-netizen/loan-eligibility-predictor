
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Sample Dataset
data = {
    "Age": [22, 25, 28, 30, 35, 40, 45, 50, 27, 32],
    "Income": [25000, 30000, 40000, 45000, 60000, 70000, 80000, 90000, 28000, 50000],
    "CreditScore": [600, 650, 700, 720, 750, 780, 800, 820, 620, 710],
    "LoanAmount": [80000, 100000, 120000, 130000, 150000, 180000, 200000, 250000, 90000, 140000],
    "LoanStatus": [0, 0, 1, 1, 1, 1, 1, 1, 0, 1]
}

# Create DataFrame
df = pd.DataFrame(data)

# Features and Target
X = df[["Age", "Income", "CreditScore", "LoanAmount"]]
y = df["LoanStatus"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy*100:.2f}%")

# User Input
print("\n=== Loan Eligibility Predictor ===")

age = int(input("Enter Age: "))
income = float(input("Enter Income: "))
credit_score = int(input("Enter Credit Score: "))
loan_amount = float(input("Enter Loan Amount: "))

# Prediction
new_customer = [[age, income, credit_score, loan_amount]]
prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("\n✅ Loan Approved")
else:
    print("\n❌ Loan Rejected")