
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Sample dataset
data = {
    'Age': [25, 35, 28, 45, 32, 27, 40, 30, 50, 29],
    'Income': [30000, 60000, 35000, 80000, 50000, 25000, 70000, 40000, 90000, 32000],
    'CreditScore': [650, 750, 680, 800, 720, 600, 780, 690, 820, 640],
    'LoanAmount': [100000, 150000, 120000, 200000, 130000, 90000, 180000, 110000, 250000, 100000],
    'EmploymentStatus': [1, 1, 0, 1, 1, 0, 1, 1, 1, 0],
    'LoanStatus': [0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
}

# Create DataFrame
df = pd.DataFrame(data)

# Features and Target
X = df[['Age', 'Income', 'CreditScore', 'LoanAmount', 'EmploymentStatus']]
y = df['LoanStatus']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Test model
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Predict new customer
print("\nEnter Customer Details:")

age = int(input("Age: "))
income = int(input("Income: "))
credit_score = int(input("Credit Score: "))
loan_amount = int(input("Loan Amount: "))
employment_status = int(input("Employment Status (1=Employed, 0=Unemployed): "))

new_customer = [[age, income, credit_score, loan_amount, employment_status]]

prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("\nLoan Approved ✅")
else:
    print("\nLoan Rejected ❌")