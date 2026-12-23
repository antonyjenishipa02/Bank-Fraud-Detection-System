import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Generate sample transaction data
np.random.seed(42)

n = 5000

amount = np.random.randint(100, 100000, n)
transaction_type = np.random.randint(0, 4, n)
account_age = np.random.randint(0, 15, n)

# Sample fraud detection rules
fraud = (
    (amount > 80000) |
    ((amount > 40000) & (account_age < 2)) |
    ((transaction_type >= 2) & (amount > 25000) & (account_age < 1))
).astype(int)

# Prepare dataset
X = np.column_stack([
    amount,
    transaction_type,
    account_age
])

y = fraud

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

# Save model
joblib.dump(model, "fraud_model.pkl")

print("Machine Learning Model Trained Successfully!")
print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("Model saved as fraud_model.pkl")