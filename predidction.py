from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

data = {
    "name": ["elvis", "john", "sarah", "mike", "emma", "david", "lisa", "alex", "olivia", "ryan"],
    "age": [20, 30, 25, 35, 28, 32, 27, 29, 31, 26],
    "salary": [12000, 50000, 35000, 60000, 42000, 55000, 38000, 45000, 52000, 33000],
    "city": ["new york", "los angeles", "chicago", "houston", "phoenix",
             "philadelphia", "san antonio", "san diego", "dallas", "san jose"]
}



df = pd.DataFrame(data)

# Encode city to numerical values
le = LabelEncoder()
df['city_encoded'] = le.fit_transform(df['city'])

# Create features and target
X = df[['age', 'city_encoded']]  # Multiple features
y = (df['salary'] > 40000).astype(int)  # Binary classification target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("Model with multiple features trained!")
print(f"Test accuracy: {model.score(X_test, y_test):.2f}")

# ============================================================================
# MAKE PREDICTIONS
# ============================================================================

# 1. Predict on test set
y_pred = model.predict(X_test)
print("\n1. Predictions on Test Set:")
print(f"Actual values:    {y_test.values}")
print(f"Predicted values: {y_pred}")
print(f"Predictions match: {list(y_test.values == y_pred)}")

# 2. Predict probabilities (confidence scores)
y_pred_proba = model.predict_proba(X_test)
print("\n2. Prediction Probabilities:")
print("Format: [Probability of Class 0 (low salary), Probability of Class 1 (high salary)]")
for i, (actual, pred, proba) in enumerate(zip(y_test, y_pred, y_pred_proba)):
    print(f"Sample {i}: Actual={actual}, Predicted={pred}, Probabilities=[{proba[0]:.3f}, {proba[1]:.3f}]")


