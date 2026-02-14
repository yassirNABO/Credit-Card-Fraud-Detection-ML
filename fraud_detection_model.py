import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Scaling Up: Generate 100,000 transactions
print("Generating large-scale transaction data (100,000 rows)...")
n_samples = 100000

data = {
    'Transaction_ID': range(n_samples),
    'Amount': np.random.uniform(1, 5000, n_samples),
    'Hour_of_Day': np.random.randint(0, 24, n_samples),
    'Distance_from_Home': np.random.uniform(0, 1000, n_samples),
    'Is_Fraud': 0  # Default to legitimate
}

df = pd.DataFrame(data)

# 2. Injecting Fraud Patterns (The "Big Data" Logic)
# Let's say high amount + long distance + late night = likely fraud
fraud_condition = (df['Amount'] > 3000) & (df['Distance_from_Home'] > 500) & (df['Hour_of_Day'].isin([2, 3, 4]))
df.loc[fraud_condition, 'Is_Fraud'] = 1

print(f"Total Fraud cases detected in data: {df['Is_Fraud'].sum()}")

# 3. Machine Learning Pipeline
X = df[['Amount', 'Hour_of_Day', 'Distance_from_Home']]
y = df['Is_Fraud']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Using Random Forest (Standard for Fraud Detection)
print("Training the Fraud Detection Model...")
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 4. Evaluation
y_pred = model.predict(X_test)
print("\n--- Model Performance Report ---")
print(classification_report(y_test, y_pred))
