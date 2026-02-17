import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

# 1. Load Data
data = pd.read_csv('naruto_hand_data.csv')

# Separating features (coordinates) and target (labels)
X = data.iloc[:, 1:].values # All columns except the first
y = data.iloc[:, 0].values  # The first column (label)

# 2. Split Data (Train on 80%, Test on 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train Model
# RandomForest is robust and works well with noisy sensor data
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# 4. Evaluate
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# 5. Save the brain
with open('jutsu_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved as jutsu_model.pkl")