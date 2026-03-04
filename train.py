import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load training data
train_df = pd.read_csv('data/train.csv')
X_train = train_df.drop('quality', axis=1)
y_train = train_df['quality']

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'models/model.joblib')