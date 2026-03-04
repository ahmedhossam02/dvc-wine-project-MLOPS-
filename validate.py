import pandas as pd
import joblib
import json
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, ConfusionMatrixDisplay

# Load model and test data
model = joblib.load('models/model.joblib')
test_df = pd.read_csv('data/test.csv')

X_test = test_df.drop('quality', axis=1)
y_test = test_df['quality']

# Predictions
y_pred = model.predict(X_test)

# Calculate metrics
metrics = {
    'accuracy': accuracy_score(y_test, y_pred),
    'f1_score': f1_score(y_test, y_pred)
}

with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=4)

# Plot confusion matrix
disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig('plots/confusion_matrix.png')