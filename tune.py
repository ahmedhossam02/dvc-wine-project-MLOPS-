import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import mlflow
import dagshub

# 1. Connect to your DagsHub repository (Replace with your actual username/repo name)
dagshub.init(repo_owner='ahmedhossam02', repo_name='dvc-wine-project', mlflow=True)

# 2. Load the preprocessed data
train_df = pd.read_csv('data/train.csv')
test_df = pd.read_csv('data/test.csv')

X_train, y_train = train_df.drop('quality', axis=1), train_df['quality']
X_test, y_test = test_df.drop('quality', axis=1), test_df['quality']

# 3. Define hyperparameters to test (Testing 'C' and 'max_iter')
hyperparameters = [
    {"C": 0.01, "max_iter": 100},
    {"C": 1.0, "max_iter": 200},
    {"C": 10.0, "max_iter": 500}
]

# 4. Start MLflow Nested Runs
with mlflow.start_run(run_name="Logistic_Regression_Tuning"):
    
    for params in hyperparameters:
        # Start a nested run for each set of parameters
        with mlflow.start_run(nested=True):
            print(f"Training with params: {params}")
            
            # Log the parameters
            mlflow.log_params(params)
            
            # Train the model (Different from train.py's Random Forest)
            model = LogisticRegression(**params, random_state=42)
            model.fit(X_train, y_train)
            
            # Predict and calculate metrics
            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Log metrics and the model itself
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("f1_score", f1)
            mlflow.sklearn.log_model(model, "model")