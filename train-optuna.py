import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

import torch
import torch.nn as nn

import mlflow
import mlflow.pytorch

import optuna

# -----------------------------
# MLflow
# -----------------------------

mlflow.set_tracking_uri(
    "http://localhost:5000"
)

mlflow.set_experiment(
    "FraudDetection_Optuna"
)

# -----------------------------
# Load Data
# -----------------------------

df = pd.read_csv(
    "fraud_transactions.csv"
)

# -----------------------------
# Encode Categories
# -----------------------------

merchant_encoder = LabelEncoder()
country_encoder = LabelEncoder()

df["merchant_category"] = merchant_encoder.fit_transform(
    df["merchant_category"]
)

df["country"] = country_encoder.fit_transform(
    df["country"]
)

# -----------------------------
# Features
# -----------------------------

X = df[
    [
        "amount",
        "merchant_category",
        "country",
        "hour",
        "is_international",
        "device_changed",
        "ip_risk_score",
        "customer_age_days",
        "num_transactions_24h"
    ]
]

y = df["is_fraud"]

# -----------------------------
# Scale
# -----------------------------

scaler = StandardScaler()

X = scaler.fit_transform(X)

# -----------------------------
# Train / Validation / Test
# -----------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42
)

# -----------------------------
# Convert To Tensor
# -----------------------------

X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_val_tensor = torch.tensor(
    X_val,
    dtype=torch.float32
)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train.values,
    dtype=torch.float32
).view(-1, 1)

y_val_tensor = torch.tensor(
    y_val.values,
    dtype=torch.float32
).view(-1, 1)

# -----------------------------
# Dynamic Model
# -----------------------------

class FraudNet(nn.Module):

    def __init__(
        self,
        hidden1,
        hidden2,
        dropout_rate
    ):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(9, hidden1),
            nn.ReLU(),

            nn.Dropout(dropout_rate),

            nn.Linear(hidden1, hidden2),
            nn.ReLU(),

            nn.Dropout(dropout_rate),

            nn.Linear(hidden2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

# -----------------------------
# Optuna Objective
# -----------------------------

def objective(trial):

    learning_rate = trial.suggest_float(
        "learning_rate",
        1e-5,
        1e-1,
        log=True
    )

    hidden1 = trial.suggest_int(
        "hidden1",
        16,
        128
    )

    hidden2 = trial.suggest_int(
        "hidden2",
        8,
        64
    )

    dropout_rate = trial.suggest_float(
        "dropout_rate",
        0.1,
        0.5
    )

    epochs = trial.suggest_int(
        "epochs",
        50,
        300
    )

    model = FraudNet(
        hidden1,
        hidden2,
        dropout_rate
    )

    criterion = nn.BCELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    with mlflow.start_run(
        nested=True
    ):

        mlflow.log_param(
            "learning_rate",
            learning_rate
        )

        mlflow.log_param(
            "hidden1",
            hidden1
        )

        mlflow.log_param(
            "hidden2",
            hidden2
        )

        mlflow.log_param(
            "dropout_rate",
            dropout_rate
        )

        mlflow.log_param(
            "epochs",
            epochs
        )

        for epoch in range(epochs):

            optimizer.zero_grad()

            outputs = model(
                X_train_tensor
            )

            loss = criterion(
                outputs,
                y_train_tensor
            )

            loss.backward()

            optimizer.step()

        with torch.no_grad():

            predictions = model(
                X_val_tensor
            )

            predictions = (
                predictions.numpy()
                > 0.5
            )

            f1 = f1_score(
                y_val,
                predictions
            )

            mlflow.log_metric(
                "validation_f1",
                f1
            )

    return f1

# -----------------------------
# Run Optuna
# -----------------------------

with mlflow.start_run(
    run_name="Optuna_Search"
):

    study = optuna.create_study(
        direction="maximize"
    )

    study.optimize(
        objective,
        n_trials=30
    )

# -----------------------------
# Best Parameters
# -----------------------------

best = study.best_params

print("\nBest Parameters")
print(best)

# -----------------------------
# Final Model
# -----------------------------

model = FraudNet(
    best["hidden1"],
    best["hidden2"],
    best["dropout_rate"]
)

criterion = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=best["learning_rate"]
)

# -----------------------------
# Retrain
# -----------------------------

combined_X = torch.tensor(
    pd.concat(
        [
            pd.DataFrame(X_train),
            pd.DataFrame(X_val)
        ]
    ).values,
    dtype=torch.float32
)

combined_y = torch.tensor(
    pd.concat(
        [
            y_train,
            y_val
        ]
    ).values,
    dtype=torch.float32
).view(-1,1)

for epoch in range(
    best["epochs"]
):

    optimizer.zero_grad()

    outputs = model(
        combined_X
    )

    loss = criterion(
        outputs,
        combined_y
    )

    loss.backward()

    optimizer.step()

# -----------------------------
# Test
# -----------------------------

with torch.no_grad():

    predictions = model(
        X_test_tensor
    )

    predictions = (
        predictions.numpy()
        > 0.5
    )

accuracy = accuracy_score(
    y_test,
    predictions
)

precision = precision_score(
    y_test,
    predictions
)

recall = recall_score(
    y_test,
    predictions
)

f1 = f1_score(
    y_test,
    predictions
)

# -----------------------------
# Final MLflow Run
# -----------------------------

with mlflow.start_run(
    run_name="Best_Model"
):

    mlflow.log_params(
        best
    )

    mlflow.log_metric(
        "accuracy",
        accuracy
    )

    mlflow.log_metric(
        "precision",
        precision
    )

    mlflow.log_metric(
        "recall",
        recall
    )

    mlflow.log_metric(
        "f1",
        f1
    )

    mlflow.pytorch.log_model(
        model,
        name="fraud_model_optuna"
    )

# -----------------------------
# Results
# -----------------------------

print("\nFinal Test Results")

print(
    "Accuracy:",
    accuracy
)

print(
    "Precision:",
    precision
)

print(
    "Recall:",
    recall
)

print(
    "F1:",
    f1
)