import pandas as pd

from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import torch
import torch.nn as nn

import mlflow
import mlflow.pytorch

# -------------------
# MLflow
# -------------------

mlflow.set_tracking_uri(
    "http://localhost:5000"
)

mlflow.set_experiment(
    "FraudDetection_CrossValidation"
)

# -------------------
# Load Data
# -------------------

df = pd.read_csv(
    "fraud_transactions.csv"
)

# -------------------
# Encode Categories
# -------------------

merchant_encoder = LabelEncoder()
country_encoder = LabelEncoder()

df["merchant_category"] = merchant_encoder.fit_transform(
    df["merchant_category"]
)

df["country"] = country_encoder.fit_transform(
    df["country"]
)

# -------------------
# Features
# -------------------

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

# -------------------
# Scale
# -------------------

scaler = StandardScaler()

X = scaler.fit_transform(X)

# -------------------
# Model
# -------------------

class FraudNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(9, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)

# -------------------
# 5 Fold CV
# -------------------

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

fold_accuracy = []
fold_precision = []
fold_recall = []
fold_f1 = []

# -------------------
# MLflow Run
# -------------------

with mlflow.start_run():

    fold_number = 1

    for train_index, test_index in kf.split(X):

        print(
            f"\n========== Fold {fold_number} =========="
        )

        # -------------------
        # Split
        # -------------------

        X_train = X[train_index]
        X_test = X[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        # -------------------
        # Tensor Conversion
        # -------------------

        X_train_tensor = torch.tensor(
            X_train,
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

        # -------------------
        # NEW MODEL EACH FOLD
        # -------------------

        model = FraudNet()

        criterion = nn.BCELoss()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.001
        )

        # -------------------
        # Training
        # -------------------

        for epoch in range(100):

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

        # -------------------
        # Evaluation
        # -------------------

        with torch.no_grad():

            predictions = model(
                X_test_tensor
            )

            predictions = (
                predictions.numpy() > 0.5
            )

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        print(
            f"Fold {fold_number} Accuracy: {accuracy:.4f}"
        )

        print(
            f"Fold {fold_number} Precision: {precision:.4f}"
        )

        print(
            f"Fold {fold_number} Recall: {recall:.4f}"
        )

        print(
            f"Fold {fold_number} F1: {f1:.4f}"
        )

        fold_accuracy.append(
            accuracy
        )

        fold_precision.append(
            precision
        )

        fold_recall.append(
            recall
        )

        fold_f1.append(
            f1
        )

        mlflow.log_metric(
            f"fold_{fold_number}_accuracy",
            accuracy
        )

        mlflow.log_metric(
            f"fold_{fold_number}_precision",
            precision
        )

        mlflow.log_metric(
            f"fold_{fold_number}_recall",
            recall
        )

        mlflow.log_metric(
            f"fold_{fold_number}_f1",
            f1
        )

        fold_number += 1

    # -------------------
    # Average Metrics
    # -------------------

    avg_accuracy = sum(
        fold_accuracy
    ) / len(fold_accuracy)

    avg_precision = sum(
        fold_precision
    ) / len(fold_precision)

    avg_recall = sum(
        fold_recall
    ) / len(fold_recall)

    avg_f1 = sum(
        fold_f1
    ) / len(fold_f1)

    print("\n==========================")
    print("Cross Validation Results")
    print("==========================")

    print(
        f"Average Accuracy: {avg_accuracy:.4f}"
    )

    print(
        f"Average Precision: {avg_precision:.4f}"
    )

    print(
        f"Average Recall: {avg_recall:.4f}"
    )

    print(
        f"Average F1: {avg_f1:.4f}"
    )

    mlflow.log_param(
        "learning_rate",
        0.001
    )

    mlflow.log_param(
        "epochs",
        100
    )

    mlflow.log_param(
        "folds",
        5
    )

    mlflow.log_metric(
        "avg_accuracy",
        avg_accuracy
    )

    mlflow.log_metric(
        "avg_precision",
        avg_precision
    )

    mlflow.log_metric(
        "avg_recall",
        avg_recall
    )

    mlflow.log_metric(
        "avg_f1",
        avg_f1
    )

    mlflow.pytorch.log_model(
        model,
        name="fraud_model_cv"
    )