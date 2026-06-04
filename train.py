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




mlflow.set_tracking_uri(
    "http://localhost:5000"
)

mlflow.set_experiment(
    "FraudDetection"
)

# -------------------
# Load Data
# -------------------

df = pd.read_csv("fraud_transactions.csv")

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
# Split
# -------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

X_train = torch.tensor(
    X_train,
    dtype=torch.float32
)

X_test = torch.tensor(
    X_test,
    dtype=torch.float32
)

y_train = torch.tensor(
    y_train.values,
    dtype=torch.float32
).view(-1,1)

# -------------------
# Model
# -------------------

class FraudNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(9,32),
            nn.ReLU(),

            nn.Linear(32,16),
            nn.ReLU(),

            nn.Linear(16,1),
            nn.Sigmoid()
        )

    def forward(self,x):
        return self.network(x)

model = FraudNet()

criterion = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# -------------------
# MLflow
# -------------------

mlflow.set_experiment(
    "FraudDetection"
)

with mlflow.start_run():

    for epoch in range(100):

        optimizer.zero_grad()

        outputs = model(X_train)

        loss = criterion(
            outputs,
            y_train
        )

        loss.backward()

        optimizer.step()

    predictions = model(X_test)

    predictions = (
        predictions.detach()
        .numpy()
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

    mlflow.log_param(
        "learning_rate",
        0.001
    )

    mlflow.log_param(
        "epochs",
        100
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
        name="fraud_model"
    )

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)