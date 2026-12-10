"""PyTorch implementation of the churn ANN and its training-only search."""

from typing import Self

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.utils.validation import check_is_fitted


class PyTorchANNClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        epochs: int = 100,
        batch_size: int = 32,
        random_state: int = 0,
        hidden_sizes: tuple[int, ...] = (6, 6),
        learning_rate: float = 0.001,
        dropout: float = 0.0,
        weight_decay: float = 0.0,
    ):
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.hidden_sizes = hidden_sizes
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.weight_decay = weight_decay

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        import torch
        from torch import nn

        features = torch.as_tensor(np.asarray(X, dtype=np.float32))
        labels = torch.as_tensor(np.asarray(y, dtype=np.float32))
        shuffle = torch.Generator().manual_seed(self.random_state)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.random_state)
            layers = []
            in_features = features.shape[1]
            for width in self.hidden_sizes:
                layers.extend([nn.Linear(in_features, width), nn.ReLU()])
                if self.dropout:
                    layers.append(nn.Dropout(self.dropout))
                in_features = width
            layers.append(nn.Linear(in_features, 1))
            model = nn.Sequential(*layers)
            for layer in model:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

            optimizer = torch.optim.Adam(
                model.parameters(), lr=self.learning_rate, eps=1e-7,
                weight_decay=self.weight_decay,
            )
            criterion = nn.BCEWithLogitsLoss()
            training_loss = []
            for _ in range(self.epochs):
                epoch_loss = 0.0
                for batch in torch.randperm(len(features), generator=shuffle).split(self.batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(features[batch]).squeeze(1), labels[batch])
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item() * len(batch)
                training_loss.append(epoch_loss / len(features))

        self.model_ = model.eval()
        self.classes_ = np.array([0, 1])
        self.training_loss_ = training_loss
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import torch

        check_is_fitted(self, "model_")
        features = torch.as_tensor(np.asarray(X, dtype=np.float32))
        with torch.inference_mode():
            positive = self.model_(features).squeeze(1).sigmoid().numpy()
        return np.column_stack((1 - positive, positive))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


class PyTorchANNEnsemble(ClassifierMixin, BaseEstimator):
    """Average predictions from a fixed set of independently initialized ANNs."""

    def __init__(self, size: int = 5, random_state: int = 0):
        self.size = size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        if self.size < 1:
            raise ValueError("The ensemble must have at least one member.")
        self.members_ = [
            PyTorchANNClassifier(random_state=self.random_state + offset).fit(X, y)
            for offset in range(self.size)
        ]
        self.classes_ = self.members_[0].classes_
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        check_is_fitted(self, "members_")
        return np.mean([member.predict_proba(X) for member in self.members_], axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def make_pytorch_search(pipeline, seed: int) -> GridSearchCV:
    # Each entry is one configuration, with the original port as the first candidate.
    candidates = [
        {},
        {"hidden_sizes": (16, 8), "batch_size": 64, "learning_rate": 0.002},
        {"hidden_sizes": (32, 16), "batch_size": 64, "dropout": 0.05, "weight_decay": 0.0001},
        {"hidden_sizes": (48, 24, 12), "batch_size": 128, "epochs": 120,
         "learning_rate": 0.002, "dropout": 0.10, "weight_decay": 0.0001},
        {"hidden_sizes": (64, 32), "batch_size": 64, "learning_rate": 0.0015,
         "dropout": 0.15, "weight_decay": 0.0001},
    ]
    grid = [
        {f"classifier__{name}": [value] for name, value in candidate.items()}
        for candidate in candidates
    ]
    return GridSearchCV(
        pipeline, grid, scoring="average_precision",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=seed),
        error_score="raise",
    )
