"""CPU regressors with fold-local scaling for spectra and both targets."""

import numpy as np
import torch
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn

from .spectra import validate

MODELS = ("mean", "ridge", "forest", "mlp", "cnn")
SEED = 421
EPOCHS = 50


def network(name):
    if name == "mlp":
        return nn.Sequential(nn.Linear(51, 48), nn.SiLU(), nn.Linear(48, 16),
                             nn.SiLU(), nn.Linear(16, 2))
    if name == "cnn":
        return nn.Sequential(
            nn.Unflatten(1, (1, 51)), nn.Conv1d(1, 8, 5, padding=2), nn.SiLU(),
            nn.Conv1d(8, 12, 3, padding=1), nn.SiLU(), nn.AvgPool1d(3),
            nn.Flatten(), nn.Linear(12 * 17, 24), nn.SiLU(), nn.Linear(24, 2),
        )
    raise ValueError(name)


def fit_neural(name, x, y):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    model = network(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    x, y = (torch.tensor(v, dtype=torch.float32) for v in (x, y))
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(x)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
    return model.eval()


class Regressor:
    def __init__(self, name):
        if name not in MODELS:
            raise ValueError(f"Unknown model {name}")
        self.name = name

    def fit(self, x, y):
        validate(x)
        if y.shape != (len(x), 2) or not np.isfinite(y).all():
            raise ValueError("Expected two finite targets per spectrum")
        self.inputs, self.outputs = StandardScaler(), StandardScaler()
        z = self.inputs.fit_transform(x)
        target = self.outputs.fit_transform(y)
        if self.name in ("mlp", "cnn"):
            self.fit_model = fit_neural(self.name, z, target)
        else:
            estimator = {
                "mean": DummyRegressor(strategy="mean"),
                "ridge": Ridge(alpha=10, solver="svd"),
                "forest": RandomForestRegressor(
                    n_estimators=120, min_samples_leaf=3, max_features=0.6,
                    n_jobs=1, random_state=SEED,
                ),
            }[self.name]
            self.fit_model = estimator.fit(z, target)
        return self

    def predict(self, x):
        validate(x)
        z = self.inputs.transform(x)
        if self.name in ("mlp", "cnn"):
            with torch.no_grad():
                values = self.fit_model(torch.tensor(z, dtype=torch.float32)).numpy()
        else:
            values = self.fit_model.predict(z)
        result = self.outputs.inverse_transform(values.astype(float))
        if not np.isfinite(result).all():
            raise ValueError("Non-finite predictions")
        return result

    def coefficients(self):
        """Ridge model converted to raw input intensities and kelvin."""
        if self.name != "ridge":
            raise ValueError("Only ridge has a linear export")
        w = self.fit_model.coef_ * self.outputs.scale_[:, None] / self.inputs.scale_
        b = self.outputs.inverse_transform(self.fit_model.intercept_[None, :])[0]
        return w, b - w @ self.inputs.mean_


def out_of_fold(name, x, y, splits):
    """Predict every training row once, with fold-local feature and target scales."""
    prediction = np.full(y.shape, np.nan)
    for fit, valid in splits:
        model = Regressor(name).fit(x[fit], y[fit])
        prediction[valid] = model.predict(x[valid])
    return prediction
