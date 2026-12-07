"""
connectors/ridge_connector.py
-----------------------------
Plugin Baseline Linear do Microkernel (Camada `connectors/`): RidgeRegressor.

Resolve a regressão Ridge em forma fechada por equações normais acumuladas
em blocos (`chunk_size = 100_000`), evitando a cópia interna em `float64`
(~10,3 GB em 20 sujeitos) do `sklearn.linear_model.Ridge`.
"""
from __future__ import annotations

import numpy as np


class RidgeRegressor:
    """Baseline linear (Ridge) implementando `AdaptableRegressorPort` com baixa RAM."""

    def __init__(self, alpha: float = 10.0, chunk_size: int = 100_000) -> None:
        self.alpha = alpha
        self.chunk_size = chunk_size
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None

    @property
    def name(self) -> str:
        return f"RidgeBaseline(alpha={self.alpha})"

    def _fit_chunked(self, x: np.ndarray, y: np.ndarray) -> None:
        n_rows, n_feat = x.shape
        n_out = y.shape[1]
        sum_x = np.zeros(n_feat, dtype=np.float64)
        sum_y = np.zeros(n_out, dtype=np.float64)
        for s in range(0, n_rows, self.chunk_size):
            sum_x += x[s : s + self.chunk_size].astype(np.float64, copy=False).sum(axis=0)
            sum_y += y[s : s + self.chunk_size].astype(np.float64, copy=False).sum(axis=0)
        x_mean = sum_x / n_rows
        y_mean = sum_y / n_rows

        xtx = np.zeros((n_feat, n_feat), dtype=np.float64)
        xty = np.zeros((n_feat, n_out), dtype=np.float64)
        for s in range(0, n_rows, self.chunk_size):
            xb = x[s : s + self.chunk_size].astype(np.float64, copy=False) - x_mean
            yb = y[s : s + self.chunk_size].astype(np.float64, copy=False) - y_mean
            xtx += xb.T @ xb
            xty += xb.T @ yb

        xtx.flat[:: n_feat + 1] += self.alpha
        w = np.linalg.solve(xtx, xty)
        self.coef_ = w.astype(np.float32)
        self.intercept_ = (y_mean - x_mean @ w).astype(np.float32)

    def fit_backbone(self, x_train: np.ndarray, y_train: np.ndarray) -> None:
        self._fit_chunked(x_train, y_train)

    def predict(self, x_eval: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("RidgeRegressor must be fitted before predict().")
        return (x_eval @ self.coef_ + self.intercept_).astype(np.float32, copy=False)

    def adapt_head(self, x_calib: np.ndarray, y_calib: np.ndarray) -> None:
        self._fit_chunked(x_calib, y_calib)
