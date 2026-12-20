"""model_parts.py - helper used inside the saved Logistic Regression model of the Lending Early Warning dashboard."""
import numpy as np


def log1p_columns(X, idx):
    """log(1 + x) for the heavy-tailed columns `idx` (negative values clipped to 0); other columns unchanged."""
    X = np.array(X, dtype=float, copy=True)
    X[:, idx] = np.log1p(np.clip(X[:, idx], 0, None))
    return X
