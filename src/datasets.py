"""
Generatory zbiorów danych (rozkład Laplace'a oraz funkcje pomocnicze)
i narzędzie standaryzacji wejść.
Autorzy: Igor Mencfel, Aleksandra Łuciuk
"""

from __future__ import annotations

import numpy as np


def laplace_pdf(x: np.ndarray, mu: float = 0.0, b: float = 1.0) -> np.ndarray:
    """Funkcja gęstości rozkładu Laplace'a: f(x) = (1 / 2b) * exp(-|x - mu| / b)."""
    if b <= 0.0:
        raise ValueError("Parametr skali b musi być dodatni.")
    x_arr = np.asarray(x, dtype=np.float64)
    return (1.0 / (2.0 * b)) * np.exp(-np.abs(x_arr - mu) / b)


def generate_laplace_dataset(
    n_train: int = 200,
    n_test: int = 1000,
    x_min: float = -8.0,
    x_max: float = 8.0,
    mu: float = 0.0,
    b: float = 1.0,
    sampling: str = "grid",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Tworzy zbiór uczący oraz gęsty zbiór testowy dla funkcji rozkładu Laplace'a.

    Parametry:
        sampling: 'grid' (równomierna siatka punktów) lub 'random' (losowanie jednostajne).
    Zwraca:
        (X_train, y_train, X_test, y_test) — wszystkie w kształcie (N, 1).
    """
    if sampling == "grid":
        x_train = np.linspace(x_min, x_max, n_train).reshape(-1, 1)
    elif sampling == "random":
        rng = np.random.default_rng(seed)
        x_train = np.sort(rng.uniform(x_min, x_max, size=n_train)).reshape(-1, 1)
    else:
        raise ValueError("Parametr sampling musi mieć wartość 'grid' lub 'random'.")

    x_test = np.linspace(x_min, x_max, n_test).reshape(-1, 1)

    y_train = laplace_pdf(x_train, mu=mu, b=b)
    y_test = laplace_pdf(x_test, mu=mu, b=b)
    return x_train, y_train, x_test, y_test


def generate_sine_dataset(
    n_train: int = 200,
    n_test: int = 1000,
    x_min: float = -np.pi,
    x_max: float = np.pi,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pomocniczy zbiór f(x) = sin(x) do weryfikacji uniwersalności sieci."""
    x_train = np.linspace(x_min, x_max, n_train).reshape(-1, 1)
    x_test = np.linspace(x_min, x_max, n_test).reshape(-1, 1)
    return x_train, np.sin(x_train), x_test, np.sin(x_test)


class StandardScaler:
    """Standaryzacja cech do średniej 0 i odchylenia standardowego 1 (Z-score)."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> StandardScaler:
        X_arr = np.asarray(X, dtype=np.float64)
        self.mean_ = np.mean(X_arr, axis=0, keepdims=True)
        self.std_ = np.std(X_arr, axis=0, keepdims=True)
        # Zabezpieczenie przed dzieleniem przez zero dla stałych cech
        self.std_ = np.where(self.std_ == 0.0, 1.0, self.std_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Najpierw wywołaj metodę fit().")
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)