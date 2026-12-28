"""
Uniwersalna implementacja perceptronu dwuwarstwowego (MLP) do zadań regresji.
Obsługuje konfigurację bazową (sigmoid + GD) oraz modyfikacje optymalizacyjne.
Autorzy: Igor Mencfel, Aleksandra Łuciuk
"""

from __future__ import annotations

import numpy as np

from src.activations import Activation, get_activation
from src.metrics import mae, mse
from src.optimizers import Optimizer, get_optimizer


class TwoLayerMLP:
    """
    Perceptron dwuwarstwowy: jedna warstwa ukryta + jedna warstwa wyjściowa.

    Architektura:
        X (N, input_dim)
          -> [W1, b1] -> hidden_activation -> A1 (N, hidden_size)
          -> [W2, b2] -> output_activation -> Y_hat (N, output_dim)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_size: int,
        output_dim: int = 1,
        hidden_activation: str = "sigmoid",
        output_activation: str = "linear",
        optimizer: str = "gd",
        optimizer_kwargs: dict | None = None,
        init_method: str = "uniform",
        seed: int | None = None,
    ) -> None:
        if input_dim <= 0 or hidden_size <= 0 or output_dim <= 0:
            raise ValueError("Wymiary warstw muszą być dodatnimi liczbami całkowitymi.")

        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.output_dim = output_dim
        self.init_method = init_method.lower().strip()
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.hidden_act: Activation = get_activation(hidden_activation)
        self.output_act: Activation = get_activation(output_activation)
        self.optimizer: Optimizer = get_optimizer(optimizer, **(optimizer_kwargs or {}))

        self.params: dict[str, np.ndarray] = self._init_weights()
        self._cache: dict[str, np.ndarray] = {}
        self.history: dict[str, list[float]] = {
            "train_mse": [],
            "val_mse": [],
            "lr": [],
        }

    def _init_weights(self) -> dict[str, np.ndarray]:
        """Inicjalizuje macierze wag oraz wektory biasów wybraną metodą."""
        w1 = self._sample_matrix(self.input_dim, self.hidden_size)
        b1 = np.zeros((1, self.hidden_size), dtype=np.float64)
        w2 = self._sample_matrix(self.hidden_size, self.output_dim)
        b2 = np.zeros((1, self.output_dim), dtype=np.float64)
        return {"W1": w1, "b1": b1, "W2": w2, "b2": b2}

    def _sample_matrix(self, fan_in: int, fan_out: int) -> np.ndarray:
        """Losuje pojedynczą macierz wag o kształcie (fan_in, fan_out)."""
        if self.init_method == "uniform":
            return self.rng.uniform(-1.0, 1.0, size=(fan_in, fan_out))
        if self.init_method == "normal":
            return self.rng.normal(0.0, 1.0, size=(fan_in, fan_out))
        if self.init_method == "xavier":
            # Inicjalizacja Glorota (Xavier) — zalecana dla sigmoid i tanh
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            return self.rng.uniform(-limit, limit, size=(fan_in, fan_out))
        if self.init_method == "he":
            # Inicjalizacja He (Kaiming) — zalecana dla ReLU i LeakyReLU
            std = np.sqrt(2.0 / fan_in)
            return self.rng.normal(0.0, std, size=(fan_in, fan_out))

        raise ValueError(
            f"Nieznana metoda inicjalizacji '{self.init_method}'. "
            "Dostępne: uniform, normal, xavier, he."
        )

    @staticmethod
    def _ensure_2d(arr: np.ndarray) -> np.ndarray:
        """Zapewnia kształt dwuwymiarowy (N, D), nawet gdy podano wektor 1D."""
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim == 1:
            return arr.reshape(-1, 1)
        return arr

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Wykonuje propagację w przód i zapamiętuje wartości pośrednie dla backprop."""
        X_2d = self._ensure_2d(X)

        Z1 = X_2d @ self.params["W1"] + self.params["b1"]
        A1 = self.hidden_act.forward(Z1)

        Z2 = A1 @ self.params["W2"] + self.params["b2"]
        Y_hat = self.output_act.forward(Z2)

        self._cache = {"X": X_2d, "Z1": Z1, "A1": A1, "Z2": Z2, "Y_hat": Y_hat}
        return Y_hat

    def backward(self, y_true: np.ndarray) -> dict[str, np.ndarray]:
        """Oblicza gradienty straty MSE względem W1, b1, W2, b2 (propagacja wsteczna)."""
        y_2d = self._ensure_2d(y_true)
        X = self._cache["X"]
        Z1 = self._cache["Z1"]
        A1 = self._cache["A1"]
        Z2 = self._cache["Z2"]
        Y_hat = self._cache["Y_hat"]

        # Pochodna MSE = mean((Y_hat - y)^2) po Y_hat
        num_elements = y_2d.size
        dL_dYhat = (2.0 / num_elements) * (Y_hat - y_2d)

        # Warstwa wyjściowa
        delta2 = dL_dYhat * self.output_act.derivative(Z2)
        dW2 = A1.T @ delta2
        db2 = np.sum(delta2, axis=0, keepdims=True)

        # Warstwa ukryta
        dL_dA1 = delta2 @ self.params["W2"].T
        delta1 = dL_dA1 * self.hidden_act.derivative(Z1)
        dW1 = X.T @ delta1
        db1 = np.sum(delta1, axis=0, keepdims=True)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    @staticmethod
    def _compute_lr(
        base_lr: float,
        epoch: int,
        total_epochs: int,
        schedule: str,
        min_lr_ratio: float = 0.01,
    ) -> float:
        """Wyznacza współczynnik uczenia dla bieżącej epoki."""
        if schedule == "constant":
            return base_lr
        if schedule == "cosine":
            min_lr = base_lr * min_lr_ratio
            progress = epoch / max(total_epochs - 1, 1)
            return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + np.cos(np.pi * progress))
        if schedule == "step":
            step_size = max(total_epochs // 4, 1)
            factor = 0.5 ** (epoch // step_size)
            return max(base_lr * factor, base_lr * min_lr_ratio)

        raise ValueError(
            f"Nieznany harmonogram LR '{schedule}'. Dostępne: constant, cosine, step."
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 2000,
        lr: float = 0.1,
        batch_size: int | None = None,
        lr_schedule: str = "constant",
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        log_every: int = 1,
    ) -> dict[str, list[float]]:
        """
        Uczy sieć metodą gradientową przez zadaną liczbę epok.

        Parametry:
            batch_size: None oznacza pełny Batch Gradient Descent (cały zbiór naraz);
                        wartość całkowita (np. 32 lub 1) włącza mini-batch / SGD.
            lr_schedule: 'constant' (baza), 'cosine' lub 'step'.
        """
        X_tr = self._ensure_2d(X_train)
        y_tr = self._ensure_2d(y_train)
        n_samples = X_tr.shape[0]

        if X_tr.shape[1] != self.input_dim or y_tr.shape[1] != self.output_dim:
            raise ValueError("Wymiary danych wejściowych/wyjściowych nie zgadzają się z siecią.")

        has_val = X_val is not None and y_val is not None
        X_v = self._ensure_2d(X_val) if has_val else None
        y_v = self._ensure_2d(y_val) if has_val else None

        self.optimizer.reset()
        self.history = {"train_mse": [], "val_mse": [], "lr": []}

        effective_batch = n_samples if (batch_size is None or batch_size >= n_samples) else batch_size

        for epoch in range(epochs):
            current_lr = self._compute_lr(lr, epoch, epochs, lr_schedule)

            if effective_batch == n_samples:
                self.forward(X_tr)
                grads = self.backward(y_tr)
                self.optimizer.step(self.params, grads, current_lr)
                if not all(np.isfinite(p).all() for p in self.params.values()):
                    self.diverged = True
                    break
            else:
                indices = self.rng.permutation(n_samples)
                for start in range(0, n_samples, effective_batch):
                    batch_idx = indices[start : start + effective_batch]
                    self.forward(X_tr[batch_idx])
                    grads = self.backward(y_tr[batch_idx])
                    self.optimizer.step(self.params, grads, current_lr)
                    if not all(np.isfinite(p).all() for p in self.params.values()):
                        self.diverged = True
                        break

            if epoch % log_every == 0 or epoch == epochs - 1:
                train_pred = self.predict(X_tr)
                self.history["train_mse"].append(mse(y_tr, train_pred))
                self.history["lr"].append(current_lr)
                if has_val and X_v is not None and y_v is not None:
                    val_pred = self.predict(X_v)
                    self.history["val_mse"].append(mse(y_v, val_pred))

        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Zwraca predykcję sieci bez nadpisywania stanu wewnętrznego treningu."""
        X_2d = self._ensure_2d(X)
        Z1 = X_2d @ self.params["W1"] + self.params["b1"]
        A1 = self.hidden_act.forward(Z1)
        Z2 = A1 @ self.params["W2"] + self.params["b2"]
        return self.output_act.forward(Z2)

    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
        """Oblicza MSE oraz MAE dla podanego zbioru danych."""
        y_2d = self._ensure_2d(y_true)
        y_pred = self.predict(X)
        return {
            "mse": mse(y_2d, y_pred),
            "mae": mae(y_2d, y_pred),
        }