"""
Algorytmy optymalizacji gradientowej do aktualizacji wag sieci neuronowej.
Autorzy: Igor Mencfel, Aleksandra Łuciuk
"""

from abc import ABC, abstractmethod
import numpy as np


class Optimizer(ABC):
    """Bazowy interfejs optymalizatora aktualizującego słownik parametrów."""

    name: str

    @abstractmethod
    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        lr: float,
    ) -> None:
        """Wykonuje pojedynczy krok aktualizacji wag in-place."""

    def reset(self) -> None:
        """Czyści wewnętrzny stan optymalizatora (np. przed nowym treningiem)."""


class GradientDescent(Optimizer):
    """Klasyczna metoda spadku gradientu — wymagana w wersji podstawowej."""

    name = "gd"

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        lr: float,
    ) -> None:
        for key in params:
            params[key] -= lr * grads[key]


class Momentum(Optimizer):
    """Metoda gradientowa z pędem (bezwładnością)."""

    name = "momentum"

    def __init__(self, beta: float = 0.9) -> None:
        self.beta = beta
        self._velocity: dict[str, np.ndarray] = {}

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        lr: float,
    ) -> None:
        for key in params:
            if key not in self._velocity:
                self._velocity[key] = np.zeros_like(params[key])
            self._velocity[key] = self.beta * self._velocity[key] + grads[key]
            params[key] -= lr * self._velocity[key]

    def reset(self) -> None:
        self._velocity.clear()


class Adam(Optimizer):
    """Optymalizator Adam (Adaptive Moment Estimation)."""

    name = "adam"

    def __init__(
        self,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._m: dict[str, np.ndarray] = {}
        self._v: dict[str, np.ndarray] = {}
        self._t: int = 0

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        lr: float,
    ) -> None:
        self._t += 1
        for key in params:
            if key not in self._m:
                self._m[key] = np.zeros_like(params[key])
                self._v[key] = np.zeros_like(params[key])

            g = grads[key]
            self._m[key] = self.beta1 * self._m[key] + (1.0 - self.beta1) * g
            self._v[key] = self.beta2 * self._v[key] + (1.0 - self.beta2) * (g * g)

            m_hat = self._m[key] / (1.0 - self.beta1 ** self._t)
            v_hat = self._v[key] / (1.0 - self.beta2 ** self._t)

            params[key] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def reset(self) -> None:
        self._m.clear()
        self._v.clear()
        self._t = 0


def get_optimizer(name: str, **kwargs) -> Optimizer:
    """Fabryka zwracająca obiekt optymalizatora po nazwie."""
    registry: dict[str, type[Optimizer]] = {
        "gd": GradientDescent,
        "momentum": Momentum,
        "adam": Adam,
    }
    key = name.lower().strip()
    if key not in registry:
        available = ", ".join(registry.keys())
        raise ValueError(f"Nieznany optymalizator '{name}'. Dostępne: {available}")
    return registry[key](**kwargs)