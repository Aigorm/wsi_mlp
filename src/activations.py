"""
Funkcje aktywacji i ich pochodne dla sieci neuronowej.
Autorzy: Igor Mencfel, Aleksandra Łuciuk
"""

from abc import ABC, abstractmethod
import numpy as np


class Activation(ABC):
    """Bazowy interfejs funkcji aktywacji."""

    name: str

    @abstractmethod
    def forward(self, z: np.ndarray) -> np.ndarray:
        """Oblicza wartość funkcji aktywacji dla wejścia z."""

    @abstractmethod
    def derivative(self, z: np.ndarray) -> np.ndarray:
        """Oblicza pochodną funkcji aktywacji względem z."""


class Sigmoid(Activation):
    """Funkcja sigmoidalna (logistyczna) — wymagana w wersji podstawowej."""

    name = "sigmoid"

    def forward(self, z: np.ndarray) -> np.ndarray:
        z_clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    def derivative(self, z: np.ndarray) -> np.ndarray:
        s = self.forward(z)
        return s * (1.0 - s)


class Linear(Activation):
    """Funkcja identycznościowa — stosowana w warstwie wyjściowej dla regresji."""

    name = "linear"

    def forward(self, z: np.ndarray) -> np.ndarray:
        return z

    def derivative(self, z: np.ndarray) -> np.ndarray:
        return np.ones_like(z, dtype=np.float64)


class Tanh(Activation):
    """Tangens hiperboliczny — wycentrowany wokół zera, zakres (-1, 1)."""

    name = "tanh"

    def forward(self, z: np.ndarray) -> np.ndarray:
        return np.tanh(z)

    def derivative(self, z: np.ndarray) -> np.ndarray:
        t = np.tanh(z)
        return 1.0 - t * t


class ReLU(Activation):
    """Rectified Linear Unit — ułatwia aproksymację funkcji kawałkami liniowych."""

    name = "relu"

    def forward(self, z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, z)

    def derivative(self, z: np.ndarray) -> np.ndarray:
        return (z > 0.0).astype(np.float64)


class LeakyReLU(Activation):
    """Leaky ReLU — zapobiega problemowi martwych neuronów przy z < 0."""

    name = "leaky_relu"

    def __init__(self, alpha: float = 0.01) -> None:
        self.alpha = alpha

    def forward(self, z: np.ndarray) -> np.ndarray:
        return np.where(z > 0.0, z, self.alpha * z)

    def derivative(self, z: np.ndarray) -> np.ndarray:
        return np.where(z > 0.0, 1.0, self.alpha)


def get_activation(name: str) -> Activation:
    """Fabryka zwracająca obiekt funkcji aktywacji po nazwie."""
    registry: dict[str, type[Activation]] = {
        "sigmoid": Sigmoid,
        "linear": Linear,
        "tanh": Tanh,
        "relu": ReLU,
        "leaky_relu": LeakyReLU,
    }
    key = name.lower().strip()
    if key not in registry:
        available = ", ".join(registry.keys())
        raise ValueError(f"Nieznana funkcja aktywacji '{name}'. Dostępne: {available}")
    return registry[key]()