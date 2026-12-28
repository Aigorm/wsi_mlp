"""
Metryki błędów regresji oraz agregacja statystyczna wyników eksperymentów.
Autorzy: Igor Mencfel, Aleksandra Łuciuk
"""

import numpy as np


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Oblicza błąd średniokwadratowy (Mean Squared Error)."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(diff * diff))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Oblicza średni błąd bezwzględny (Mean Absolute Error)."""
    diff = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(diff)))


def summarize_runs(values: list[float] | np.ndarray) -> dict[str, float]:
    """
    Zwraca statystyki opisowe dla serii uruchomień: min, średnią,
    próbkowe odchylenie standardowe (ddof=1) oraz max.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Lista wyników nie może być pusta.")
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "std": std_val,
        "max": float(np.max(arr)),
    }


def format_pl(value: float, decimals: int = 2, scale: float = 1.0) -> str:
    """Formatuje liczbę zmiennoprzecinkową z polskim przecinkiem dziesiętnym."""
    formatted = f"{value * scale:.{decimals}f}"
    return formatted.replace(".", ",")

def format_sci_pl(value: float, decimals: int = 2) -> str:
    """Formatuje liczbę w notacji wykładniczej z polskim przecinkiem (np. 4,31×10⁻⁶)."""
    if not np.isfinite(value):
        return "NaN"
    if value == 0.0:
        return "0," + "0" * decimals
    exp = int(np.floor(np.log10(abs(value))))
    mantissa = value / (10.0 ** exp)
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    exp_str = str(exp).translate(sup_map)
    return f"{mantissa:.{decimals}f}".replace(".", ",") + f"×10{exp_str}"