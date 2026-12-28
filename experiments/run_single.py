"""
Skrypt uruchamiający pojedynczy trening perceptronu dwuwarstwowego
oraz generujący wykres aproksymacji i krzywej uczenia.
Autorzy: Igor Mencfel, Aleksandra Łuciuk
"""

from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.datasets import StandardScaler, generate_laplace_dataset
from src.metrics import format_pl, format_sci_pl
from src.mlp import TwoLayerMLP


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pojedynczy trening i wizualizacja aproksymacji rozkładu Laplace'a."
    )
    parser.add_argument("--hidden", type=int, default=16, help="Liczba neuronów w warstwie ukrytej.")
    parser.add_argument("--epochs", type=int, default=5000, help="Liczba epok uczenia.")
    parser.add_argument("--lr", type=float, default=0.1, help="Współczynnik uczenia.")
    parser.add_argument(
        "--activation",
        type=str,
        default="sigmoid",
        choices=["sigmoid", "tanh", "relu", "leaky_relu"],
        help="Funkcja aktywacji w warstwie ukrytej.",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="gd",
        choices=["gd", "momentum", "adam"],
        help="Algorytm optymalizacji.",
    )
    parser.add_argument(
        "--init",
        type=str,
        default="uniform",
        choices=["uniform", "normal", "xavier", "he"],
        help="Metoda inicjalizacji wag.",
    )
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default="constant",
        choices=["constant", "cosine", "step"],
        help="Harmonogram współczynnika uczenia.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Rozmiar paczki (None = pełny Batch GD).",
    )
    parser.add_argument(
        "--standardize",
        action="store_true",
        help="Włącz standaryzację Z-score dla wejścia x.",
    )
    parser.add_argument("--n-train", type=int, default=200, help="Liczba punktów treningowych.")
    parser.add_argument("--seed", type=int, default=42, help="Ziarno generatora losowego.")
    parser.add_argument(
        "--save",
        type=str,
        default="results/single_run.png",
        help="Ścieżka zapisu wykresu.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Nie otwieraj okna wykresu (tylko zapis do pliku).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    X_train, y_train, X_test, y_test = generate_laplace_dataset(
        n_train=args.n_train,
        n_test=1000,
        seed=args.seed,
    )

    if args.standardize:
        scaler = StandardScaler()
        X_train_in = scaler.fit_transform(X_train)
        X_test_in = scaler.transform(X_test)
    else:
        X_train_in = X_train
        X_test_in = X_test

    model = TwoLayerMLP(
        input_dim=1,
        hidden_size=args.hidden,
        output_dim=1,
        hidden_activation=args.activation,
        output_activation="linear",
        optimizer=args.optimizer,
        init_method=args.init,
        seed=args.seed,
    )

    history = model.fit(
        X_train_in,
        y_train,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        lr_schedule=args.lr_schedule,
        X_val=X_test_in,
        y_val=y_test,
    )

    y_pred = model.predict(X_test_in)
    scores = model.evaluate(X_test_in, y_test)

    print("=== Wyniki pojedynczego uruchomienia ===")
    print(
        f"Konfiguracja: H={args.hidden}, akt={args.activation}, opt={args.optimizer}, "
        f"init={args.init}, lr={args.lr}, sched={args.lr_schedule}, "
        f"std={args.standardize}, epoki={args.epochs}"
    )
    print(f"Test MSE: {scores['mse']:.6e} ({format_pl(scores['mse'], 2, 1e3)} x 10^-3)")
    print(f"Test MAE: {scores['mae']:.6e} ({format_pl(scores['mae'], 2, 1e2)} x 10^-2)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Wykres 1: funkcja rzeczywista vs aproksymacja sieci
    axes[0].plot(X_test, y_test, label="Rozkład Laplace'a $f(x)$", linewidth=2.2, color="#1f77b4")
    axes[0].plot(
        X_test,
        y_pred,
        label=f"Aproksymacja MLP (H={args.hidden})",
        linewidth=2.0,
        linestyle="--",
        color="#d62728",
    )
    axes[0].set_title(
        f"Aproksymacja funkcji (MSE = {format_sci_pl(scores['mse'])}, "
        f"MAE = {format_sci_pl(scores['mae'])})"
    )
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("f(x)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Wykres 2: przebieg uczenia (MSE w skali logarytmicznej)
    epochs_axis = np.arange(1, len(history["train_mse"]) + 1)
    axes[1].semilogy(epochs_axis, history["train_mse"], label="Train MSE", color="#2ca02c")
    if history["val_mse"]:
        axes[1].semilogy(
            epochs_axis, history["val_mse"], label="Test MSE", linestyle="--", color="#ff7f0e"
        )
    axes[1].set_title("Krzywa uczenia (skala logarytmiczna)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("MSE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    print(f"Zapisano wykres: {save_path}")

    import matplotlib
    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()