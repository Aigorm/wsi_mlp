"""
Narzędzie do przeprowadzania powtarzalnych eksperymentów badawczych (min. 25 prób),
agregacji statystyk (min, śr, std, max) oraz eksportu tabel (MD, LaTeX, CSV) i wykresów.
Autorzy: Igor Mencfel, Aleksandra Łuciuk
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np

from src.datasets import StandardScaler, generate_laplace_dataset, generate_sine_dataset
from src.metrics import format_pl, format_sci_pl, summarize_runs
from src.mlp import TwoLayerMLP


@dataclass(frozen=True)
class ExperimentConfig:
    """Pełna konfiguracja pojedynczego eksperymentu sieci MLP."""

    label: str
    hidden_size: int = 16
    epochs: int = 5000
    lr: float = 0.1
    activation: str = "sigmoid"
    optimizer: str = "gd"
    init_method: str = "uniform"
    lr_schedule: str = "constant"
    batch_size: int | None = None
    standardize: bool = False
    n_train: int = 200
    n_test: int = 1000
    sampling: str = "grid"
    dataset: str = "laplace"


def _run_single_seed(args: tuple[ExperimentConfig, int]) -> dict:
    """Funkcja robocza uruchamiana w puli procesów dla pojedynczego ziarna."""
    cfg, seed = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        if cfg.dataset == "laplace":
            X_train, y_train, X_test, y_test = generate_laplace_dataset(
                n_train=cfg.n_train,
                n_test=cfg.n_test,
                sampling=cfg.sampling,
                seed=seed,
            )
        elif cfg.dataset == "sine":
            X_train, y_train, X_test, y_test = generate_sine_dataset(
                n_train=cfg.n_train,
                n_test=cfg.n_test,
            )
        else:
            raise ValueError(f"Nieznany zbiór danych: {cfg.dataset}")

        if cfg.standardize:
            scaler = StandardScaler()
            X_train_in = scaler.fit_transform(X_train)
            X_test_in = scaler.transform(X_test)
        else:
            X_train_in = X_train
            X_test_in = X_test

        model = TwoLayerMLP(
            input_dim=1,
            hidden_size=cfg.hidden_size,
            output_dim=1,
            hidden_activation=cfg.activation,
            output_activation="linear",
            optimizer=cfg.optimizer,
            init_method=cfg.init_method,
            seed=seed,
        )

        # log_every=cfg.epochs przyspiesza benchmark (bez zbędnego predict() w każdej epoce)
        model.fit(
            X_train_in,
            y_train,
            epochs=cfg.epochs,
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            lr_schedule=cfg.lr_schedule,
            log_every=cfg.epochs,
        )

        y_pred = model.predict(X_test_in)
        scores = model.evaluate(X_test_in, y_test)
        diverged = (
            getattr(model, "diverged", False)
            or not np.isfinite(scores["mse"])
            or not np.isfinite(scores["mae"])
        )

        return {
            "seed": seed,
            "mse": float(scores["mse"]) if not diverged else float("nan"),
            "mae": float(scores["mae"]) if not diverged else float("nan"),
            "diverged": bool(diverged),
            "y_pred": y_pred.ravel() if not diverged else None,
        }


def evaluate_config(
    cfg: ExperimentConfig,
    n_runs: int = 25,
    workers: int = 1,
) -> dict:
    """Wykonuje n_runs niezależnych uruchomień i zwraca zagregowane statystyki."""
    t0 = time.perf_counter()
    tasks = [(cfg, seed) for seed in range(n_runs)]

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            runs = list(executor.map(_run_single_seed, tasks))
    else:
        runs = [_run_single_seed(t) for t in tasks]

    elapsed = time.perf_counter() - t0
    valid_runs = [r for r in runs if not r["diverged"]]
    n_diverged = n_runs - len(valid_runs)

    if valid_runs:
        mse_vals = [r["mse"] for r in valid_runs]
        mae_vals = [r["mae"] for r in valid_runs]
        mse_stats = summarize_runs(mse_vals)
        mae_stats = summarize_runs(mae_vals)
        # Reprezentatywny przebieg: mediana błędu MSE (uczciwsza niż najlepszy/losowy)
        median_idx = int(np.argsort(mse_vals)[len(mse_vals) // 2])
        rep_pred = valid_runs[median_idx]["y_pred"]
    else:
        mse_stats = None
        mae_stats = None
        rep_pred = None

    return {
        "config": cfg,
        "n_runs": n_runs,
        "n_diverged": n_diverged,
        "mse": mse_stats,
        "mae": mae_stats,
        "rep_pred": rep_pred,
        "elapsed_s": elapsed,
    }


def _choose_power_of_ten(results: list[dict], metric_key: str) -> int:
    """Dobiera wspólną potęgę 10 dla tabeli, aby najmniejsza średnia miała >= 2 cyfry znaczące."""
    means = [r[metric_key]["mean"] for r in results if r[metric_key] is not None and r[metric_key]["mean"] > 0]
    if not means:
        return 0
    min_mean = min(means)
    exp = int(np.floor(np.log10(min_mean)))
    # Zaokrąglamy wykładnik w dół (np. 1e-4 -> skala 10^4), ale nie większy niż 0
    return min(exp, 0)


def _exp_label_unicode(exp: int) -> str:
    if exp == 0:
        return ""
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f" [×10{str(exp).translate(sup_map)}]"


def _exp_label_latex(exp: int) -> str:
    if exp == 0:
        return ""
    return rf" [$\times 10^{{{exp}}}$]"


def save_tables(
    suite_name: str,
    param_header: str,
    results: list[dict],
    out_dir: Path,
    mse_exp: int | None = None,
    mae_exp: int | None = None,
) -> None:
    """Eksportuje wyniki eksperymentu do plików Markdown, LaTeX oraz CSV."""
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    mse_p = _choose_power_of_ten(results, "mse") if mse_exp is None else mse_exp
    mae_p = _choose_power_of_ten(results, "mae") if mae_exp is None else mae_exp
    mse_scale = 10.0 ** (-mse_p)
    mae_scale = 10.0 ** (-mae_p)

    # 1. Markdown (czytelny podgląd w VS Code + kopiowanie do dokumentacji)
    md_lines = [
        f"# Wyniki eksperymentu: {suite_name}",
        f"Liczba uruchomień na wiersz: {results[0]['n_runs']}.",
        "",
        f"## MSE{_exp_label_unicode(mse_p)}",
        f"| {param_header} | min | śr | std | max |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lbl = r["config"].label
        if r["mse"] is None:
            md_lines.append(f"| {lbl} | rozb. ({r['n_diverged']}/{r['n_runs']}) | — | — | — |")
        else:
            note = f" (rozb. {r['n_diverged']})" if r["n_diverged"] > 0 else ""
            s = r["mse"]
            md_lines.append(
                f"| {lbl}{note} | {format_pl(s['min'], 2, mse_scale)} | "
                f"{format_pl(s['mean'], 2, mse_scale)} | {format_pl(s['std'], 2, mse_scale)} | "
                f"{format_pl(s['max'], 2, mse_scale)} |"
            )

    md_lines += [
        "",
        f"## MAE{_exp_label_unicode(mae_p)}",
        f"| {param_header} | min | śr | std | max |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lbl = r["config"].label
        if r["mae"] is None:
            md_lines.append(f"| {lbl} | rozb. ({r['n_diverged']}/{r['n_runs']}) | — | — | — |")
        else:
            note = f" (rozb. {r['n_diverged']})" if r["n_diverged"] > 0 else ""
            s = r["mae"]
            md_lines.append(
                f"| {lbl}{note} | {format_pl(s['min'], 2, mae_scale)} | "
                f"{format_pl(s['mean'], 2, mae_scale)} | {format_pl(s['std'], 2, mae_scale)} | "
                f"{format_pl(s['max'], 2, mae_scale)} |"
            )

    md_path = tables_dir / f"{suite_name}.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 2. LaTeX (gotowe do \input{} lub wklejenia w sprawozdaniu)
    tex_lines = [
        f"% Tabela wygenerowana automatycznie dla eksperymentu: {suite_name}",
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Wyniki MSE{_exp_label_latex(mse_p)} oraz MAE{_exp_label_latex(mae_p)} dla eksperymentu \texttt{{{suite_name.replace('_', r'\_')}}} ($n={results[0]['n_runs']}$).}}",
        r"\begin{tabular}{l rrrr rrrr}",
        r"\toprule",
        rf"\multirow{{2}}{{*}}{{{param_header}}} & \multicolumn{{4}}{{c}}{{MSE{_exp_label_latex(mse_p)}}} & \multicolumn{{4}}{{c}}{{MAE{_exp_label_latex(mae_p)}}} \\",
        r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}",
        r" & min & śr & std & max & min & śr & std & max \\",
        r"\midrule",
    ]
    for r in results:
        lbl = r["config"].label.replace("_", r"\_").replace("%", r"\%")
        if r["mse"] is None:
            tex_lines.append(
                rf"{lbl} & \multicolumn{{8}}{{c}}{{rozbieżność ({r['n_diverged']}/{r['n_runs']})}} \\"
            )
        else:
            note = rf" (rozb. {r['n_diverged']})" if r["n_diverged"] > 0 else ""
            sm, sa = r["mse"], r["mae"]
            tex_lines.append(
                f"{lbl}{note} & "
                f"{format_pl(sm['min'], 2, mse_scale)} & {format_pl(sm['mean'], 2, mse_scale)} & "
                f"{format_pl(sm['std'], 2, mse_scale)} & {format_pl(sm['max'], 2, mse_scale)} & "
                f"{format_pl(sa['min'], 2, mae_scale)} & {format_pl(sa['mean'], 2, mae_scale)} & "
                f"{format_pl(sa['std'], 2, mae_scale)} & {format_pl(sa['max'], 2, mae_scale)} \\\\"
            )
    tex_lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    tex_path = tables_dir / f"{suite_name}.tex"
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    # 3. CSV (surowe wartości zmiennoprzecinkowe)
    csv_path = tables_dir / f"{suite_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "label", "n_runs", "n_diverged",
            "mse_min", "mse_mean", "mse_std", "mse_max",
            "mae_min", "mae_mean", "mae_std", "mae_max",
        ])
        for r in results:
            sm = r["mse"] or {"min": np.nan, "mean": np.nan, "std": np.nan, "max": np.nan}
            sa = r["mae"] or {"min": np.nan, "mean": np.nan, "std": np.nan, "max": np.nan}
            writer.writerow([
                r["config"].label, r["n_runs"], r["n_diverged"],
                sm["min"], sm["mean"], sm["std"], sm["max"],
                sa["min"], sa["mean"], sa["std"], sa["max"],
            ])

    print(f"  -> Zapisano tabele: {md_path}, {tex_path}, {csv_path}")


def plot_hidden_comparison(
    suite_name: str,
    results: list[dict],
    out_dir: Path,
    title_suffix: str,
) -> None:
    """Generuje wykres błędu od liczby neuronów H oraz nałożone aproksymacje dla wybranych H."""
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    _, _, X_test, y_test = generate_laplace_dataset(n_test=1000)
    x_vals = X_test.ravel()
    y_true = y_test.ravel()

    valid = [r for r in results if r["mse"] is not None]
    if not valid:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    # Panel 1: wybrane krzywe aproksymacji (max 4, żeby wykres był czytelny)
    axes[0].plot(x_vals, y_true, label="Rozkład Laplace'a $f(x)$", color="black", linewidth=2.2)
    pick_indices = np.unique(np.linspace(0, len(valid) - 1, min(4, len(valid)), dtype=int))
    for idx in pick_indices:
        r = valid[idx]
        if r["rep_pred"] is not None:
            axes[0].plot(
                x_vals,
                r["rep_pred"],
                linestyle="--",
                linewidth=1.6,
                label=f"{r['config'].label} (MSE={format_sci_pl(r['mse']['mean'])})",
            )
    axes[0].set_title(f"Aproksymacja dla różnej liczby neuronów ({title_suffix})")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("f(x)")
    axes[0].set_ylim(-0.1, 0.6)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    # Panel 2: MSE (śr ± std) w funkcji liczby neuronów H
    h_vals = [r["config"].hidden_size for r in valid]
    means = [r["mse"]["mean"] for r in valid]
    stds = [r["mse"]["std"] for r in valid]

    axes[1].errorbar(h_vals, means, yerr=stds, fmt="o-", capsize=4, linewidth=1.8, color="#d62728")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(h_vals)
    axes[1].set_xticklabels([str(h) for h in h_vals])
    axes[1].set_yscale("log")
    axes[1].set_title(f"Średni błąd MSE ± std względem H ({title_suffix})")
    axes[1].set_xlabel("Liczba neuronów w warstwie ukrytej (H)")
    axes[1].set_ylabel("Test MSE (skala logarytmiczna)")
    axes[1].grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    save_path = plots_dir / f"{suite_name}.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  -> Zapisano wykres: {save_path}")


def plot_baseline_vs_optimized(
    baseline_res: dict,
    optimized_res: dict,
    out_dir: Path,
) -> None:
    """Wykres porównawczy wersji podstawowej i zoptymalizowanej + powiększenie wierzchołka x=0."""
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    _, _, X_test, y_test = generate_laplace_dataset(n_test=1000)
    x_vals = X_test.ravel()
    y_true = y_test.ravel()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))

    for ax, zoom in [(axes[0], False), (axes[1], True)]:
        ax.plot(x_vals, y_true, label="Rozkład Laplace'a $f(x)$", color="black", linewidth=2.2)
        if baseline_res["rep_pred"] is not None:
            ax.plot(
                x_vals,
                baseline_res["rep_pred"],
                linestyle="--",
                linewidth=1.9,
                color="#d62728",
                label=f"Wersja podstawowa (śr. MSE={format_sci_pl(baseline_res['mse']['mean'])})",
            )
        if optimized_res["rep_pred"] is not None:
            ax.plot(
                x_vals,
                optimized_res["rep_pred"],
                linestyle="-.",
                linewidth=1.9,
                color="#2ca02c",
                label=f"Wersja zmodyfikowana (śr. MSE={format_sci_pl(optimized_res['mse']['mean'])})",
            )
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)
        if zoom:
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(0.08, 0.53)
            ax.set_title("Zbliżenie na wierzchołek w x = 0")
        else:
            ax.set_title("Porównanie: wersja podstawowa vs zmodyfikowana")

    fig.tight_layout()
    save_path = plots_dir / "ablation_comparison.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  -> Zapisano wykres: {save_path}")


def plot_universality(results: list[dict], out_dir: Path) -> None:
    """Wykres aproksymacji funkcji sin(x) potwierdzający uniwersalność sieci."""
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    _, _, X_test, y_test = generate_sine_dataset(n_test=1000)
    x_vals = X_test.ravel()
    y_true = y_test.ravel()

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(x_vals, y_true, label="$f(x) = \\sin(x)$", color="black", linewidth=2.2)
    for r in results:
        if r["rep_pred"] is not None:
            ax.plot(
                x_vals,
                r["rep_pred"],
                linestyle="--",
                linewidth=1.8,
                label=f"{r['config'].label} (śr. MSE={format_sci_pl(r['mse']['mean'])})",
            )
    ax.set_title("Test uniwersalności implementacji na f(x) = sin(x)")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_path = plots_dir / "universality_sine.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  -> Zapisano wykres: {save_path}")


def run_suite(
    suite_name: str,
    param_header: str,
    configs: list[ExperimentConfig],
    n_runs: int,
    workers: int,
    out_dir: Path,
    mse_exp: int | None = None,
    mae_exp: int | None = None,
) -> list[dict]:
    """Uruchamia serię konfiguracji, drukuje postęp i zapisuje tabele."""
    print(f"\n=== Eksperyment: {suite_name} ({len(configs)} konfiguracji × {n_runs} prób) ===")
    results = []
    for cfg in configs:
        res = evaluate_config(cfg, n_runs=n_runs, workers=workers)
        results.append(res)
        if res["mse"] is None:
            status = f"ROZBIEŻNOŚĆ ({res['n_diverged']}/{n_runs})"
        else:
            status = (
                f"MSE śr={format_sci_pl(res['mse']['mean'])} ± {format_sci_pl(res['mse']['std'])}, "
                f"MAE śr={format_sci_pl(res['mae']['mean'])}"
            )
            if res["n_diverged"] > 0:
                status += f" [rozb. {res['n_diverged']}/{n_runs}]"
        print(f"  [{cfg.label:<28}] {status} ({res['elapsed_s']:.1f} s)")

    save_tables(suite_name, param_header, results, out_dir, mse_exp=mse_exp, mae_exp=mae_exp)
    return results


def build_suites() -> dict[str, tuple[str, list[ExperimentConfig]]]:
    """Definiuje zestawy eksperymentów (w każdym zmienia się jeden parametr naraz)."""
    base = ExperimentConfig(
        label="Baza",
        hidden_size=16,
        epochs=5000,
        lr=0.1,
        activation="sigmoid",
        optimizer="gd",
        init_method="uniform",
        lr_schedule="constant",
        standardize=False,
    )

    opt_best = ExperimentConfig(
        label="Pełna (LeakyReLU+Adam+He+Std+Cos)",
        hidden_size=32,
        epochs=5000,
        lr=0.01,
        activation="leaky_relu",
        optimizer="adam",
        init_method="he",
        lr_schedule="cosine",
        standardize=True,
    )

    return {
        # 1. Wpływ liczby neuronów w warstwie ukrytej (wersja podstawowa)
        "hidden": (
            "Liczba neuronów H",
            [replace(base, label=f"H={h}", hidden_size=h) for h in [2, 4, 8, 16, 32, 64, 128]],
        ),
        # 2. Wpływ współczynnika uczenia lr (wersja podstawowa — pokazuje granicę stabilności)
        "lr": (
            "Współczynnik uczenia",
            [
                replace(base, label=f"lr={format_pl(lr, 2)}", lr=lr)
                for lr in [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]
            ],
        ),
        # 3. Wpływ liczby epok uczenia (wersja podstawowa)
        "epochs": (
            "Liczba epok",
            [
                replace(base, label=f"epoki={ep}", epochs=ep)
                for ep in [500, 1000, 2500, 5000, 10000, 20000]
            ],
        ),
        # 4. Część nieobowiązkowa: pojedyncze modyfikacje względem bazy + pełna optymalizacja
        "ablation": (
            "Wariant algorytmu",
            [
                replace(base, label="Baza (sigmoid + GD)"),
                replace(base, label="+ Standaryzacja Z-score", standardize=True),
                replace(base, label="+ Inicjalizacja Xavier", init_method="xavier"),
                replace(base, label="+ Harmonogram Cosine LR", lr_schedule="cosine"),
                replace(base, label="+ Optymalizator Momentum", optimizer="momentum", lr=0.05),
                replace(base, label="+ Optymalizator Adam (lr=0,01)", optimizer="adam", lr=0.01),
                replace(base, label="+ Aktywacja Tanh", activation="tanh"),
                replace(base, label="+ Aktywacja ReLU", activation="relu", lr=0.02),
                replace(base, label="+ Aktywacja LeakyReLU", activation="leaky_relu", lr=0.02),
                replace(opt_best, label="Pełna zoptymalizowana (H=16)", hidden_size=16),
                replace(opt_best, label="Pełna zoptymalizowana (H=32)", hidden_size=32),
            ],
        ),
        # 5. Wpływ liczby neuronów w wersji zmodyfikowanej (szukanie załamania trendu)
        "opt_hidden": (
            "Liczba neuronów H",
            [replace(opt_best, label=f"H={h}", hidden_size=h) for h in [4, 8, 16, 32, 64, 128]],
        ),
        # 6. Dowód uniwersalności algorytmu na funkcji sin(x)
        "universality": (
            "Wariant na sin(x)",
            [
                replace(base, label="Baza na sin(x)", dataset="sine", epochs=3000),
                replace(opt_best, label="Zoptymalizowana na sin(x)", dataset="sine", epochs=3000),
            ],
        ),
    }


def parse_args() -> argparse.Namespace:
    default_workers = max(1, (os.cpu_count() or 2) - 1)
    parser = argparse.ArgumentParser(
        description="Kombajn badawczy WSI: min. 25 prób, tabele MD/LaTeX/CSV i wykresy."
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["all", "hidden", "lr", "epochs", "ablation", "opt_hidden", "universality"],
        help="Wybór zestawu eksperymentów do uruchomienia.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=25,
        help="Liczba powtórzeń na konfigurację (wymagane min. 25).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help="Liczba równoległych procesów CPU.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Katalog docelowy na tabele i wykresy.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.runs < 25:
        print("UWAGA: prowadzący wymaga min. 25 uruchomień do wyciągania wniosków w raporcie!")

    out_dir = Path(args.out_dir)
    suites = build_suites()
    selected = list(suites.keys()) if args.suite == "all" else [args.suite]

    print(f"Start badań: zestawy={selected}, prób={args.runs}, procesów={args.workers}")
    t_total = time.perf_counter()

    for name in selected:
        param_header, configs = suites[name]
        # Dla ablation używamy stałej skali 10^-5 dla MSE (żeby baza i optimum były obok siebie czytelne)
        mse_exp = -5 if name == "ablation" else None
        mae_exp = -3 if name == "ablation" else None

        res = run_suite(
            suite_name=name,
            param_header=param_header,
            configs=configs,
            n_runs=args.runs,
            workers=args.workers,
            out_dir=out_dir,
            mse_exp=mse_exp,
            mae_exp=mae_exp,
        )

        if name == "hidden":
            plot_hidden_comparison(name, res, out_dir, title_suffix="wersja podstawowa")
        elif name == "opt_hidden":
            plot_hidden_comparison(name, res, out_dir, title_suffix="wersja zmodyfikowana")
        elif name == "ablation":
            plot_baseline_vs_optimized(res[0], res[-1], out_dir)
        elif name == "universality":
            plot_universality(res, out_dir)

    print(f"\nZakończono wszystkie wybrane badania w {time.perf_counter() - t_total:.1f} s.")


if __name__ == "__main__":
    main()