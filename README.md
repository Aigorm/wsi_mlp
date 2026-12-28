# Aproksymacja rozkładu Laplace'a za pomocą perceptronu dwuwarstwowego (MLP)

Projekt z przedmiotu **Wstęp do Sztucznej Inteligencji (WSI)**.  
**Autorzy:** Igor Mencfel, Aleksandra Łuciuk

---

## 1. Opis projektu

Projekt zawiera własną, uniwersalną implementację dwuwarstwowej sieci neuronowej (*Multi-Layer Perceptron*) napisaną od podstaw w języku Python wyłącznie z użyciem biblioteki `numpy` (bez frameworków ML).

Sieć została przebadana na zadaniu aproksymacji funkcji gęstości rozkładu Laplace'a:
$$f(x) = \frac{1}{2b} \exp\left(-\frac{\vert{}x - \mu\vert{}}{b}\right), \quad x \in [-8, 8], \quad \mu = 0, \quad b = 1$$

### Zaimplementowane warianty
* **Wersja podstawowa (wymagana):** jedna warstwa ukryta z funkcją aktywacji **Sigmoid**, liniowa warstwa wyjściowa, uczenie metodą spadku gradientu (**Batch Gradient Descent**) z propagacją wsteczną błędu (MSE).
* **Część nieobowiązkowa (modyfikacje obniżające błąd aproksymacji):**
  * standaryzacja cech wejściowych (Z-score),
  * inicjalizacja wag **Xavier (Glorot)** oraz **He (Kaiming)**,
  * funkcje aktywacji **Tanh**, **ReLU** oraz **Leaky ReLU**,
  * optymalizatory **Momentum** oraz **Adam**,
  * harmonogramy współczynnika uczenia (**Cosine Decay**, **Step Decay**),
  * opcjonalny trening w trybie mini-batch / SGD (`--batch-size`).

Implementacja sieci (`src/mlp.py`) jest niezależna od konkretnego zbioru danych — działa dla dowolnych macierzy wejściowych i wyjściowych `(N, D)` (w zestawie testów zawarto również weryfikację na funkcji $f(x) = \sin(x)$).

---

## 2. Struktura projektu

```text
wsi_mlp/
├── README.md                     # Dokumentacja projektu i instrukcja uruchamiania
├── requirements.txt              # Zależności (numpy, matplotlib)
├── src/
│   ├── __init__.py
│   ├── activations.py            # Sigmoid, Linear, Tanh, ReLU, LeakyReLU + pochodne
│   ├── optimizers.py             # GradientDescent, Momentum, Adam
│   ├── metrics.py                # MSE, MAE, agregacja statystyczna, formatowanie PL
│   ├── mlp.py                    # Uniwersalna klasa TwoLayerMLP (forward, backprop, fit)
│   └── datasets.py               # Generator rozkładu Laplace'a, sin(x) oraz StandardScaler
├── experiments/
│   ├── run_single.py             # Pojedynczy trening + wykres f(x) vs predykcja i krzywa uczenia
│   └── run_benchmark.py          # Narzędzie badawcze (min. 25 prób, tabele MD/LaTeX/CSV, wykresy)
└── results/                      # Katalog na generowane lokalnie tabele i wykresy (nie pakować do .zip)
```

---

## 3. Instalacja środowiska (Linux / Debian)

W katalogu głównym projektu (`wsi_mlp/`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Na Windowsie aktywacja środowiska: `.venv\Scripts\activate`.)*

---

## 4. Uruchamianie eksperymentów

Wszystkie polecenia należy wywoływać z katalogu głównego projektu (`wsi_mlp/`) przez `python -m`.

### A. Pojedynczy trening i wykres (`run_single.py`)

Wersja podstawowa:
```bash
python -m experiments.run_single --hidden 16 --epochs 5000 --lr 0.1 --save results/baseline.png
```

Wersja zoptymalizowana (część nieobowiązkowa):
```bash
python -m experiments.run_single \
  --hidden 32 --epochs 5000 --lr 0.01 \
  --activation leaky_relu --optimizer adam --init he \
  --lr-schedule cosine --standardize \
  --save results/optimized.png
```

Pełna lista flag: `python -m experiments.run_single --help`.

### B. Pełne badania do sprawozdania (`run_benchmark.py`)

Skrypt domyślnie wykonuje **25 niezależnych uruchomień** (`seed = 0..24`) dla każdej konfiguracji z wykorzystaniem wieloprocesowości i zapisuje wyniki w katalogu `results/`:
* `results/tables/*.md` — tabele w Markdownie (z polskim przecinkiem dziesiętnym),
* `results/tables/*.tex` — gotowe tabele w formacie LaTeX (`booktabs`, `multirow`),
* `results/tables/*.csv` — surowe statystyki,
* `results/plots/*.png` — wykresy porównawcze do raportu.

Uruchomienie wszystkich zestawów badań naraz:
```bash
python -m experiments.run_benchmark --suite all --runs 25
```

Uruchomienie wybranego zestawu (np. samo badanie liczby neuronów):
```bash
python -m experiments.run_benchmark --suite hidden --runs 25
```

Dostępne zestawy (`--suite`):

| Zestaw | Opis badania |
| :--- | :--- |
| `hidden` | Wpływ liczby neuronów $H \in \{2, 4, 8, 16, 32, 64, 128\}$ (wersja podstawowa) |
| `lr` | Wpływ współczynnika uczenia $\eta \in \{0{,}01 \dots 0{,}50\}$ (wersja podstawowa) |
| `epochs` | Wpływ liczby epok $\{500 \dots 20000\}$ (wersja podstawowa) |
| `ablation` | Porównanie wersji podstawowej z pojedynczymi modyfikacjami i wersją zoptymalizowaną |
| `opt_hidden` | Wpływ liczby neuronów $H$ dla wersji zmodyfikowanej |
| `universality` | Test uniwersalności sieci na funkcji $f(x) = \sin(x)$ |

---