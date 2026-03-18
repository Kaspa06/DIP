import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time
import os

def load_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/breast-cancer-wisconsin.data"

    column_names = [
        "id",
        "clump_thickness",
        "cell_size_uniformity",
        "cell_shape_uniformity",
        "marginal_adhesion",
        "single_epithelial_size",
        "bare_nuclei",
        "bland_chromatin",
        "normal_nucleoli",
        "mitoses",
        "class"
    ]

    data = pd.read_csv(url, header=None, names=column_names, na_values="?")
    print("DUOMENŲ NUSKAITYMAS")
    print(f"Viso įrašų prieš valymą: {len(data)}")
    print(f"Trūkstamų reikšmių bare_nuclei stulpelyje: {data['bare_nuclei'].isna().sum()}")
    data = data.dropna().copy()

    print(f"Viso įrašų po trūkstamų reikšmių pašalinimo: {len(data)}")
    data = data.drop("id", axis=1)
    data["class"] = data["class"].map({2: 0, 4: 1})
    data = data.sample(frac=1, random_state=2314012).reset_index(drop=True)
    X = data.drop("class", axis=1).values.astype(float)
    y = data["class"].values.astype(float)
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X = (X - X_min) / (X_max - X_min + 1e-8)

    print(f"Klasė 0 įrašų: {(y == 0).sum()}")
    print(f"Klasė 1 įrašų: {(y == 1).sum()}")
    print(f"Požymių skaičius: {X.shape[1]}")
    print("\n" + "=" * 70)
    return X, y, data


def split_data(X, y, train_ratio=0.8, val_ratio=0.1):
    n = len(X)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    X_train = X[:n_train]
    y_train = y[:n_train]

    X_val = X[n_train:n_train + n_val]
    y_val = y[n_train:n_train + n_val]

    X_test = X[n_train + n_val:]
    y_test = y[n_train + n_val:]

    print("DUOMENŲ PADALINIMAS")
    print(f"Mokymo aibė:     {len(X_train)} įrašų")
    print(f"Validavimo aibė: {len(X_val)} įrašų")
    print(f"Testavimo aibė:  {len(X_test)} įrašų")

    return X_train, y_train, X_val, y_val, X_test, y_test

def sigmoid(a):
    return np.where(
        a >= 0,
        1.0 / (1.0 + np.exp(-a)),
        np.exp(a) / (1.0 + np.exp(a))
    )


def compute_mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def compute_accuracy(y_true, y_pred_raw):
    y_pred_class = np.round(y_pred_raw)
    return np.mean(y_true == y_pred_class)


def forward_pass(X, weights, bias):
    """
    Computes neuron output:
    y = sigmoid(X @ weights + bias)
    """
    a = X @ weights + bias
    return sigmoid(a)


def initialize_parameters(n_features, seed=2314012):
    np.random.seed(seed)
    weights = np.random.uniform(-0.5, 0.5, n_features)
    bias = 0.0
    return weights, bias

def train_batch_gd(X_train, y_train, X_val, y_val,
                   learning_rate=0.1, epochs=100, seed=2314012):
    n_features = X_train.shape[1]
    m = X_train.shape[0]

    weights, bias = initialize_parameters(n_features, seed)

    train_errors = []
    val_errors = []
    train_accuracies = []
    val_accuracies = []

    best_epoch = None
    best_val_acc = -np.inf
    best_val_err = np.inf
    best_weights = None
    best_bias = None
    best_train_err = None
    best_train_acc = None

    start_time = time.time()

    for epoch in range(epochs):
        y_pred_train = forward_pass(X_train, weights, bias)

        delta = 2 * (y_pred_train - y_train) * y_pred_train * (1 - y_pred_train)
        grad_weights = (X_train.T @ delta) / m
        grad_bias = np.mean(delta)

        weights -= learning_rate * grad_weights
        bias -= learning_rate * grad_bias

        y_pred_train_new = forward_pass(X_train, weights, bias)
        train_err = compute_mse(y_train, y_pred_train_new)
        train_acc = compute_accuracy(y_train, y_pred_train_new)

        y_pred_val = forward_pass(X_val, weights, bias)
        val_err = compute_mse(y_val, y_pred_val)
        val_acc = compute_accuracy(y_val, y_pred_val)

        train_errors.append(train_err)
        val_errors.append(val_err)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        is_better = False
        if val_acc > best_val_acc:
            is_better = True
        elif np.isclose(val_acc, best_val_acc) and val_err < best_val_err:
            is_better = True

        if is_better:
            best_epoch = epoch + 1
            best_val_acc = val_acc
            best_val_err = val_err
            best_weights = weights.copy()
            best_bias = float(bias)
            best_train_err = train_err
            best_train_acc = train_acc

    elapsed_time = time.time() - start_time

    return {
        "method": "Batch GD",
        "learning_rate": learning_rate,
        "epochs": epochs,
        "final_weights": weights.copy(),
        "final_bias": float(bias),
        "train_errors": train_errors,
        "val_errors": val_errors,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
        "time": elapsed_time,
        "best_epoch": best_epoch,
        "best_weights": best_weights,
        "best_bias": best_bias,
        "best_train_err": best_train_err,
        "best_train_acc": best_train_acc,
        "best_val_err": best_val_err,
        "best_val_acc": best_val_acc
    }

def train_sgd(X_train, y_train, X_val, y_val,
              learning_rate=0.1, epochs=100, seed=2314012):
    n_features = X_train.shape[1]
    m = X_train.shape[0]

    weights, bias = initialize_parameters(n_features, seed)

    train_errors = []
    val_errors = []
    train_accuracies = []
    val_accuracies = []

    best_epoch = None
    best_val_acc = -np.inf
    best_val_err = np.inf
    best_weights = None
    best_bias = None
    best_train_err = None
    best_train_acc = None

    start_time = time.time()

    for epoch in range(epochs):
        indices = np.random.permutation(m)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        for i in range(m):
            x_i = X_shuffled[i]
            t_i = y_shuffled[i]

            a_i = np.dot(weights, x_i) + bias
            y_i = sigmoid(a_i)

            delta_i = 2 * (y_i - t_i) * y_i * (1 - y_i)

            weights -= learning_rate * delta_i * x_i
            bias -= learning_rate * delta_i

        y_pred_train = forward_pass(X_train, weights, bias)
        train_err = compute_mse(y_train, y_pred_train)
        train_acc = compute_accuracy(y_train, y_pred_train)

        y_pred_val = forward_pass(X_val, weights, bias)
        val_err = compute_mse(y_val, y_pred_val)
        val_acc = compute_accuracy(y_val, y_pred_val)

        train_errors.append(train_err)
        val_errors.append(val_err)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        is_better = False
        if val_acc > best_val_acc:
            is_better = True
        elif np.isclose(val_acc, best_val_acc) and val_err < best_val_err:
            is_better = True

        if is_better:
            best_epoch = epoch + 1
            best_val_acc = val_acc
            best_val_err = val_err
            best_weights = weights.copy()
            best_bias = float(bias)
            best_train_err = train_err
            best_train_acc = train_acc

    elapsed_time = time.time() - start_time

    return {
        "method": "SGD",
        "learning_rate": learning_rate,
        "epochs": epochs,
        "final_weights": weights.copy(),
        "final_bias": float(bias),
        "train_errors": train_errors,
        "val_errors": val_errors,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
        "time": elapsed_time,
        "best_epoch": best_epoch,
        "best_weights": best_weights,
        "best_bias": best_bias,
        "best_train_err": best_train_err,
        "best_train_acc": best_train_acc,
        "best_val_err": best_val_err,
        "best_val_acc": best_val_acc
    }

def test_neuron(X_test, y_test, weights, bias):
    y_pred = forward_pass(X_test, weights, bias)
    test_error = compute_mse(y_test, y_pred)
    test_accuracy = compute_accuracy(y_test, y_pred)
    return y_pred, test_error, test_accuracy

def plot_error_accuracy(train_errors, val_errors, train_accs, val_accs,
                        title_prefix, filename):
    epochs = range(1, len(train_errors) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, train_errors, "b-", label="Mokymo paklaida", linewidth=1.5)
    ax1.plot(epochs, val_errors, "r--", label="Validavimo paklaida", linewidth=1.5)
    ax1.set_xlabel("Epocha")
    ax1.set_ylabel("MSE paklaida")
    ax1.set_title(f"{title_prefix}: paklaida")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_accs, "b-", label="Mokymo tikslumas", linewidth=1.5)
    ax2.plot(epochs, val_accs, "r--", label="Validavimo tikslumas", linewidth=1.5)
    ax2.set_xlabel("Epocha")
    ax2.set_ylabel("Tikslumas")
    ax2.set_title(f"{title_prefix}: tikslumas")
    ax2.set_ylim([0, 1.05])
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Grafikas išsaugotas: {filename}")


def plot_lr_comparison(results_batch, results_sgd, learning_rates, filename):
    x = np.arange(len(learning_rates))
    width = 0.35
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    lr_labels = [str(lr) for lr in learning_rates]
    ax = axes[0, 0]
    batch_val_errs = [r["best_val_err"] for r in results_batch]
    sgd_val_errs = [r["best_val_err"] for r in results_sgd]
    ax.bar(x - width / 2, batch_val_errs, width, label="Paketinis GD")
    ax.bar(x + width / 2, sgd_val_errs, width, label="Stochastinis GD")
    ax.set_xlabel("Mokymosi greitis (η)")
    ax.set_ylabel("Geriausia validavimo MSE")
    ax.set_title("Validavimo paklaida esant skirtingiems η")
    ax.set_xticks(x)
    ax.set_xticklabels(lr_labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax = axes[0, 1]
    batch_val_accs = [r["best_val_acc"] for r in results_batch]
    sgd_val_accs = [r["best_val_acc"] for r in results_sgd]
    ax.bar(x - width / 2, batch_val_accs, width, label="Paketinis GD")
    ax.bar(x + width / 2, sgd_val_accs, width, label="Stochastinis GD")
    ax.set_xlabel("Mokymosi greitis (η)")
    ax.set_ylabel("Geriausias validavimo tikslumas")
    ax.set_title("Validavimo tikslumas esant skirtingiems η")
    ax.set_xticks(x)
    ax.set_xticklabels(lr_labels)
    ax.set_ylim([0, 1.05])
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax = axes[1, 0]
    batch_test_errs = [r["test_err"] for r in results_batch]
    sgd_test_errs = [r["test_err"] for r in results_sgd]
    ax.bar(x - width / 2, batch_test_errs, width, label="Paketinis GD")
    ax.bar(x + width / 2, sgd_test_errs, width, label="Stochastinis GD")
    ax.set_xlabel("Mokymosi greitis (η)")
    ax.set_ylabel("Testavimo MSE")
    ax.set_title("Testavimo paklaida esant skirtingiems η")
    ax.set_xticks(x)
    ax.set_xticklabels(lr_labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax = axes[1, 1]
    batch_times = [r["time"] for r in results_batch]
    sgd_times = [r["time"] for r in results_sgd]
    ax.bar(x - width / 2, batch_times, width, label="Paketinis GD")
    ax.bar(x + width / 2, sgd_times, width, label="Stochastinis GD")
    ax.set_xlabel("Mokymosi greitis (η)")
    ax.set_ylabel("Mokymo laikas (s)")
    ax.set_title("Mokymo laikas esant skirtingiems η")
    ax.set_xticks(x)
    ax.set_xticklabels(lr_labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.suptitle("Mokymosi greičio įtaka rezultatams", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(filename, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Grafikas išsaugotas: {filename}")


def plot_batch_vs_sgd_comparison(batch_res, sgd_res, filename):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    labels = ["Batch GD", "SGD"]

    ax = axes[0]
    vals = [batch_res["best_val_err"], sgd_res["best_val_err"]]
    bars = ax.bar(labels, vals, width=0.4)
    ax.set_title("Geriausia validavimo paklaida")
    ax.set_ylabel("MSE")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{v:.4f}", ha="center", va="bottom", fontsize=10)

    ax = axes[1]
    vals = [batch_res["test_acc"], sgd_res["test_acc"]]
    bars = ax.bar(labels, vals, width=0.4)
    ax.set_title("Testavimo tikslumas")
    ax.set_ylabel("Tikslumas")
    ax.set_ylim([0, 1.1])
    ax.grid(True, alpha=0.3, axis="y")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.4f}", ha="center", va="bottom", fontsize=10)

    ax = axes[2]
    vals = [batch_res["time"], sgd_res["time"]]
    bars = ax.bar(labels, vals, width=0.4)
    ax.set_title("Mokymo laikas")
    ax.set_ylabel("Sekundės")
    ax.grid(True, alpha=0.3, axis="y")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{v:.3f}s", ha="center", va="bottom", fontsize=10)

    plt.suptitle("Paketinio ir stochastinio GD palyginimas", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(filename, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Grafikas išsaugotas: {filename}")

def research_learning_rates(X_train, y_train, X_val, y_val, X_test, y_test, method="batch", epochs=200):
    learning_rates = [0.01, 0.05, 0.1, 0.3, 0.5]
    results = []

    for lr in learning_rates:
        if method == "batch":
            result = train_batch_gd(
                X_train, y_train, X_val, y_val,
                learning_rate=lr, epochs=epochs, seed=2314012
            )
        else:
            result = train_sgd(
                X_train, y_train, X_val, y_val,
                learning_rate=lr, epochs=epochs, seed=2314012
            )

        _, test_err, test_acc = test_neuron(
            X_test, y_test,
            result["best_weights"],
            result["best_bias"]
        )

        result["test_err"] = test_err
        result["test_acc"] = test_acc
        results.append(result)

    return results, learning_rates


def choose_best_result(all_results):
    best = None

    for r in all_results:
        if best is None:
            best = r
            continue

        better = False
        if r["best_val_acc"] > best["best_val_acc"]:
            better = True
        elif np.isclose(r["best_val_acc"], best["best_val_acc"]) and r["best_val_err"] < best["best_val_err"]:
            better = True

        if better:
            best = r

    return best


def save_test_predictions_csv(X_test, y_test, y_pred_probs, filename):
    y_pred_class = np.round(y_pred_probs).astype(int)

    out_df = pd.DataFrame(X_test, columns=[f"x{i+1}" for i in range(X_test.shape[1])])
    out_df["true_class"] = y_test.astype(int)
    out_df["predicted_probability"] = y_pred_probs
    out_df["predicted_class"] = y_pred_class
    out_df["correct"] = (out_df["true_class"] == out_df["predicted_class"]).astype(int)

    out_df.to_csv(filename, index=False, encoding="utf-8-sig")
    print(f"Testavimo prognozės išsaugotos: {filename}")
    return out_df


def save_experiment_summary_csv(results, filename):
    rows = []
    for r in results:
        rows.append({
            "method": r["method"],
            "learning_rate": r["learning_rate"],
            "epochs": r["epochs"],
            "best_epoch": r["best_epoch"],
            "best_train_error": r["best_train_err"],
            "best_train_accuracy": r["best_train_acc"],
            "best_val_error": r["best_val_err"],
            "best_val_accuracy": r["best_val_acc"],
            "test_error": r["test_err"],
            "test_accuracy": r["test_acc"],
            "training_time_sec": r["time"]
        })

    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False, encoding="utf-8-sig")
    print(f"Eksperimentų suvestinė išsaugota: {filename}")
    return df

def main():
    os.makedirs("rezultatai", exist_ok=True)

    print("=" * 70)
    print("SIGMOIDINIO NEURONO MOKYMAS")
    print("Paketinis GD ir stochastinis GD")
    print("=" * 70)

    X, y, data = load_data()
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)

    EPOCHS = 200
    LR_DEFAULT = 0.1

    print("\n" + "=" * 70)
    print(f"PALEIDIMAS: Batch GD | η={LR_DEFAULT}, epochs={EPOCHS}")
    print("=" * 70)

    batch_default = train_batch_gd(
        X_train, y_train, X_val, y_val,
        learning_rate=LR_DEFAULT, epochs=EPOCHS, seed=2314012
    )

    y_pred_batch_best, test_err_batch, test_acc_batch = test_neuron(
        X_test, y_test,
        batch_default["best_weights"],
        batch_default["best_bias"]
    )

    batch_default["test_err"] = test_err_batch
    batch_default["test_acc"] = test_acc_batch

    print(f"Geriausia epocha: {batch_default['best_epoch']}")
    print(f"Geriausia validavimo paklaida: {batch_default['best_val_err']:.6f}")
    print(f"Geriausias validavimo tikslumas: {batch_default['best_val_acc']:.4f}")
    print(f"Testavimo paklaida: {test_err_batch:.6f}")
    print(f"Testavimo tikslumas: {test_acc_batch:.4f}")
    print(f"Mokymo laikas: {batch_default['time']:.4f}s")

    plot_error_accuracy(
        batch_default["train_errors"],
        batch_default["val_errors"],
        batch_default["train_accuracies"],
        batch_default["val_accuracies"],
        f"Batch GD (η={LR_DEFAULT})",
        "rezultatai/1_paketinis_gd_epochos.png"
    )

    print("\n" + "=" * 70)
    print(f"PALEIDIMAS: SGD | η={LR_DEFAULT}, epochs={EPOCHS}")
    print("=" * 70)

    sgd_default = train_sgd(
        X_train, y_train, X_val, y_val,
        learning_rate=LR_DEFAULT, epochs=EPOCHS, seed=2314012
    )

    y_pred_sgd_best, test_err_sgd, test_acc_sgd = test_neuron(
        X_test, y_test,
        sgd_default["best_weights"],
        sgd_default["best_bias"]
    )

    sgd_default["test_err"] = test_err_sgd
    sgd_default["test_acc"] = test_acc_sgd

    print(f"Geriausia epocha: {sgd_default['best_epoch']}")
    print(f"Geriausia validavimo paklaida: {sgd_default['best_val_err']:.6f}")
    print(f"Geriausias validavimo tikslumas: {sgd_default['best_val_acc']:.4f}")
    print(f"Testavimo paklaida: {test_err_sgd:.6f}")
    print(f"Testavimo tikslumas: {test_acc_sgd:.4f}")
    print(f"Mokymo laikas: {sgd_default['time']:.4f}s")

    plot_error_accuracy(
        sgd_default["train_errors"],
        sgd_default["val_errors"],
        sgd_default["train_accuracies"],
        sgd_default["val_accuracies"],
        f"SGD (η={LR_DEFAULT})",
        "rezultatai/2_stochastinis_gd_epochos.png"
    )

    print("\n" + "=" * 70)
    print("MOKYMOSI GREIČIO TYRIMAS")
    print("=" * 70)

    results_batch, lrs = research_learning_rates(
        X_train, y_train, X_val, y_val, X_test, y_test,
        method="batch", epochs=EPOCHS
    )

    results_sgd, _ = research_learning_rates(
        X_train, y_train, X_val, y_val, X_test, y_test,
        method="sgd", epochs=EPOCHS
    )

    print("\nBatch GD rezultatai:")
    for r in results_batch:
        print(
            f"η={r['learning_rate']:.2f} | best_epoch={r['best_epoch']:3d} | "
            f"val_err={r['best_val_err']:.6f} | val_acc={r['best_val_acc']:.4f} | "
            f"test_acc={r['test_acc']:.4f}"
        )

    print("\nSGD rezultatai:")
    for r in results_sgd:
        print(
            f"η={r['learning_rate']:.2f} | best_epoch={r['best_epoch']:3d} | "
            f"val_err={r['best_val_err']:.6f} | val_acc={r['best_val_acc']:.4f} | "
            f"test_acc={r['test_acc']:.4f}"
        )

    plot_lr_comparison(
        results_batch, results_sgd, lrs,
        "rezultatai/3_mokymosi_greicio_palyginimas.png"
    )

    plot_batch_vs_sgd_comparison(
        batch_default,
        sgd_default,
        "rezultatai/4_paketinis_pries_stochastini.png"
    )

    epochs_range = range(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs_range, batch_default["train_errors"], "b-", label="Batch mokymo", linewidth=1.2)
    axes[0].plot(epochs_range, batch_default["val_errors"], "b--", label="Batch validavimo", linewidth=1.2)
    axes[0].plot(epochs_range, sgd_default["train_errors"], "r-", label="SGD mokymo", linewidth=1.2)
    axes[0].plot(epochs_range, sgd_default["val_errors"], "r--", label="SGD validavimo", linewidth=1.2)
    axes[0].set_xlabel("Epocha")
    axes[0].set_ylabel("MSE paklaida")
    axes[0].set_title("Paklaida: Batch GD vs SGD")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs_range, batch_default["train_accuracies"], "b-", label="Batch mokymo", linewidth=1.2)
    axes[1].plot(epochs_range, batch_default["val_accuracies"], "b--", label="Batch validavimo", linewidth=1.2)
    axes[1].plot(epochs_range, sgd_default["train_accuracies"], "r-", label="SGD mokymo", linewidth=1.2)
    axes[1].plot(epochs_range, sgd_default["val_accuracies"], "r--", label="SGD validavimo", linewidth=1.2)
    axes[1].set_xlabel("Epocha")
    axes[1].set_ylabel("Tikslumas")
    axes[1].set_title("Tikslumas: Batch GD vs SGD")
    axes[1].set_ylim([0, 1.05])
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("rezultatai/5_paketinis_ir_stochastinis_epochos.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("Grafikas išsaugotas: rezultatai/5_paketinis_ir_stochastinis_epochos.png")

    all_results = results_batch + results_sgd
    best_result = choose_best_result(all_results)

    best_y_pred, best_test_err, best_test_acc = test_neuron(
        X_test, y_test,
        best_result["best_weights"],
        best_result["best_bias"]
    )

    print("\n" + "=" * 70)
    print("GERIAUSIAS MODELIS IŠ VISŲ EKSPERIMENTŲ")
    print("=" * 70)
    print(f"Metodas: {best_result['method']}")
    print(f"Bendras mokymo epochų skaičius: {best_result['epochs']}")
    print(f"Geriausia epocha: {best_result['best_epoch']}")
    print("\nSvoriai:")
    for i, w in enumerate(best_result["best_weights"], start=1):
        print(f"  w{i} = {w:.8f}")
    print(f"  b  = {best_result['best_bias']:.8f}")

    print("\nRezultatai geriausioje epochoje:")
    print(f"  Mokymo paklaida:       {best_result['best_train_err']:.6f}")
    print(f"  Validavimo paklaida:   {best_result['best_val_err']:.6f}")
    print(f"  Mokymo tikslumas:      {best_result['best_train_acc']:.4f}")
    print(f"  Validavimo tikslumas:  {best_result['best_val_acc']:.4f}")

    print("\nTestavimo rezultatai:")
    print(f"  Testavimo paklaida:    {best_test_err:.6f}")
    print(f"  Testavimo tikslumas:   {best_test_acc:.4f}")
    print(f"  Mokymo laikas:         {best_result['time']:.4f}s")

    y_pred_class = np.round(best_y_pred).astype(int)
    print("\nPirmos 20 testavimo prognozių:")
    for i in range(min(20, len(y_test))):
        mark = "✓" if y_pred_class[i] == int(y_test[i]) else "✗"
        print(
            f"{i+1:3d}: true={int(y_test[i])}, pred={y_pred_class[i]}, "
            f"prob={best_y_pred[i]:.4f} {mark}"
        )

    save_test_predictions_csv(
        X_test, y_test, best_y_pred,
        "rezultatai/geriausio_modelio_testavimo_prognozes.csv"
    )

    save_experiment_summary_csv(
        all_results,
        "rezultatai/visu_eksperimentu_suvestine.csv"
    )

    print("\nVisi rezultatai ir grafikai išsaugoti aplanke: rezultatai/")


if __name__ == "__main__":
    main()
