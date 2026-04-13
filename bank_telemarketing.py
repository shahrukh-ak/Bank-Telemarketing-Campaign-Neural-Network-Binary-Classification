"""
Bank Telemarketing Campaign – Neural Network Binary Classification
==================================================================
Predicts whether a customer will subscribe to a term deposit based on
telemarketing data. Builds and compares a baseline Sequential model
and an advanced model with dropout regularisation, then tunes
hyperparameters with Keras Tuner RandomSearch.

Dataset: bank-full.csv  (semicolon-separated)
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
import keras_tuner as kt
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import f1_score


RANDOM_STATE = 1502


# ── Data Loading and Exploration ──────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """Load the bank marketing dataset."""
    df = pd.read_csv(filepath, sep=";")
    print(f"Shape: {df.shape}")
    print(df.info())
    return df


# ── EDA ───────────────────────────────────────────────────────────────────────

def eda(df: pd.DataFrame):
    """Summary statistics and numeric histograms."""
    print("\nSummary Statistics:")
    print(df.describe().to_string())

    df.hist(figsize=(10, 10))
    plt.tight_layout()
    plt.savefig("feature_distributions.png", dpi=150)
    plt.show()
    print("Saved: feature_distributions.png")

    class_counts = df["y"].value_counts()
    print(f"\nClass distribution:\n{class_counts.to_string()}")
    print("Note: dataset is imbalanced. Precision-Recall AUC is the primary metric.")


# ── Preprocessing ─────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> tuple:
    """
    One-hot encode categorical features, standardise numeric features,
    convert target to binary, and produce an 80/20 train/test split.
    """
    encoder = OneHotEncoder()
    encoded = encoder.fit_transform(
        df.drop("y", axis=1).select_dtypes(include="object")
    ).toarray()

    scaler  = StandardScaler()
    scaled  = scaler.fit_transform(df.select_dtypes(include="number"))

    X = np.concatenate([scaled, encoded], axis=1)
    y = df["y"].apply(lambda v: 1 if v == "yes" else 0).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Train: {len(y_train)} | Test: {len(y_test)}")
    return X_train, X_test, y_train, y_test


# ── Model Utilities ───────────────────────────────────────────────────────────

def compile_model(model):
    """Compile with Adam, binary cross-entropy, and Precision/Recall/PR-AUC."""
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(curve="PR", name="auc_pr"),
        ],
    )
    return model


def evaluate_f1(model, X_test, y_test, label: str = ""):
    """Print F1 score on the test set."""
    y_pred = (model.predict(X_test).ravel() > 0.5).astype(int)
    f1 = f1_score(y_test, y_pred)
    print(f"\n{label} F1 Score: {f1:.4f}")
    return f1


def plot_training_curves(history, label: str = ""):
    """Plot loss, precision, recall, and AUC-PR over training epochs."""
    metrics = ["loss", "precision", "recall", "auc_pr"]
    titles  = ["Loss", "Precision", "Recall", "AUC-PR"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for ax, metric, title in zip(axes.flatten(), metrics, titles):
        ax.plot(history.history.get(metric, []), label="Train")
        val_key = f"val_{metric}"
        if val_key in history.history:
            ax.plot(history.history[val_key], label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()

    plt.suptitle(f"{label} Training History", fontsize=13)
    plt.tight_layout()
    fname = f"training_history_{label.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150)
    plt.show()
    print(f"Saved: {fname}")


# ── Baseline Model ────────────────────────────────────────────────────────────

def build_baseline(input_dim: int) -> tf.keras.Sequential:
    """
    Two-layer Sequential model:
    Dense(10, relu) -> Dense(1, sigmoid)
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(10, activation="relu", input_shape=(input_dim,)),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    return compile_model(model)


# ── Advanced Model ────────────────────────────────────────────────────────────

def build_advanced(input_dim: int) -> tf.keras.Sequential:
    """
    Four-layer architecture with progressive width reduction and dropout:
    Dense(128) -> Dropout(0.5) -> Dense(64) -> Dropout(0.5) -> Dense(32) -> Dense(1)
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation="relu", input_shape=(input_dim,)),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    return compile_model(model)


# ── Keras Tuner ───────────────────────────────────────────────────────────────

def model_builder(hp, input_dim: int):
    """Model builder function for Keras Tuner RandomSearch."""
    units       = hp.Int("units",        min_value=64, max_value=512, step=64)
    dropout     = hp.Float("dropout",    min_value=0.0, max_value=0.5, step=0.1)
    learning_rate = hp.Choice("lr",      values=[1e-2, 1e-3, 1e-4])

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(units, activation="relu", input_shape=(input_dim,)),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="auc_pr")],
    )
    return model


def run_hyperparameter_search(X_train, y_train, X_test, y_test, input_dim: int):
    """Run Keras Tuner RandomSearch to find optimal hyperparameters."""
    tuner = kt.RandomSearch(
        lambda hp: model_builder(hp, input_dim),
        objective=kt.Objective("val_auc_pr", direction="max"),
        max_trials=10,
        executions_per_trial=3,
        directory="kt_results",
        project_name="bank_telemarketing",
    )
    tuner.search(X_train, y_train, epochs=20,
                 validation_data=(X_test, y_test), verbose=0)

    best_hps = tuner.get_best_hyperparameters(1)[0]
    print(f"\nBest hyperparameters: units={best_hps.get('units')}, "
          f"dropout={best_hps.get('dropout')}, lr={best_hps.get('lr')}")
    return tuner, best_hps


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_PATH = "bank-full.csv"

    df = load_data(DATA_PATH)
    eda(df)

    X_train, X_test, y_train, y_test = preprocess(df)
    input_dim = X_train.shape[1]

    baseline = build_baseline(input_dim)
    history_base = baseline.fit(
        X_train, y_train, epochs=10, batch_size=32,
        validation_data=(X_test, y_test), verbose=0
    )
    evaluate_f1(baseline, X_test, y_test, label="Baseline")
    plot_training_curves(history_base, label="Baseline")

    advanced = build_advanced(input_dim)
    history_adv = advanced.fit(
        X_train, y_train, epochs=20, batch_size=32,
        validation_data=(X_test, y_test), verbose=0
    )
    evaluate_f1(advanced, X_test, y_test, label="Advanced")
    plot_training_curves(history_adv, label="Advanced")

    run_hyperparameter_search(X_train, y_train, X_test, y_test, input_dim)
