# Bank Telemarketing Campaign – Neural Network Binary Classification

Predicts whether a bank customer will subscribe to a term deposit following a telemarketing call. The project builds a baseline Sequential neural network, improves it with an advanced dropout-regularised architecture, and applies Keras Tuner RandomSearch for systematic hyperparameter optimisation.

## Business Context

Telemarketing campaigns have a low base conversion rate, making it expensive to contact every customer. A reliable subscription predictor allows the marketing team to concentrate calls on high-probability subscribers, improving campaign ROI.

## Dataset

`bank-full.csv` (semicolon-separated) contains over 45,000 customer contact records from a Portuguese bank. Features include age, job, marital status, education, balance, contact type, and previous campaign outcomes. The binary target `y` indicates whether the customer subscribed (`yes`/`no`).

The dataset is heavily imbalanced towards `no` subscriptions. Precision-Recall AUC is therefore used as the primary evaluation metric alongside F1 score.

## Methodology

**Preprocessing:** Categorical features are one-hot encoded with `OneHotEncoder`. Numeric features are standardised with `StandardScaler`. The target is mapped to binary (yes=1, no=0). 80/20 train/test split with `random_state=1502`.

**Baseline Model:** Dense(10, ReLU) -> Dense(1, Sigmoid). Trained for 10 epochs.

**Advanced Model:** Dense(128) -> Dropout(0.5) -> Dense(64) -> Dropout(0.5) -> Dense(32) -> Dense(1, Sigmoid). Trained for 20 epochs.

**Hyperparameter Search:** Keras Tuner RandomSearch over units (64-512, step 64), dropout rate (0-0.5, step 0.1), and learning rate (1e-2, 1e-3, 1e-4). Objective: maximise validation PR-AUC.

**Evaluation:** F1 score on the test set and training curve plots (Loss, Precision, Recall, AUC-PR) for each model.

## Project Structure

```
17_bank_telemarketing_tensorflow/
├── bank_telemarketing.py  # Full pipeline
├── requirements.txt
└── README.md
```

## Requirements

```
pandas
numpy
matplotlib
scikit-learn
tensorflow
keras-tuner
```

Install with:

```bash
pip install -r requirements.txt
```

## Usage

Place `bank-full.csv` in the same directory and run:

```bash
python bank_telemarketing.py
```

Outputs: `feature_distributions.png`, `training_history_baseline.png`, `training_history_advanced.png`, and printed F1 scores and best hyperparameters.
