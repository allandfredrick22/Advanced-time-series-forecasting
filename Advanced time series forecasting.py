"""
time_series_project.py

Advanced Time Series Forecasting with Deep Learning: LSTM Optimization and Explainability
Single-file production-quality pipeline.

Outputs saved to ./outputs/
"""

import os
import time
import json
import math
import random
from dataclasses import dataclass
from typing import Tuple, Dict, Any, List

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import optuna

# For reproducibility
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import shap

# ------------------------
# Configuration / Globals
# ------------------------
OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

# ------------------------
# Utility functions
# ------------------------
def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

def mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom = np.where(np.abs(y_true) < 1e-8, 1.0, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

def skill_score_rmse(v_model_rmse, v_naive_rmse):
    # Skill score: 1 - RMSE_model / RMSE_naive; higher is better; 0 means equal to naive
    with np.errstate(divide='ignore', invalid='ignore'):
        return float(1.0 - (v_model_rmse / (v_naive_rmse + 1e-12)))

# ------------------------
# PART 1: Dataset generation
# ------------------------
def generate_multivariate_series(n_steps=3000, freq=24, n_features=3, seed=SEED) -> pd.DataFrame:
    """
    Create a synthetic multivariate non-stationary time series with:
      - trend (piecewise linear)
      - multiple seasonalities (daily + weekly)
      - interactions between features
      - regime shifts (coeff changes)
      - heteroscedastic noise
    Returns a pandas DataFrame with datetime index and columns: ['y', 'x1', 'x2', ...]
    """
    np.random.seed(seed)
    t = np.arange(n_steps)
    index = pd.date_range("2018-01-01", periods=n_steps, freq="H")  # hourly data

    # Trend: piecewise linear (regime shift at 40% and 75%)
    trend = np.piecewise(t, [t < 0.4*n_steps, (t >= 0.4*n_steps) & (t < 0.75*n_steps), t >= 0.75*n_steps],
                         [lambda x: 0.001*x, lambda x: 0.0005*x + 0.2*(x - 0.4*n_steps), lambda x: -0.0002*x + 0.5*(x - 0.75*n_steps)])

    # Seasonality: daily + weekly + long-term low-frequency
    daily = 2.0 * np.sin(2*np.pi * t / 24.0)  # daily cycle
    weekly = 0.8 * np.sin(2*np.pi * t / (24*7))  # weekly
    low_freq = 0.5 * np.sin(2*np.pi * t / (24*180))  # half-year-ish

    # External features x1, x2 with their own seasonalities and noise
    x1 = 1.5 * np.sin(2*np.pi * t / 24) + 0.3 * np.random.randn(n_steps)  # correlated with daily
    x2 = 0.6 * np.cos(2*np.pi * t / (24*7)) + 0.5 * np.random.randn(n_steps)  # weekly-ish
    x3 = 0.2 * np.sin(2*np.pi * t / 12) + 0.1 * np.random.randn(n_steps)  # shorter cycle

    # Heteroscedastic noise (higher noise after regime change)
    noise_scale = 0.3 + 0.5 * (t > 0.6*n_steps).astype(float)
    noise = noise_scale * np.random.randn(n_steps)

    # Interactions and regime-dependent coefficients
    coeff1 = np.where(t < 0.5*n_steps, 1.0, 0.6)  # change effect of x1 after halfway
    coeff2 = np.where(t < 0.8*n_steps, 0.8, 1.4)  # change effect of x2 near end

    # Construct target y as combination
    y = trend + daily + weekly*0.5 + low_freq*0.3 + coeff1 * x1 + coeff2 * x2 * 0.5 + 0.2 * x3 + noise

    df = pd.DataFrame(index=index)
    df['y'] = y
    df['x1'] = x1
    df['x2'] = x2
    df['x3'] = x3

    # Add an engineered interaction column
    df['x1_x2'] = df['x1'] * df['x2'] * 0.1

    # Introduce occasional abrupt shocks (outliers/regime events)
    for shock_time in [int(n_steps*0.15), int(n_steps*0.5), int(n_steps*0.85)]:
        width = 8
        df.iloc[shock_time:shock_time+width, df.columns.get_loc('y')] += np.linspace(2.0, -1.0, width)

    return df

# ------------------------
# PART 1: Preprocessing pipeline
# ------------------------
@dataclass
class PreprocessingConfig:
    scaler_type: str = "Standard"  # "Standard" or "MinMax"
    differencing: bool = False
    seq_len: int = 48  # default sequence length for LSTM
    step: int = 1  # step between windows
    test_size: float = 0.1
    val_size: float = 0.1

class Preprocessor:
    def __init__(self, config: PreprocessingConfig):
        self.config = config
        self.scaler = None
        self.feature_columns = None
        self.target_col = 'y'

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_proc = df.copy()
        # Optionally differencing to remove strong trend (controlled experiment)
        if self.config.differencing:
            df_proc[self.target_col] = df_proc[self.target_col].diff().fillna(0.0)

        # Fit scaler
        self.feature_columns = list(df_proc.columns)  # scale all columns
        if self.config.scaler_type == "Standard":
            self.scaler = StandardScaler()
        else:
            self.scaler = MinMaxScaler()
        df_proc[self.feature_columns] = self.scaler.fit_transform(df_proc[self.feature_columns])
        return df_proc

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_proc = df.copy()
        if self.config.differencing:
            df_proc[self.target_col] = df_proc[self.target_col].diff().fillna(0.0)
        df_proc[self.feature_columns] = self.scaler.transform(df_proc[self.feature_columns])
        return df_proc

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        # invert scaling only for target column
        if self.config.scaler_type == "Standard":
            mean = self.scaler.mean_[self.feature_columns.index(self.target_col)]
            scale = np.sqrt(self.scaler.var_[self.feature_columns.index(self.target_col)])
            return y_scaled * scale + mean
        else:
            min_ = self.scaler.data_min_[self.feature_columns.index(self.target_col)]
            max_ = self.scaler.data_max_[self.feature_columns.index(self.target_col)]
            return y_scaled * (max_ - min_) + min_

    def create_windows(self, df: pd.DataFrame, seq_len: int = None, step: int = None
                      ) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
        seq_len = seq_len or self.config.seq_len
        step = step or self.config.step
        Xs, ys = [], []
        timestamps = []
        arr = df[self.feature_columns].values
        idx = df.index
        for start in range(0, len(df) - seq_len, step):
            end = start + seq_len
            Xs.append(arr[start:end, :])
            # predict next time-step's target (one-step ahead)
            ys.append(arr[end, self.feature_columns.index(self.target_col)])
            timestamps.append(idx[end])
        return np.array(Xs), np.array(ys), timestamps

    def train_val_test_split(self, X, y, timestamps):
        n = len(X)
        test_n = max(1, int(n * self.config.test_size))
        val_n = max(1, int(n * self.config.val_size))
        train_n = n - val_n - test_n
        X_train, y_train = X[:train_n], y[:train_n]
        X_val, y_val = X[train_n:train_n+val_n], y[train_n:train_n+val_n]
        X_test, y_test = X[train_n+val_n:], y[train_n+val_n:]
        t_train, t_val, t_test = timestamps[:train_n], timestamps[train_n:train_n+val_n], timestamps[train_n+val_n:]
        return (X_train, y_train, t_train), (X_val, y_val, t_val), (X_test, y_test, t_test)

# ------------------------
# PART 2: Baseline SARIMAX (rolling CV)
# ------------------------
def rolling_forecast_sarimax(df: pd.DataFrame, exog_cols: List[str], p=1,d=0,q=1, seasonal_order=(0,0,0,0),
                             n_splits=5, initial_train_size=None):
    """
    Walk-forward (rolling) forecast using SARIMAX with exogenous features.
    Returns per-fold predictions and metrics aggregated.
    """
    n = len(df)
    if initial_train_size is None:
        initial_train_size = int(n * 0.6)

    fold_size = int((n - initial_train_size) / n_splits)
    preds = []
    trues = []
    naive_preds = []
    folds_info = []
    for fold in range(n_splits):
        train_end = initial_train_size + fold * fold_size
        test_end = train_end + fold_size
        if test_end > n:
            test_end = n
        train_df = df.iloc[:train_end]
        test_df = df.iloc[train_end:test_end]

        model = sm.tsa.statespace.SARIMAX(train_df['y'], exog=train_df[exog_cols],
                                          order=(p,d,q), seasonal_order=seasonal_order,
                                          enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False)
        exog_forecast = test_df[exog_cols]
        forecast_res = res.get_forecast(steps=len(test_df), exog=exog_forecast)
        yhat = forecast_res.predicted_mean
        preds.extend(yhat.tolist())
        trues.extend(test_df['y'].tolist())
        # naive baseline: last observed value in train as forecast (persist)
        last_train = train_df['y'].iloc[-1]
        naive_preds.extend([last_train] * len(test_df))

        folds_info.append({
            "fold": fold,
            "train_end": train_end,
            "test_len": len(test_df)
        })

    preds = np.array(preds)
    trues = np.array(trues)
    naive_preds = np.array(naive_preds)

    metrics = {
        "RMSE": rmse(trues, preds),
        "MAE": mean_absolute_error(trues, preds),
        "MAPE": mape(trues, preds),
    }
    naive_metrics = {
        "RMSE": rmse(trues, naive_preds),
        "MAE": mean_absolute_error(trues, naive_preds),
        "MAPE": mape(trues, naive_preds),
    }
    metrics['Skill_RMSE'] = skill_score_rmse(metrics['RMSE'], naive_metrics['RMSE'])
    return metrics, naive_metrics, preds, trues, folds_info

# ------------------------
# PART 3: LSTM with Optuna optimization
# ------------------------
def build_lstm_model(input_shape, n_layers=2, units=64, dropout=0.2, bidirectional=False, optimizer_name='adam', lr=1e-3):
    model = keras.Sequential()
    for i in range(n_layers):
        return_sequences = (i < n_layers - 1)
        if i == 0:
            in_args = {"input_shape": input_shape}
        else:
            in_args = {}
        lstm_layer = layers.LSTM(units, return_sequences=return_sequences, **in_args)
        if bidirectional:
            model.add(layers.Bidirectional(lstm_layer))
        else:
            model.add(lstm_layer)
        if dropout and dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation='linear'))

    # Optimizer selection
    if optimizer_name == 'adam':
        opt = keras.optimizers.Adam(learning_rate=lr)
    elif optimizer_name == 'adamw':
        opt = keras.optimizers.Adam(learning_rate=lr)  # Keras has AdamW in tf 2.9+; fallback to Adam
    elif optimizer_name == 'rmsprop':
        opt = keras.optimizers.RMSprop(learning_rate=lr)
    elif optimizer_name == 'sgd':
        opt = keras.optimizers.SGD(learning_rate=lr)
    else:
        opt = keras.optimizers.Adam(learning_rate=lr)

    model.compile(optimizer=opt, loss='mse', metrics=['mae'])
    return model

def lstm_train_and_eval(X_train, y_train, X_val, y_val, X_test, y_test, hyperparams, max_epochs=50, callbacks=None):
    """
    Train LSTM with given hyperparams. Returns trained model and evaluation metrics on test set.
    """
    input_shape = X_train.shape[1:]  # (seq_len, n_features)
    model = build_lstm_model(input_shape,
                             n_layers=hyperparams['n_layers'],
                             units=hyperparams['units'],
                             dropout=hyperparams['dropout'],
                             bidirectional=hyperparams.get('bidirectional', False),
                             optimizer_name=hyperparams['optimizer'],
                             lr=hyperparams['lr'])
    batch_size = hyperparams['batch_size']
    epochs = hyperparams['epochs']

    es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=0)

    start_time = time.time()
    history = model.fit(X_train, y_train,
                        validation_data=(X_val, y_val),
                        epochs=epochs,
                        batch_size=batch_size,
                        callbacks=[es] + (callbacks or []),
                        verbose=0)
    train_time = time.time() - start_time

    y_pred_test = model.predict(X_test).flatten()
    # inverse transform target if needed will be handled by preprocessor outside
    metrics = {
        "RMSE": rmse(y_test, y_pred_test),
        "MAE": mean_absolute_error(y_test, y_pred_test),
        "MAPE": mape(y_test, y_pred_test)
    }
    return model, history, metrics, train_time, y_pred_test

# ------------------------
# Optuna objective
# ------------------------
def optuna_objective(trial, X_train, y_train, X_val, y_val, X_test, y_test):
    # Search space
    n_layers = trial.suggest_int('n_layers', 1, 3)
    units = trial.suggest_categorical('units', [16, 32, 64, 128, 256])
    dropout = trial.suggest_float('dropout', 0.0, 0.5)
    lr = trial.suggest_loguniform('lr', 1e-5, 1e-2)
    optimizer = trial.suggest_categorical('optimizer', ['adam', 'rmsprop', 'sgd'])
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    epochs = trial.suggest_int('epochs', 20, 80)
    bidir = trial.suggest_categorical('bidirectional', [False, True])
    # sequence length is controlled outside: for simplicity in optuna we'll keep seq_len fixed for the trial
    hyperparams = {
        'n_layers': n_layers,
        'units': units,
        'dropout': dropout,
        'lr': lr,
        'optimizer': optimizer,
        'batch_size': batch_size,
        'epochs': epochs,
        'bidirectional': bidir
    }
    model, history, metrics, train_time, y_pred_test = lstm_train_and_eval(X_train, y_train, X_val, y_val, X_test, y_test, hyperparams)
    # objective minimize validation RMSE from metrics computed on validation set (we'll compute on val)
    # But lstm_train_and_eval returned test metrics; compute val rmse from history predictions if needed.
    # To keep it simple: evaluate model on validation set now:
    y_val_pred = model.predict(X_val).flatten()
    val_rmse = rmse(y_val, y_val_pred)
    trial.set_user_attr("train_time", train_time)
    trial.set_user_attr("final_val_rmse", val_rmse)
    trial.set_user_attr("hyperparams", hyperparams)
    return val_rmse

# ------------------------
# PART 4: SHAP Explainability utils
# ------------------------
def compute_shap_for_model(model, X_background, X_test_samples):
    """
    Use SHAP DeepExplainer for the TF/Keras model. Returns shap_values for the test samples.
    """
    # SHAP sometimes requires a small background set
    if isinstance(X_background, np.ndarray) and X_background.shape[0] > 100:
        background = X_background[np.random.choice(X_background.shape[0], 100, replace=False)]
    else:
        background = X_background

    # Wrap model prediction function for shap
    try:
        explainer = shap.DeepExplainer(model, background)
        shap_values = explainer.shap_values(X_test_samples)
        # shap_values for a regression single-output model is a list with one array
        if isinstance(shap_values, list):
            shap_values = shap_values[0]
    except Exception as e:
        # Fallback to KernelExplainer (slower)
        print("DeepExplainer failed, falling back to KernelExplainer:", e)
        f = lambda x: model.predict(x).flatten()
        explainer = shap.KernelExplainer(f, background)
        shap_values = explainer.shap_values(X_test_samples, nsamples=200)
    return shap_values  # shape: (n_samples, seq_len, n_features)

# ------------------------
# PART 5: Final comparison reporting helpers
# ------------------------
def summarize_and_save_comparison(comparisons: pd.DataFrame):
    comparisons.to_csv(os.path.join(OUTPUT_DIR, "model_comparison.csv"), index=False)
    print("\nFinal model comparison table:\n")
    print(comparisons.to_string(index=False))

# ------------------------
# Main execution pipeline
# ------------------------
def main():
    # 1) Generate data
    df = generate_multivariate_series(n_steps=3000)
    df.to_csv(os.path.join(OUTPUT_DIR, "synthetic_series.csv"))
    print("Generated dataset saved to outputs/synthetic_series.csv")
    print(df.head())

    # 2) Preprocess
    config = PreprocessingConfig(scaler_type="Standard", differencing=False, seq_len=48, step=1, test_size=0.12, val_size=0.12)
    preproc = Preprocessor(config)
    df_scaled = preproc.fit_transform(df)
    X, y, timestamps = preproc.create_windows(df_scaled, seq_len=config.seq_len, step=config.step)
    (X_train, y_train, t_train), (X_val, y_val, t_val), (X_test, y_test, t_test) = preproc.train_val_test_split(X, y, timestamps)
    print(f"Windowed data shapes: X_train {X_train.shape}, X_val {X_val.shape}, X_test {X_test.shape}")

    # Save a sample of the processed dataset for reproducibility
    pd.DataFrame(X_train.reshape((X_train.shape[0], -1))).iloc[:10, :10].to_csv(os.path.join(OUTPUT_DIR, "processed_sample.csv"))

    # 3) Baseline SARIMAX with rolling CV (use exogenous columns from original df)
    exog_cols = ['x1', 'x2', 'x3', 'x1_x2']
    # For SARIMAX use unscaled raw df (better interpretability)
    baseline_metrics, naive_metrics, preds, trues, folds_info = rolling_forecast_sarimax(df, exog_cols, p=2, d=0, q=2, seasonal_order=(1,0,1,24), n_splits=6)
    print("\nBaseline SARIMAX metrics:")
    print(json.dumps(baseline_metrics, indent=2))
    print("Naive baseline metrics:")
    print(json.dumps(naive_metrics, indent=2))

    # 4) LSTM hyperparameter optimization (Optuna)
    # For faster experiments during development you can reduce n_trials; here we keep moderate.
    # We'll optimize using the current train/val/test split. To be proper, you'd do nested CV.
    # Build small validation test sample for Optuna objective (we will pass arrays)
    # Note: input shape (samples, seq_len, n_features)
    X_train_o = X_train
    X_val_o = X_val
    X_test_o = X_test
    y_train_o = y_train
    y_val_o = y_val
    y_test_o = y_test

    def objective(trial):
        return optuna_objective(trial, X_train_o, y_train_o, X_val_o, y_val_o, X_test_o, y_test_o)

    study = optuna.create_study(direction="minimize", study_name="lstm_opt")
    n_trials = 18  # moderate; change to 50-100 for fuller search
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print("\nOptuna best trial:")
    best_trial = study.best_trial
    print(" Value (val_rmse):", best_trial.value)
    print(" Params:")
    print(best_trial.params)

    # Collect study summary and plots (Optuna has plotting functions but we will save a simple json)
    with open(os.path.join(OUTPUT_DIR, "optuna_best_params.json"), "w") as f:
        json.dump({"value": best_trial.value, "params": best_trial.params}, f, indent=2)

    # 5) Retrain best model on train+val and evaluate on test
    # Combine train and val for final training
    X_train_full = np.concatenate([X_train, X_val], axis=0)
    y_train_full = np.concatenate([y_train, y_val], axis=0)
    # Use best hyperparams; add epochs choice if not present
    best_hyperparams = {
        'n_layers': best_trial.params.get('n_layers', 2),
        'units': best_trial.params.get('units', 64),
        'dropout': best_trial.params.get('dropout', 0.2),
        'lr': best_trial.params.get('lr', 1e-3),
        'optimizer': best_trial.params.get('optimizer', 'adam'),
        'batch_size': best_trial.params.get('batch_size', 64),
        'epochs': best_trial.params.get('epochs', 40),
        'bidirectional': best_trial.params.get('bidirectional', False)
    }
    print("\nRetraining best LSTM on train+val and evaluating on test...")
    model, history, lstm_metrics, train_time, y_pred_test = lstm_train_and_eval(X_train_full, y_train_full, X_test, y_test, X_test, y_test, best_hyperparams)
    print("LSTM test metrics:", lstm_metrics)
    print(f"Training time (s): {train_time:.2f}")

    # Inverse-scaling predictions/targets (we scaled everything including y). We need to transform back to original scale.
    # We'll inverse transform using preproc. y_test is scaled; inverse transform to original units
    y_test_orig = preproc.inverse_transform_target(y_test)
    y_pred_orig = preproc.inverse_transform_target(y_pred_test)

    # Baseline naive metrics on test (persistence using previous last observed value from training end)
    last_train_val_y = preproc.inverse_transform_target(np.concatenate([y_train, y_val])[-1])
    naive_pred_vec = np.array([last_train_val_y] * len(y_test_orig))
    naive_rmse_test = rmse(y_test_orig, naive_pred_vec)

    # Compute skill score for LSTM vs naive
    lstm_rmse_orig = rmse(y_test_orig, y_pred_orig)
    lstm_skill = skill_score_rmse(lstm_rmse_orig, naive_rmse_test)

    # 6) Explainability: compute SHAP values for 3 selected test time points
    # Choose 3 distinct indices (start, mid, end)
    n_test = X_test.shape[0]
    sample_indices = [int(n_test*0.05), int(n_test*0.5), int(n_test*0.95)]
    sample_indices = [i for i in sample_indices if 0 <= i < n_test]
    X_background = X_train_full[np.random.choice(X_train_full.shape[0], min(200, X_train_full.shape[0]), replace=False)]
    X_test_samples = X_test[sample_indices]
    print("Computing SHAP values for sample test indices:", sample_indices)
    shap_values = compute_shap_for_model(model, X_background, X_test_samples)  # shape: (n_samples, seq_len, n_features)
    # Save shap arrays
    np.save(os.path.join(OUTPUT_DIR, "shap_values.npy"), shap_values)
    np.save(os.path.join(OUTPUT_DIR, "X_test_samples.npy"), X_test_samples)
    np.save(os.path.join(OUTPUT_DIR, "sample_indices.npy"), np.array(sample_indices))

    # For plotting interpretability we aggregate across timesteps for each feature (absolute contribution)
    feature_names = preproc.feature_columns
    figs = []
    for i, idx in enumerate(sample_indices):
        sv = shap_values[i]  # shape (seq_len, n_features)
        # Sum absolute across time to get per-feature importance for that sample
        per_feature_importance = np.sum(np.abs(sv), axis=0)
        # Normalize for plotting
        per_feature_importance_norm = per_feature_importance / (np.sum(per_feature_importance) + 1e-12)
        fig, ax = plt.subplots(figsize=(8,4))
        sns.barplot(x=feature_names, y=per_feature_importance_norm, ax=ax)
        ax.set_title(f"SHAP Feature Attribution (aggregated over sequence) for test sample idx {idx}")
        ax.set_ylabel("Normalized sum(|SHAP|)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        fig_path = os.path.join(OUTPUT_DIR, f"shap_feature_attr_sample_{i}.png")
        fig.savefig(fig_path)
        plt.close(fig)
        print("Saved:", fig_path)

        # Also show a heatmap across time x features to show when contributions occurred
        fig2, ax2 = plt.subplots(figsize=(10,4))
        sns.heatmap(sv.T, ax=ax2, yticklabels=feature_names, cmap='coolwarm', center=0)
        ax2.set_title(f"SHAP values over time (features x timesteps) for sample idx {idx}")
        ax2.set_xlabel("timestep (sequence)")
        plt.tight_layout()
        fig2_path = os.path.join(OUTPUT_DIR, f"shap_heatmap_sample_{i}.png")
        fig2.savefig(fig2_path)
        plt.close(fig2)
        print("Saved:", fig2_path)
        figs.append((fig_path, fig2_path))

    # 7) Final comparison table
    comparisons = pd.DataFrame([
        {
            "Model": "SARIMAX (rolling CV)",
            "RMSE": baseline_metrics['RMSE'],
            "MAE": baseline_metrics['MAE'],
            "MAPE": baseline_metrics['MAPE'],
            "Skill Score": baseline_metrics['Skill_RMSE'],
            "Training Time (s)": float('nan'),
            "Complexity": "Low/Med"
        },
        {
            "Model": "Naive (persistence)",
            "RMSE": naive_metrics['RMSE'],
            "MAE": naive_metrics['MAE'],
            "MAPE": naive_metrics['MAPE'],
            "Skill Score": 0.0,
            "Training Time (s)": 0.0,
            "Complexity": "Very low"
        },
        {
            "Model": "Optimized LSTM",
            "RMSE": lstm_rmse_orig,
            "MAE": lstm_metrics['MAE'],
            "MAPE": lstm_metrics['MAPE'],
            "Skill Score": lstm_skill,
            "Training Time (s)": train_time,
            "Complexity": "High (NN; Tuned)"
        }
    ])
    summarize_and_save_comparison(comparisons)

    # 8) Save model summary & optuna study
    model.save(os.path.join(OUTPUT_DIR, "best_lstm_model.h5"))
    with open(os.path.join(OUTPUT_DIR, "lstm_metrics.json"), "w") as f:
        json.dump({"lstm_metrics_scaled": lstm_metrics, "lstm_rmse_orig": lstm_rmse_orig, "lstm_skill": lstm_skill, "train_time_s": train_time}, f, indent=2)

    # Save optuna study as dataframe
    trials_df = study.trials_dataframe()
    trials_df.to_csv(os.path.join(OUTPUT_DIR, "optuna_trials.csv"), index=False)
    print("\nAll outputs saved to", OUTPUT_DIR)

if __name__ == "__main__":
    main()
