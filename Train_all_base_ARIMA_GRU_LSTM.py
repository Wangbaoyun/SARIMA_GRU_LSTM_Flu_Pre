# sarima_gru_lstm_fast.py
# Python 3.10

import warnings
warnings.filterwarnings("ignore")

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch.utils.data import Dataset, DataLoader


# =========================
# 1. 配置
# =========================

DATA_DIR = Path("before2020")
RESULT_DIR = Path("Result")
TARGET_COLS = ["INF_A", "INF_B"]


TRAIN_RATIO = 0.9
SEASONAL_PERIOD = 52

P_RANGE = [0, 1]
D_RANGE = [1]
Q_RANGE = [0, 1]

SP_RANGE = [0, 1]
SD_RANGE = [1]
SQ_RANGE = [0, 1]

N_JOBS = -1
MAXITER = 200

LOOK_BACK = 6
BATCH_SIZE = 8
EPOCHS = 500
LR = 1e-3

BASE_PATIENCE = 30
MAX_PATIENCE = 80
DELTA_WINDOW = 20
MIN_DELTA_FACTOR = 0.1

HIDDEN_SIZE = 8
NUM_LAYERS = 1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

np.random.seed(42)
torch.manual_seed(42)

if DEVICE == "cuda":
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = True


# =========================
# 2. 数据读取
# =========================

def load_data(csv_path, country, target_col):
    df = pd.read_csv(csv_path)

    if "COUNTRY_AREA_TERRITORY" in df.columns:
        # 每个国家一个 csv 时，通常不需要再筛选；若文件中包含对应国家名称则筛选。
        mask = df["COUNTRY_AREA_TERRITORY"].astype(str).eq(country)
        if mask.any():
            df = df[mask].copy()

    if target_col not in df.columns:
        raise ValueError(f"{csv_path} 中不存在列 {target_col}")

    if "INF_TOTAL" not in df.columns and "INF_A" in df.columns and "INF_B" in df.columns:
        df["INF_TOTAL"] = df["INF_A"] + df["INF_B"]

    df = df.sort_values(["ISO_YEAR", "ISO_WEEK"])

    df["date"] = pd.to_datetime(
        df["ISO_YEAR"].astype(str)
        + "-W"
        + df["ISO_WEEK"].astype(str).str.zfill(2)
        + "-1",
        format="%G-W%V-%u"
    )

    df = df.set_index("date")

    y_raw = df[target_col].astype(float)
    y_raw = y_raw.asfreq("W-MON").interpolate().fillna(0)

    y_log = np.log1p(y_raw)

    feature_df = pd.DataFrame(index=y_raw.index)
    week = feature_df.index.isocalendar().week.astype(int)

    feature_df["week_sin"] = np.sin(2 * np.pi * week / SEASONAL_PERIOD)
    feature_df["week_cos"] = np.cos(2 * np.pi * week / SEASONAL_PERIOD)

    return y_raw, y_log, feature_df


# =========================
# 3. SARIMA 并行参数搜索
# =========================

def fit_sarima_candidate(train_y, order, seasonal_order):
    try:
        model = SARIMAX(
            train_y,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        result = model.fit(
            disp=False,
            maxiter=MAXITER
        )

        return {
            "order": order,
            "seasonal_order": seasonal_order,
            "aic": result.aic,
            "bic": result.bic,
            "success": True
        }

    except Exception as e:
        return {
            "order": order,
            "seasonal_order": seasonal_order,
            "aic": np.inf,
            "bic": np.inf,
            "success": False,
            "error": str(e)
        }


def search_best_sarima_parallel(train_y):
    param_grid = [
        (order, (*seasonal, SEASONAL_PERIOD))
        for order in itertools.product(P_RANGE, D_RANGE, Q_RANGE)
        for seasonal in itertools.product(SP_RANGE, SD_RANGE, SQ_RANGE)
    ]

    print(f"开始 SARIMA 并行搜索，共 {len(param_grid)} 个组合...")

    results = Parallel(
        n_jobs=N_JOBS,
        backend="loky",
        verbose=5
    )(
        delayed(fit_sarima_candidate)(
            train_y,
            order,
            seasonal_order
        )
        for order, seasonal_order in param_grid
    )

    search_results_df = pd.DataFrame(results)
    valid_df = search_results_df[search_results_df["success"] == True].copy()

    if valid_df.empty:
        raise RuntimeError("所有 SARIMA 参数组合均拟合失败。")

    valid_df = valid_df.sort_values("aic").reset_index(drop=True)

    best_order = valid_df.loc[0, "order"]
    best_seasonal_order = valid_df.loc[0, "seasonal_order"]

    print("\n最优 SARIMA 参数：")
    print("order =", best_order)
    print("seasonal_order =", best_seasonal_order)
    print("AIC =", valid_df.loc[0, "aic"])
    print("BIC =", valid_df.loc[0, "bic"])

    best_model = SARIMAX(
        train_y,
        order=best_order,
        seasonal_order=best_seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    best_result = best_model.fit(
        disp=False,
        maxiter=MAXITER
    )

    return best_result, best_order, best_seasonal_order, search_results_df


# =========================
# 4. 残差数据集
# =========================

class ResidualDataset(Dataset):
    def __init__(self, residual_scaled, features, look_back):
        x_list = []
        y_list = []

        for i in range(len(residual_scaled) - look_back):
            res_window = residual_scaled[i:i + look_back].reshape(-1, 1)
            feat_window = features[i:i + look_back]

            x_window = np.concatenate(
                [res_window, feat_window],
                axis=1
            )

            x_list.append(x_window)
            y_list.append(residual_scaled[i + look_back])

        self.x = torch.tensor(
            np.asarray(x_list),
            dtype=torch.float32
        )

        self.y = torch.tensor(
            np.asarray(y_list),
            dtype=torch.float32
        ).unsqueeze(-1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# =========================
# 5. GRU / LSTM
# =========================

class GRUModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.rnn = nn.GRU(
            input_size=3,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        return self.fc(out)


class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.rnn = nn.LSTM(
            input_size=3,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        return self.fc(out)


# =========================
# 6. RNN 训练：自适应早停
# =========================

def train_rnn_model(residuals, features, model_class, model_name):
    scaler = MinMaxScaler(feature_range=(-1, 1))

    residual_scaled = scaler.fit_transform(
        residuals.reshape(-1, 1)
    ).flatten()

    dataset = ResidualDataset(
        residual_scaled,
        features,
        LOOK_BACK
    )

    train_size = int(len(dataset) * 0.8)
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE == "cuda")
    )

    model = model_class().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    criterion = nn.MSELoss()

    best_val_loss = np.inf
    best_state = None
    patience_counter = 0

    train_loss_history = []
    val_loss_history = []
    adaptive_delta_history = []
    adaptive_patience_history = []

    print(f"\n开始训练 {model_name} 残差校正器...")

    for epoch in range(EPOCHS):
        model.train()
        train_total_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(DEVICE, non_blocking=True)
            y_batch = y_batch.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()

            pred = model(x_batch)
            loss = criterion(pred, y_batch)

            loss.backward()
            optimizer.step()

            train_total_loss += loss.item()

        train_loss = train_total_loss / len(train_loader)

        model.eval()
        val_total_loss = 0.0

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(DEVICE, non_blocking=True)
                y_batch = y_batch.to(DEVICE, non_blocking=True)

                pred = model(x_batch)
                loss = criterion(pred, y_batch)

                val_total_loss += loss.item()

        val_loss = val_total_loss / len(val_loader)

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        if len(val_loss_history) >= DELTA_WINDOW:
            adaptive_min_delta = (
                np.std(val_loss_history[-DELTA_WINDOW:]) * MIN_DELTA_FACTOR
            )
        else:
            adaptive_min_delta = 1e-5

        adaptive_patience = min(
            MAX_PATIENCE,
            BASE_PATIENCE + epoch // 10
        )

        adaptive_delta_history.append(adaptive_min_delta)
        adaptive_patience_history.append(adaptive_patience)

        if val_loss < best_val_loss - adaptive_min_delta:
            best_val_loss = val_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 20 == 0:
            print(
                f"{model_name} Epoch [{epoch + 1}/{EPOCHS}], "
                f"Train Loss: {train_loss:.6f}, "
                f"Val Loss: {val_loss:.6f}, "
                f"Best Val Loss: {best_val_loss:.6f}, "
                f"Adaptive Delta: {adaptive_min_delta:.8f}, "
                f"Patience: {patience_counter}/{adaptive_patience}"
            )

        if patience_counter >= adaptive_patience:
            print(f"{model_name} adaptive early stopping at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    history_df = pd.DataFrame(
        {
            "train_loss": train_loss_history,
            "val_loss": val_loss_history,
            "adaptive_min_delta": adaptive_delta_history,
            "adaptive_patience": adaptive_patience_history
        }
    )

    return model, scaler, history_df

# =========================
# 7. 静态递归残差预测：减少重复构造
# =========================

def static_rnn_residual_forecast(
    model,
    scaler,
    residuals,
    train_features,
    val_features,
    steps
):
    model.eval()

    residual_scaled = scaler.transform(
        residuals.reshape(-1, 1)
    ).flatten()

    max_len = len(residual_scaled) + steps

    residual_buffer = np.empty(max_len, dtype=np.float32)
    residual_buffer[:len(residual_scaled)] = residual_scaled.astype(np.float32)

    feature_buffer = np.empty((max_len, 2), dtype=np.float32)
    feature_buffer[:len(train_features)] = train_features.astype(np.float32)

    preds_scaled = np.empty(steps, dtype=np.float32)

    start_res_idx = len(residual_scaled)
    start_feat_idx = len(train_features)

    with torch.no_grad():
        for i in range(steps):
            current_idx = start_res_idx + i
            feature_idx = start_feat_idx + i

            res_window = residual_buffer[
                current_idx - LOOK_BACK:current_idx
            ].reshape(-1, 1)

            feat_window = feature_buffer[
                feature_idx - LOOK_BACK:feature_idx
            ]

            x_np = np.empty((LOOK_BACK, 3), dtype=np.float32)
            x_np[:, 0:1] = res_window
            x_np[:, 1:] = feat_window

            x = torch.from_numpy(
                x_np
            ).unsqueeze(0).to(DEVICE, non_blocking=True)

            pred_scaled = model(x).detach().cpu().item()

            preds_scaled[i] = pred_scaled
            residual_buffer[current_idx] = pred_scaled
            feature_buffer[feature_idx] = val_features[i]

    preds = scaler.inverse_transform(
        preds_scaled.reshape(-1, 1)
    ).flatten()

    return preds


# =========================
# 8. SARIMA 滚动更新 + RNN 不重训：优化版
# =========================

def rolling_sarima_rnn_forecast(
    sarima_result,
    residuals,
    train_features,
    val_features,
    val_y_log,
    model,
    scaler,
    refit=False
):
    model.eval()

    residual_scaled = scaler.transform(
        residuals.reshape(-1, 1)
    ).flatten()

    steps = len(val_y_log)
    max_len = len(residual_scaled) + steps

    residual_buffer = np.empty(max_len, dtype=np.float32)
    residual_buffer[:len(residual_scaled)] = residual_scaled.astype(np.float32)

    feature_buffer = np.empty((max_len, 2), dtype=np.float32)
    feature_buffer[:len(train_features)] = train_features.astype(np.float32)

    pred_log = np.empty(steps, dtype=np.float64)
    residual_pred_log = np.empty(steps, dtype=np.float64)

    rolling_sarima = sarima_result

    start_res_idx = len(residual_scaled)
    start_feat_idx = len(train_features)

    val_y_log_values = val_y_log.values

    with torch.no_grad():
        for i in range(steps):
            current_res_idx = start_res_idx + i
            current_feat_idx = start_feat_idx + i

            sarima_pred_log = rolling_sarima.forecast(steps=1).iloc[0]

            res_window = residual_buffer[
                current_res_idx - LOOK_BACK:current_res_idx
            ].reshape(-1, 1)

            feat_window = feature_buffer[
                current_feat_idx - LOOK_BACK:current_feat_idx
            ]

            x_np = np.empty((LOOK_BACK, 3), dtype=np.float32)
            x_np[:, 0:1] = res_window
            x_np[:, 1:] = feat_window

            x = torch.from_numpy(
                x_np
            ).unsqueeze(0).to(DEVICE, non_blocking=True)

            residual_scaled_pred = model(x).detach().cpu().item()

            residual_log_pred = scaler.inverse_transform(
                np.array([[residual_scaled_pred]], dtype=np.float32)
            )[0, 0]

            pred_log[i] = sarima_pred_log + residual_log_pred
            residual_pred_log[i] = residual_log_pred

            true_log = val_y_log_values[i]
            true_residual_log = true_log - sarima_pred_log

            true_residual_scaled = scaler.transform(
                np.array([[true_residual_log]], dtype=np.float32)
            )[0, 0]

            residual_buffer[current_res_idx] = true_residual_scaled
            feature_buffer[current_feat_idx] = val_features[i]

            rolling_sarima = rolling_sarima.append(
                endog=[true_log],
                refit=refit
            )

    return pred_log, residual_pred_log


# =========================
# 9. 评价指标
# =========================

def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    mape = np.mean(
        np.abs((y_true - y_pred) / np.maximum(y_true, 1))
    ) * 100

    return mae, rmse, mape


# =========================
# 10. 绘图
# =========================

def plot_loss_curve(history_df, title, save_path):
    plt.figure(figsize=(10, 5))

    plt.plot(history_df["train_loss"], label="Train Loss")
    plt.plot(history_df["val_loss"], label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_model_comparison(
    y_raw,
    result_df,
    save_path="model_comparison.png",
    title="Static vs Rolling Validation Prediction Comparison"
):
    plt.figure(figsize=(16, 7))

    val_len = len(result_df)
    plot_len = val_len * 3
    y_plot = y_raw.iloc[-plot_len:]

    plt.plot(
        y_plot.index,
        y_plot.values,
        label="Actual Data",
        linewidth=2
    )

    plt.plot(
        result_df.index,
        result_df["static_sarima_pred"],
        label="Static SARIMA",
        linestyle=":",
        linewidth=2
    )

    plt.plot(
        result_df.index,
        result_df["static_sarima_gru_pred"],
        label="Static SARIMA + GRU",
        linestyle="--",
        linewidth=2
    )

    plt.plot(
        result_df.index,
        result_df["static_sarima_lstm_pred"],
        label="Static SARIMA + LSTM",
        linestyle="-.",
        linewidth=2
    )

    plt.plot(
        result_df.index,
        result_df["rolling_sarima_pred"],
        label="Rolling SARIMA",
        linestyle=":",
        linewidth=1.8
    )

    plt.plot(
        result_df.index,
        result_df["rolling_sarima_gru_pred"],
        label="Rolling SARIMA + GRU",
        linestyle="--",
        linewidth=1.8
    )

    plt.plot(
        result_df.index,
        result_df["rolling_sarima_lstm_pred"],
        label="Rolling SARIMA + LSTM",
        linestyle="-.",
        linewidth=1.8
    )

    plt.axvline(
        result_df.index[0],
        linestyle="--",
        linewidth=1,
        label="Validation Start"
    )

    plt.xlabel("Week")
    plt.ylabel("Influenza Cases")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# =========================
# 11. 主实验流程
# =========================

def run_experiment(csv_path, country, target_col, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_raw, y_log, feature_df = load_data(csv_path, country, target_col)

    split_idx = int(len(y_log) * TRAIN_RATIO)

    train_y_log = y_log.iloc[:split_idx]
    val_y_log = y_log.iloc[split_idx:]
    val_y_raw = y_raw.iloc[split_idx:]

    train_features = feature_df.iloc[:split_idx][
        ["week_sin", "week_cos"]
    ].values.astype(np.float32)

    val_features = feature_df.iloc[split_idx:][
        ["week_sin", "week_cos"]
    ].values.astype(np.float32)

    print(f"\n========== {country} / {target_col} ==========")
    print(f"数据文件: {csv_path}")
    print(f"结果目录: {output_dir}")
    print(f"训练集长度: {len(train_y_log)}")
    print(f"验证集长度: {len(val_y_log)}")
    print(f"DEVICE: {DEVICE}")

    sarima_result, best_order, best_seasonal_order, search_results_df = (
        search_best_sarima_parallel(train_y_log)
    )

    sarima_fitted_log = sarima_result.fittedvalues
    sarima_fitted_log = sarima_fitted_log.reindex(
        train_y_log.index
    ).fillna(method="bfill")

    residuals = train_y_log.values - sarima_fitted_log.values

    gru_model, gru_scaler, gru_history_df = train_rnn_model(
        residuals=residuals,
        features=train_features,
        model_class=GRUModel,
        model_name="GRU"
    )

    lstm_model, lstm_scaler, lstm_history_df = train_rnn_model(
        residuals=residuals,
        features=train_features,
        model_class=LSTMModel,
        model_name="LSTM"
    )

    steps = len(val_y_log)

    # 静态 SARIMA 多步预测
    static_sarima_log = sarima_result.forecast(
        steps=steps
    ).values

    static_gru_residual_log = static_rnn_residual_forecast(
        model=gru_model,
        scaler=gru_scaler,
        residuals=residuals,
        train_features=train_features,
        val_features=val_features,
        steps=steps
    )

    static_lstm_residual_log = static_rnn_residual_forecast(
        model=lstm_model,
        scaler=lstm_scaler,
        residuals=residuals,
        train_features=train_features,
        val_features=val_features,
        steps=steps
    )

    static_sarima_gru_log = static_sarima_log + static_gru_residual_log
    static_sarima_lstm_log = static_sarima_log + static_lstm_residual_log

    # Rolling SARIMA 本身：append真实值更新
    rolling_sarima_result = sarima_result
    rolling_sarima_log = np.empty(steps, dtype=np.float64)

    for i in range(steps):
        pred = rolling_sarima_result.forecast(steps=1).iloc[0]
        rolling_sarima_log[i] = pred

        rolling_sarima_result = rolling_sarima_result.append(
            endog=[val_y_log.iloc[i]],
            refit=False
        )

    # Rolling SARIMA + GRU
    rolling_sarima_gru_log, rolling_gru_residual_log = (
        rolling_sarima_rnn_forecast(
            sarima_result=sarima_result,
            residuals=residuals,
            train_features=train_features,
            val_features=val_features,
            val_y_log=val_y_log,
            model=gru_model,
            scaler=gru_scaler,
            refit=False
        )
    )

    # Rolling SARIMA + LSTM
    rolling_sarima_lstm_log, rolling_lstm_residual_log = (
        rolling_sarima_rnn_forecast(
            sarima_result=sarima_result,
            residuals=residuals,
            train_features=train_features,
            val_features=val_features,
            val_y_log=val_y_log,
            model=lstm_model,
            scaler=lstm_scaler,
            refit=False
        )
    )

    result_df = pd.DataFrame(
        {
            "actual": val_y_raw.values,

            "static_sarima_pred": np.maximum(np.expm1(static_sarima_log), 0),
            "static_sarima_gru_pred": np.maximum(np.expm1(static_sarima_gru_log), 0),
            "static_sarima_lstm_pred": np.maximum(np.expm1(static_sarima_lstm_log), 0),

            "rolling_sarima_pred": np.maximum(np.expm1(rolling_sarima_log), 0),
            "rolling_sarima_gru_pred": np.maximum(np.expm1(rolling_sarima_gru_log), 0),
            "rolling_sarima_lstm_pred": np.maximum(np.expm1(rolling_sarima_lstm_log), 0),

            "static_gru_residual_log": static_gru_residual_log,
            "static_lstm_residual_log": static_lstm_residual_log,
            "rolling_gru_residual_log": rolling_gru_residual_log,
            "rolling_lstm_residual_log": rolling_lstm_residual_log
        },
        index=val_y_raw.index
    )

    metric_cols = [
        ("static_sarima_pred", "Static SARIMA"),
        ("static_sarima_gru_pred", "Static SARIMA + GRU"),
        ("static_sarima_lstm_pred", "Static SARIMA + LSTM"),
        ("rolling_sarima_pred", "Rolling SARIMA"),
        ("rolling_sarima_gru_pred", "Rolling SARIMA + GRU"),
        ("rolling_sarima_lstm_pred", "Rolling SARIMA + LSTM")
    ]

    metrics_rows = []

    for col, name in metric_cols:
        mae, rmse, mape = evaluate(
            result_df["actual"].values,
            result_df[col].values
        )

        metrics_rows.append(
            {
                "model": name,
                "MAE": mae,
                "RMSE": rmse,
                "MAPE": mape
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)

    best_params_df = pd.DataFrame(
        {
            "best_order": [str(best_order)],
            "best_seasonal_order": [str(best_seasonal_order)],
            "aic": [sarima_result.aic],
            "bic": [sarima_result.bic],
            "look_back": [LOOK_BACK],
            "hidden_size": [HIDDEN_SIZE],
            "num_layers": [NUM_LAYERS],
            "epochs": [EPOCHS],
            "base_patience": [BASE_PATIENCE],
            "max_patience": [MAX_PATIENCE],
            "delta_window": [DELTA_WINDOW],
            "min_delta_factor": [MIN_DELTA_FACTOR]
        }
    )

    plot_loss_curve(
        gru_history_df,
        title=f"{country} {target_col} - GRU Training Loss Curve",
        save_path=output_dir / "gru_loss_curve.png"
    )

    plot_loss_curve(
        lstm_history_df,
        title=f"{country} {target_col} - LSTM Training Loss Curve",
        save_path=output_dir / "lstm_loss_curve.png"
    )

    plot_model_comparison(
        y_raw=y_raw,
        result_df=result_df,
        save_path=output_dir / "model_comparison.png",
        title=f"{country} {target_col} - Static vs Rolling Validation Prediction Comparison"
    )

    return (
        result_df,
        metrics_df,
        best_params_df,
        search_results_df,
        gru_history_df,
        lstm_history_df
    )


# =========================
# 12. 程序入口
# =========================

if __name__ == "__main__":
    DATA_DIR = Path(DATA_DIR)
    RESULT_DIR = Path(RESULT_DIR)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(DATA_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"未在 {DATA_DIR.resolve()} 下找到任何 .csv 文件")

    failed_tasks = []

    for csv_path in csv_files:
        country = csv_path.stem

        for target_col in TARGET_COLS:
            output_dir = RESULT_DIR / country / target_col

            try:
                (
                    result_df,
                    metrics_df,
                    best_params_df,
                    search_results_df,
                    gru_history_df,
                    lstm_history_df
                ) = run_experiment(
                    csv_path=csv_path,
                    country=country,
                    target_col=target_col,
                    output_dir=output_dir
                )

                result_df.to_csv(output_dir / "validation_prediction_comparison_fast.csv")
                metrics_df.to_csv(output_dir / "metrics_comparison_fast.csv", index=False)
                best_params_df.to_csv(output_dir / "best_sarima_params_fast.csv", index=False)
                search_results_df.to_csv(output_dir / "sarima_search_results_fast.csv", index=False)
                gru_history_df.to_csv(output_dir / "gru_training_history_fast.csv", index=False)
                lstm_history_df.to_csv(output_dir / "lstm_training_history_fast.csv", index=False)

                print("\n验证集预测结果：")
                print(result_df.tail())

                print("\n模型性能对比：")
                print(metrics_df)

                print("\nSARIMA 最优参数：")
                print(best_params_df)

                print("\n文件已保存到：")
                print(output_dir.resolve())

            except Exception as exc:
                failed_tasks.append(
                    {
                        "country": country,
                        "target_col": target_col,
                        "csv_path": str(csv_path),
                        "error": str(exc)
                    }
                )
                print(f"\n[失败] {country} / {target_col}: {exc}")

    if failed_tasks:
        failed_df = pd.DataFrame(failed_tasks)
        failed_path = RESULT_DIR / "failed_tasks.csv"
        failed_df.to_csv(failed_path, index=False)
        print("\n以下任务失败，详情已保存：")
        print(failed_path.resolve())
        print(failed_df)
    else:
        print("\n全部国家和流感类型均已完成。")
