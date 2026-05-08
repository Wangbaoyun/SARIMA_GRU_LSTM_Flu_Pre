import os
import numpy as np
import pandas as pd

# =========================
# 1. 基础路径设置
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "Result_LSTM_Complexity")

OUTPUT_FILE = os.path.join(BASE_DIR, "model_evaluation_metrics.xlsx")

CSV_NAME = "validation_prediction_comparison_lstm_complexity.csv"


# =========================
# 2. 需要评估的预测列
# =========================

PRED_COLS = [
    "static_sarima_pred",
    "static_sarima_gru_pred",
    "static_sarima_lstm_pred",
    "rolling_sarima_pred",
    "rolling_sarima_gru_pred",
    "rolling_sarima_lstm_pred",
]

ACTUAL_COL = "actual"
DATE_COL = "date"


# =========================
# 3. 指标函数
# =========================


def calculate_mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def calculate_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def calculate_smape(y_true, y_pred):
    """
    sMAPE = mean(2 * |pred - actual| / (|actual| + |pred|)) * 100
    """
    denominator = np.abs(y_true) + np.abs(y_pred)
    mask = denominator != 0

    if np.sum(mask) == 0:
        return np.nan

    return np.mean(2 * np.abs(y_pred[mask] - y_true[mask]) / denominator[mask]) * 100


def calculate_da(y_true, y_pred):
    """
    Directional Accuracy
    判断真实值和预测值的变化方向是否一致
    """
    if len(y_true) < 2:
        return np.nan

    true_diff = np.diff(y_true)
    pred_diff = np.diff(y_pred)

    true_direction = np.sign(true_diff)
    pred_direction = np.sign(pred_diff)

    return np.mean(true_direction == pred_direction) * 100


def calculate_pearson(y_true, y_pred):
    """
    Pearson 相关系数
    如果某一列为常数，相关系数无法计算，返回 NaN
    """
    if len(y_true) < 2:
        return np.nan

    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return np.nan

    return np.corrcoef(y_true, y_pred)[0, 1]


def calculate_peak_time_error(dates, y_true, y_pred):
    """
    预测峰值时间 - 真实峰值时间
    单位：天
    正数表示预测峰值滞后，负数表示预测峰值提前
    """
    if len(y_true) == 0:
        return np.nan

    true_peak_idx = np.argmax(y_true)
    pred_peak_idx = np.argmax(y_pred)

    true_peak_date = dates.iloc[true_peak_idx]
    pred_peak_date = dates.iloc[pred_peak_idx]

    return (pred_peak_date - true_peak_date).days


def calculate_peak_amplitude_error(y_true, y_pred):
    """
    预测峰值幅度 - 真实峰值幅度
    正数表示预测峰值偏高，负数表示预测峰值偏低
    """
    if len(y_true) == 0:
        return np.nan

    return np.max(y_pred) - np.max(y_true)


def calculate_abs_peak_amplitude_error(y_true, y_pred):
    """
    峰值幅度绝对误差
    """
    if len(y_true) == 0:
        return np.nan

    return abs(np.max(y_pred) - np.max(y_true))


# =========================
# 4. 单个 CSV 文件评估函数
# =========================


def evaluate_one_file(csv_path, region, flu_type):
    df = pd.read_csv(csv_path)

    required_cols = [DATE_COL, ACTUAL_COL]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"{csv_path} 缺少必要列：{col}")

    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    file_results = []

    for pred_col in PRED_COLS:
        if pred_col not in df.columns:
            print(f"警告：{csv_path} 中不存在列 {pred_col}，已跳过。")
            continue

        temp = df[[DATE_COL, ACTUAL_COL, pred_col]].copy()
        temp = temp.dropna()

        if len(temp) == 0:
            print(f"警告：{csv_path} 的 {pred_col} 无有效数据，已跳过。")
            continue

        y_true = temp[ACTUAL_COL].astype(float).values
        y_pred = temp[pred_col].astype(float).values
        dates = temp[DATE_COL]

        mae = calculate_mae(y_true, y_pred)
        rmse = calculate_rmse(y_true, y_pred)
        smape = calculate_smape(y_true, y_pred)
        da = calculate_da(y_true, y_pred)
        pearson = calculate_pearson(y_true, y_pred)
        peak_time_error = calculate_peak_time_error(dates, y_true, y_pred)
        peak_amplitude_error = calculate_peak_amplitude_error(y_true, y_pred)
        abs_peak_amplitude_error = calculate_abs_peak_amplitude_error(y_true, y_pred)

        true_peak_date = dates.iloc[np.argmax(y_true)]
        pred_peak_date = dates.iloc[np.argmax(y_pred)]
        true_peak_value = np.max(y_true)
        pred_peak_value = np.max(y_pred)

        file_results.append(
            {
                "region": region,
                "flu_type": flu_type,
                "model": pred_col,
                "MAE": mae,
                "RMSE": rmse,
                "sMAPE(%)": smape,
                "DA(%)": da,
                "Pearson": pearson,
                "Peak_Time_Error(days)": peak_time_error,
                "Peak_Amplitude_Error": peak_amplitude_error,
                "Abs_Peak_Amplitude_Error": abs_peak_amplitude_error,
                "True_Peak_Date": true_peak_date,
                "Pred_Peak_Date": pred_peak_date,
                "True_Peak_Value": true_peak_value,
                "Pred_Peak_Value": pred_peak_value,
                "data_points": len(temp),
                "source_file": csv_path,
            }
        )

    return file_results


# =========================
# 5. 批量遍历 Result 文件夹
# =========================

all_results = []
missing_files = []

for region in os.listdir(RESULT_DIR):
    region_path = os.path.join(RESULT_DIR, region)

    if not os.path.isdir(region_path):
        continue

    for flu_type in ["INF_A", "INF_B"]:
        flu_path = os.path.join(region_path, flu_type)
        csv_path = os.path.join(flu_path, CSV_NAME)

        if not os.path.exists(csv_path):
            missing_files.append(
                {"region": region, "flu_type": flu_type, "missing_file": csv_path}
            )
            print(f"未找到文件：{csv_path}")
            continue

        print(f"正在处理：{region} - {flu_type}")

        try:
            results = evaluate_one_file(csv_path, region, flu_type)
            all_results.extend(results)
        except Exception as e:
            print(f"处理失败：{csv_path}")
            print(f"错误原因：{e}")


# =========================
# 6. 保存到同一个 Excel 文件
# =========================

results_df = pd.DataFrame(all_results)
missing_df = pd.DataFrame(missing_files)

if len(results_df) == 0:
    raise RuntimeError(
        "没有成功计算任何结果，请检查 Result 文件夹结构和 CSV 文件内容。"
    )

# 排序，便于查看
results_df = results_df.sort_values(by=["region", "flu_type", "model"]).reset_index(
    drop=True
)

# 每个模型整体平均表现
summary_by_model = results_df.groupby("model", as_index=False).agg(
    {
        "MAE": "mean",
        "RMSE": "mean",
        "sMAPE(%)": "mean",
        "DA(%)": "mean",
        "Pearson": "mean",
        "Peak_Time_Error(days)": "mean",
        "Peak_Amplitude_Error": "mean",
        "Abs_Peak_Amplitude_Error": "mean",
    }
)

# 每种流感类型下各模型平均表现
summary_by_flu_model = results_df.groupby(["flu_type", "model"], as_index=False).agg(
    {
        "MAE": "mean",
        "RMSE": "mean",
        "sMAPE(%)": "mean",
        "DA(%)": "mean",
        "Pearson": "mean",
        "Peak_Time_Error(days)": "mean",
        "Peak_Amplitude_Error": "mean",
        "Abs_Peak_Amplitude_Error": "mean",
    }
)

# 每个地区、每种流感下各模型表现
summary_by_region_flu_model = results_df.groupby(
    ["region", "flu_type", "model"], as_index=False
).agg(
    {
        "MAE": "mean",
        "RMSE": "mean",
        "sMAPE(%)": "mean",
        "DA(%)": "mean",
        "Pearson": "mean",
        "Peak_Time_Error(days)": "mean",
        "Peak_Amplitude_Error": "mean",
        "Abs_Peak_Amplitude_Error": "mean",
    }
)

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    results_df.to_excel(writer, sheet_name="All_Metrics", index=False)
    summary_by_model.to_excel(writer, sheet_name="Summary_By_Model", index=False)
    summary_by_flu_model.to_excel(
        writer, sheet_name="Summary_By_Flu_Model", index=False
    )
    summary_by_region_flu_model.to_excel(
        writer, sheet_name="Summary_By_Region_Flu_Model", index=False
    )

    if len(missing_df) > 0:
        missing_df.to_excel(writer, sheet_name="Missing_Files", index=False)

print("=" * 60)
print("全部计算完成！")
print(f"结果已保存到：{OUTPUT_FILE}")
print("=" * 60)
