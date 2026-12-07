"""XGBoost와 GRU 소비량 예측 모델의 성능을 평가하고 비교한다."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from feedbridge_ai.features import (
    TARGET_COLUMN,
    build_consumption_features,
    get_xgboost_feature_columns,
)
from feedbridge_ai.models.gru_consumption import (
    _build_sequences,
    _get_device,
    _split_by_time as split_gru_by_time,
    load_gru_consumption_model,
)
from feedbridge_ai.models.xgboost_consumption import (
    load_xgboost_consumption_model,
)
from feedbridge_ai.settings import Settings, get_settings


def _get_xgboost_validation_frame(
        feature_frame: pd.DataFrame,
) -> pd.DataFrame:
    """XGBoost의 시간 순서 기반 검증 구간을 반환한다."""
    dates = sorted(feature_frame["usage_date"].dt.normalize().unique())

    if len(dates) < 2:
        raise ValueError("XGBoost 평가를 위한 날짜 데이터가 부족합니다.")

    split_index = max(1, int(len(dates) * 0.8))
    split_index = min(split_index, len(dates) - 1)

    validation_start_date = dates[split_index]

    return feature_frame[
        feature_frame["usage_date"] >= validation_start_date
        ].copy()


def _calculate_seven_day_mae(
        prediction_frame: pd.DataFrame,
) -> tuple[float, int]:
    """농가·상품별 7일 누적 실제 소비량과 예측 소비량의 MAE를 계산한다."""
    frame = prediction_frame.sort_values(
        ["farm_id", "product_id", "usage_date"],
    ).copy()

    group_columns = ["farm_id", "product_id"]

    frame["actual_7d_total_kg"] = (
        frame.groupby(group_columns, observed=True)["actual_consumed_kg"]
        .transform(lambda values: values.rolling(7, min_periods=7).sum())
    )

    frame["predicted_7d_total_kg"] = (
        frame.groupby(group_columns, observed=True)["predicted_consumed_kg"]
        .transform(lambda values: values.rolling(7, min_periods=7).sum())
    )

    seven_day_frame = frame.dropna(
        subset=["actual_7d_total_kg", "predicted_7d_total_kg"],
    )

    if seven_day_frame.empty:
        raise ValueError("7일 누적 MAE를 계산할 데이터가 부족합니다.")

    seven_day_mae = mean_absolute_error(
        seven_day_frame["actual_7d_total_kg"],
        seven_day_frame["predicted_7d_total_kg"],
    )

    return float(seven_day_mae), len(seven_day_frame)


def evaluate_xgboost(
        settings: Settings,
) -> dict[str, float | int | str]:
    """XGBoost 검증 예측과 성능 지표를 계산한다."""
    feature_frame = build_consumption_features(settings)
    validation_frame = _get_xgboost_validation_frame(feature_frame)

    model = load_xgboost_consumption_model(settings)
    feature_columns = get_xgboost_feature_columns()

    validation_frame["predicted_consumed_kg"] = model.predict(
        validation_frame[feature_columns],
    ).clip(min=0)

    prediction_frame = validation_frame[
        [
            "farm_id",
            "product_id",
            "usage_date",
            TARGET_COLUMN,
            "predicted_consumed_kg",
        ]
    ].rename(columns={TARGET_COLUMN: "actual_consumed_kg"})

    seven_day_mae, seven_day_rows = _calculate_seven_day_mae(
        prediction_frame,
    )

    return {
        "model": "XGBoost",
        "evaluation_rows": len(prediction_frame),
        "seven_day_evaluation_rows": seven_day_rows,
        "next_day_mae_kg": round(
            float(
                mean_absolute_error(
                    prediction_frame["actual_consumed_kg"],
                    prediction_frame["predicted_consumed_kg"],
                )
            ),
            4,
        ),
        "next_day_rmse_kg": round(
            float(
                root_mean_squared_error(
                    prediction_frame["actual_consumed_kg"],
                    prediction_frame["predicted_consumed_kg"],
                )
            ),
            4,
        ),
        "seven_day_cumulative_mae_kg": round(seven_day_mae, 4),
    }


def evaluate_gru(
        settings: Settings,
) -> dict[str, float | int | str]:
    """GRU 검증 예측과 성능 지표를 계산한다."""
    sequences, targets, metadata = _build_sequences(settings)

    (
        _,
        _,
        validation_sequences,
        validation_targets,
        validation_metadata,
    ) = split_gru_by_time(sequences, targets, metadata)

    device = _get_device()
    model = load_gru_consumption_model(settings)
    model.eval()

    with torch.no_grad():
        sequence_tensor = torch.from_numpy(validation_sequences).to(device)
        predicted_log_values = model(sequence_tensor).cpu().numpy()

    prediction_frame = validation_metadata.copy()
    prediction_frame["actual_consumed_kg"] = np.expm1(
        validation_targets,
    )
    prediction_frame["predicted_consumed_kg"] = np.expm1(
        predicted_log_values,
    ).clip(min=0)

    seven_day_mae, seven_day_rows = _calculate_seven_day_mae(
        prediction_frame,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": "GRU",
        "evaluation_rows": len(prediction_frame),
        "seven_day_evaluation_rows": seven_day_rows,
        "next_day_mae_kg": round(
            float(
                mean_absolute_error(
                    prediction_frame["actual_consumed_kg"],
                    prediction_frame["predicted_consumed_kg"],
                )
            ),
            4,
        ),
        "next_day_rmse_kg": round(
            float(
                root_mean_squared_error(
                    prediction_frame["actual_consumed_kg"],
                    prediction_frame["predicted_consumed_kg"],
                )
            ),
            4,
        ),
        "seven_day_cumulative_mae_kg": round(seven_day_mae, 4),
    }


def _save_comparison_chart(
        comparison_frame: pd.DataFrame,
        output_path: str,
) -> None:
    """세 가지 평가 지표를 XGBoost·GRU 막대그래프로 저장한다."""
    metrics = [
        ("next_day_mae_kg", "다음 날 MAE (kg)"),
        ("next_day_rmse_kg", "다음 날 RMSE (kg)"),
        ("seven_day_cumulative_mae_kg", "7일 누적 MAE (kg)"),
    ]

    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    figure.suptitle("FeedBridge 소비량 예측 모델 성능 비교", fontsize=15)

    for axis, (column, title) in zip(axes, metrics):
        bars = axis.bar(
            comparison_frame["model"],
            comparison_frame[column],
            color=["#2563eb", "#16a34a"],
        )

        axis.set_title(title)
        axis.set_ylabel("kg")
        axis.grid(axis="y", alpha=0.25)

        for bar in bars:
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{bar.get_height():,.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                )

    figure.tight_layout()
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def evaluate_all_models(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """XGBoost·GRU 성능을 비교하고 CSV·JSON·PNG 파일을 저장한다."""
    settings = settings or get_settings()
    settings.metrics_artifacts_dir.mkdir(parents=True, exist_ok=True)

    comparison_frame = pd.DataFrame(
        [
            evaluate_xgboost(settings),
            evaluate_gru(settings),
        ]
    )

    comparison_frame = comparison_frame.sort_values(
        "next_day_mae_kg",
    ).reset_index(drop=True)

    csv_path = settings.metrics_artifacts_dir / "model_comparison.csv"
    json_path = settings.metrics_artifacts_dir / "model_comparison.json"
    chart_path = settings.metrics_artifacts_dir / "model_comparison.png"

    comparison_frame.to_csv(csv_path, index=False, encoding="utf-8-sig")

    json_path.write_text(
        json.dumps(
            comparison_frame.to_dict(orient="records"),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    _save_comparison_chart(comparison_frame, str(chart_path))

    return comparison_frame


if __name__ == "__main__":
    comparison = evaluate_all_models()
    print(comparison.to_string(index=False))