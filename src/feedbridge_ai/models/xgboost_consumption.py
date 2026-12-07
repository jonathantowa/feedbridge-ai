"""XGBoost 기반 농가·상품별 다음 날 사료 소비량 예측 모델."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

from feedbridge_ai.data_source import load_consumption_dataset
from feedbridge_ai.features import (
    TARGET_COLUMN,
    build_consumption_features,
    get_xgboost_feature_columns,
)
from feedbridge_ai.settings import Settings, get_settings

MODEL_FILE_NAME = "xgboost_consumption.json"
METADATA_FILE_NAME = "xgboost_consumption_metadata.json"


def _get_model_path(settings: Settings) -> Path:
    """학습 모델 저장 경로를 반환한다."""
    settings.model_artifacts_dir.mkdir(parents=True, exist_ok=True)
    return settings.model_artifacts_dir / MODEL_FILE_NAME


def _get_metadata_path(settings: Settings) -> Path:
    """학습 메타데이터 저장 경로를 반환한다."""
    settings.model_artifacts_dir.mkdir(parents=True, exist_ok=True)
    return settings.model_artifacts_dir / METADATA_FILE_NAME


def _split_by_time(
        feature_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """미래 날짜를 검증용으로 남기는 시간 순서 기반 분할을 수행한다."""
    dates = sorted(feature_frame["usage_date"].dt.normalize().unique())

    if len(dates) < 2:
        raise ValueError("학습·검증 분할을 위한 날짜 데이터가 부족합니다.")

    split_index = max(1, int(len(dates) * 0.8))
    split_index = min(split_index, len(dates) - 1)
    validation_start_date = dates[split_index]

    train_frame = feature_frame[
        feature_frame["usage_date"] < validation_start_date
        ].copy()

    validation_frame = feature_frame[
        feature_frame["usage_date"] >= validation_start_date
        ].copy()

    if train_frame.empty or validation_frame.empty:
        raise ValueError("시간 순서 기반 학습·검증 데이터 분할에 실패했습니다.")

    return train_frame, validation_frame


def train_xgboost_consumption_model(
        settings: Settings | None = None,
) -> dict[str, float | int | str]:
    """XGBoost 모델을 학습하고 모델·평가 결과를 저장한다."""
    settings = settings or get_settings()

    feature_frame = build_consumption_features(settings)
    feature_columns = get_xgboost_feature_columns()

    train_frame, validation_frame = _split_by_time(feature_frame)

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        train_frame[feature_columns],
        train_frame[TARGET_COLUMN],
    )

    predictions = model.predict(validation_frame[feature_columns])
    predictions = predictions.clip(min=0)

    mae = mean_absolute_error(validation_frame[TARGET_COLUMN], predictions)
    rmse = root_mean_squared_error(
        validation_frame[TARGET_COLUMN],
        predictions,
    )

    model_path = _get_model_path(settings)
    model.save_model(model_path)

    metadata = {
        "model_type": "XGBoostRegressor",
        "target_column": TARGET_COLUMN,
        "feature_columns": feature_columns,
        "train_rows": len(train_frame),
        "validation_rows": len(validation_frame),
        "train_start_date": str(train_frame["usage_date"].min().date()),
        "train_end_date": str(train_frame["usage_date"].max().date()),
        "validation_start_date": str(
            validation_frame["usage_date"].min().date()
        ),
        "validation_end_date": str(
            validation_frame["usage_date"].max().date()
        ),
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
    }

    _get_metadata_path(settings).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return metadata


def load_xgboost_consumption_model(
        settings: Settings | None = None,
) -> XGBRegressor:
    """저장된 XGBoost 소비량 예측 모델을 불러온다."""
    settings = settings or get_settings()
    model_path = _get_model_path(settings)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"학습 모델이 없습니다: {model_path}\n"
            "먼저 train_xgboost_consumption_model()을 실행하세요."
        )

    model = XGBRegressor()
    model.load_model(model_path)

    return model


def build_next_day_features_from_history(history: pd.DataFrame) -> pd.DataFrame:
    """주어진 소비 이력의 마지막 날을 기준으로 다음 날 입력 피처를 만든다."""
    history = history.sort_values(
        ["farm_id", "product_id", "usage_date"],
    ).reset_index(drop=True)

    rows: list[pd.Series] = []

    for _, group in history.groupby(["farm_id", "product_id"], observed=True):
        group = group.sort_values("usage_date").reset_index(drop=True)

        if len(group) < 30:
            continue

        values = group[TARGET_COLUMN].astype(float)
        row = group.iloc[-1].copy()
        prediction_date = row["usage_date"] + pd.Timedelta(days=1)

        row["usage_date"] = prediction_date
        row["year"] = prediction_date.year
        row["month"] = prediction_date.month
        row["day_of_week"] = prediction_date.dayofweek
        row["day_of_month"] = prediction_date.day
        row["week_of_year"] = int(prediction_date.isocalendar().week)

        for lag in [1, 2, 3, 7, 14]:
            row[f"lag_{lag}"] = values.iloc[-lag]

        for window in [7, 14, 30]:
            recent_values = values.iloc[-window:]
            row[f"ma_{window}"] = recent_values.mean()
            row[f"max_{window}"] = recent_values.max()
            row[f"min_{window}"] = recent_values.min()

        row["recent_trend_7"] = row["lag_1"] - row["ma_7"]
        rows.append(row)

    if not rows:
        raise ValueError("다음 날 예측에 필요한 30일 이상 소비 이력이 없습니다.")

    return pd.DataFrame(rows).reset_index(drop=True)


def build_next_day_features(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """원본 소비 이력으로 모든 농가·상품의 다음 날 입력 피처를 만든다."""
    settings = settings or get_settings()
    return build_next_day_features_from_history(load_consumption_dataset(settings))


def predict_next_day_consumption(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """학습 모델로 모든 농가·상품의 다음 날 예상 소비량을 예측한다."""
    settings = settings or get_settings()

    model = load_xgboost_consumption_model(settings)
    next_day_frame = build_next_day_features(settings)
    feature_columns = get_xgboost_feature_columns()

    next_day_frame["predicted_consumed_kg"] = model.predict(
        next_day_frame[feature_columns],
    ).clip(min=0)

    return next_day_frame[
        [
            "farm_id",
            "farm_name",
            "product_id",
            "product_name",
            "livestock_type",
            "feeding_stage",
            "usage_date",
            "predicted_consumed_kg",
        ]
    ].sort_values(
        ["usage_date", "farm_id", "product_id"],
    ).reset_index(drop=True)


def summarize_seven_day_forecast(daily_forecast: pd.DataFrame) -> pd.DataFrame:
    """농가·상품별 7일 일별 예측을 공급 판단용 집계 결과로 변환한다."""
    group_columns = [
        "farm_id", "farm_name", "product_id", "product_name",
        "livestock_type", "feeding_stage", "delivery_lead_days",
        "model_name",
    ]
    return (
        daily_forecast.groupby(group_columns, observed=True, as_index=False)
        .agg(
            forecast_start_date=("forecast_date", "min"),
            forecast_end_date=("forecast_date", "max"),
            predicted_7d_total_kg=("predicted_consumed_kg", "sum"),
            predicted_daily_average_kg=("predicted_consumed_kg", "mean"),
        )
        .sort_values(["farm_id", "product_id"])
        .reset_index(drop=True)
    )


def save_seven_day_forecasts(
        daily_forecast: pd.DataFrame,
        settings: Settings | None = None,
) -> tuple[Path, Path]:
    """7일 일별·집계 예측 결과를 CSV로 저장한다."""
    settings = settings or get_settings()
    settings.prediction_artifacts_dir.mkdir(parents=True, exist_ok=True)
    daily_path = settings.prediction_artifacts_dir / "xgboost_7day_forecast_daily.csv"
    summary_path = settings.prediction_artifacts_dir / "xgboost_7day_forecast_summary.csv"
    daily_forecast.to_csv(daily_path, index=False, encoding="utf-8-sig")
    summarize_seven_day_forecast(daily_forecast).to_csv(
        summary_path, index=False, encoding="utf-8-sig",
    )
    return daily_path, summary_path


def predict_next_seven_days_consumption(
        settings: Settings | None = None,
        save_result: bool = True,
) -> pd.DataFrame:
    """XGBoost 예측값을 이력에 반영하며 향후 7일을 반복 예측한다."""
    settings = settings or get_settings()
    model = load_xgboost_consumption_model(settings)
    feature_columns = get_xgboost_feature_columns()
    history = load_consumption_dataset(settings).sort_values(
        ["farm_id", "product_id", "usage_date"],
    ).reset_index(drop=True)
    forecast_frames: list[pd.DataFrame] = []

    for forecast_day in range(1, 8):
        next_day_frame = build_next_day_features_from_history(history)
        next_day_frame["predicted_consumed_kg"] = model.predict(
            next_day_frame[feature_columns],
        ).clip(min=0)
        next_day_frame["forecast_day"] = forecast_day
        next_day_frame["forecast_date"] = next_day_frame["usage_date"]
        next_day_frame["model_name"] = "XGBoost"
        forecast_frames.append(next_day_frame.copy())

        predicted_history = next_day_frame.copy()
        predicted_history[TARGET_COLUMN] = predicted_history[
            "predicted_consumed_kg"
        ]
        history = pd.concat(
            [history, predicted_history[history.columns]],
            ignore_index=True,
        )

    daily_forecast = pd.concat(forecast_frames, ignore_index=True)[
        [
            "farm_id", "farm_name", "product_id", "product_name",
            "livestock_type", "feeding_stage", "delivery_lead_days",
            "forecast_date", "forecast_day", "predicted_consumed_kg",
            "model_name",
        ]
    ].sort_values(["farm_id", "product_id", "forecast_day"]).reset_index(drop=True)

    if save_result:
        save_seven_day_forecasts(daily_forecast, settings)
    return daily_forecast


if __name__ == "__main__":
    result = train_xgboost_consumption_model()
    print(json.dumps(result, ensure_ascii=False, indent=2))
