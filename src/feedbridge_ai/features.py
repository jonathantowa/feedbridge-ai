"""소비 이력에서 XGBoost·GRU 학습용 시계열 피처를 생성한다."""

from __future__ import annotations

import pandas as pd

from feedbridge_ai.data_source import load_consumption_dataset
from feedbridge_ai.settings import Settings, get_settings

GROUP_COLUMNS = ["farm_id", "product_id"]
TARGET_COLUMN = "consumed_kg"

LAG_COLUMNS = ["lag_1", "lag_2", "lag_3", "lag_7", "lag_14"]
ROLLING_WINDOWS = [7, 14, 30]


def build_consumption_features(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """농가·상품별 과거 소비 이력만 사용해 예측 피처를 생성한다."""
    settings = settings or get_settings()

    frame = load_consumption_dataset(settings).copy()
    frame = frame.sort_values(GROUP_COLUMNS + ["usage_date"]).reset_index(drop=True)

    frame["year"] = frame["usage_date"].dt.year
    frame["month"] = frame["usage_date"].dt.month
    frame["day_of_week"] = frame["usage_date"].dt.dayofweek
    frame["day_of_month"] = frame["usage_date"].dt.day
    frame["week_of_year"] = (
        frame["usage_date"].dt.isocalendar().week.astype("int64")
    )

    grouped = frame.groupby(GROUP_COLUMNS, observed=True)[TARGET_COLUMN]

    for lag in [1, 2, 3, 7, 14]:
        frame[f"lag_{lag}"] = grouped.shift(lag)

    for window in ROLLING_WINDOWS:
        frame[f"ma_{window}"] = grouped.transform(
            lambda values: values.shift(1).rolling(
                window=window,
                min_periods=window,
            ).mean()
        )
        frame[f"max_{window}"] = grouped.transform(
            lambda values: values.shift(1).rolling(
                window=window,
                min_periods=window,
            ).max()
        )
        frame[f"min_{window}"] = grouped.transform(
            lambda values: values.shift(1).rolling(
                window=window,
                min_periods=window,
            ).min()
        )

    frame["recent_trend_7"] = frame["lag_1"] - frame["ma_7"]

    required_feature_columns = [
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_7",
        "lag_14",
        "ma_7",
        "ma_14",
        "ma_30",
        "max_7",
        "min_7",
        "max_14",
        "min_14",
        "max_30",
        "min_30",
    ]

    feature_frame = frame.dropna(
        subset=required_feature_columns + [TARGET_COLUMN],
    ).reset_index(drop=True)

    return feature_frame


def get_xgboost_feature_columns() -> list[str]:
    """XGBoost 학습과 예측에 공통으로 사용하는 입력 피처 목록이다."""
    return [
        "farm_id",
        "product_id",
        "year",
        "month",
        "day_of_week",
        "day_of_month",
        "week_of_year",
        "delivery_lead_days",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_7",
        "lag_14",
        "ma_7",
        "ma_14",
        "ma_30",
        "max_7",
        "min_7",
        "max_14",
        "min_14",
        "max_30",
        "min_30",
        "recent_trend_7",
    ]