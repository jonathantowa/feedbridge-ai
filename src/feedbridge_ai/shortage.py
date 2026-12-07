"""예측 소비량·현재 재고·배송 소요일을 결합해 부족 위험을 계산한다."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from feedbridge_ai.models.xgboost_consumption import (
    predict_next_seven_days_consumption,
    summarize_seven_day_forecast,
)
from feedbridge_ai.oracle_source import load_current_feed_profiles
from feedbridge_ai.settings import Settings, get_settings

RISK_PRIORITY = {
    "URGENT": 1,
    "CHECK": 2,
    "NORMAL": 3,
}

RISK_LABEL = {
    "URGENT": "긴급",
    "CHECK": "확인 필요",
    "NORMAL": "양호",
}


class ShortageError(ValueError):
    """부족 위험 계산에 필요한 입력 데이터가 올바르지 않을 때 발생한다."""


def _require_columns(
        frame: pd.DataFrame,
        required_columns: set[str],
        frame_name: str,
) -> None:
    """필수 컬럼 누락 여부를 검사한다."""
    missing_columns = required_columns - set(frame.columns)

    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ShortageError(
            f"{frame_name}에 필수 컬럼이 없습니다: {missing_text}"
        )


def _get_risk_level(
        estimated_depletion_days: float,
        delivery_lead_days: int,
) -> str:
    """소진 예상일과 배송 소요일 기준으로 위험 등급을 결정한다."""
    if estimated_depletion_days <= max(3, delivery_lead_days):
        return "URGENT"

    if estimated_depletion_days <= 7:
        return "CHECK"

    return "NORMAL"


def calculate_shortage_risk(
        forecast_frame: pd.DataFrame,
        stock_frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    7일 반복 예측 소비량과 현재 재고를 결합해 부족 위험을 계산한다.

    forecast_frame 필수 컬럼:
    - farm_id, product_id, predicted_7d_total_kg,
      predicted_daily_average_kg, delivery_lead_days

    stock_frame 필수 컬럼:
    - farm_id, product_id, reported_stock_kg, reported_at
    """
    _require_columns(
        forecast_frame,
        {
            "farm_id",
            "product_id",
            "predicted_7d_total_kg",
            "predicted_daily_average_kg",
            "delivery_lead_days",
        },
        "예측 데이터",
    )

    _require_columns(
        stock_frame,
        {
            "farm_id",
            "product_id",
            "reported_stock_kg",
            "reported_at",
        },
        "재고 데이터",
    )

    forecast = forecast_frame.copy()
    stock = stock_frame.copy()

    forecast["predicted_7d_total_kg"] = pd.to_numeric(
        forecast["predicted_7d_total_kg"],
        errors="raise",
    ).clip(lower=0)

    forecast["predicted_daily_average_kg"] = pd.to_numeric(
        forecast["predicted_daily_average_kg"],
        errors="raise",
    ).clip(lower=0)

    forecast["delivery_lead_days"] = pd.to_numeric(
        forecast["delivery_lead_days"],
        errors="coerce",
    ).fillna(0).clip(lower=0).astype(int)

    stock["reported_stock_kg"] = pd.to_numeric(
        stock["reported_stock_kg"],
        errors="raise",
    ).clip(lower=0)

    stock["reported_at"] = pd.to_datetime(
        stock["reported_at"],
        errors="raise",
    )

    latest_stock = (
        stock.sort_values("reported_at")
        .drop_duplicates(
            subset=["farm_id", "product_id"],
            keep="last",
        )
    )

    result = forecast.merge(
        latest_stock[
            [
                "farm_id",
                "product_id",
                "reported_stock_kg",
                "reported_at",
                "oracle_delivery_lead_days",
            ]
        ],
        on=["farm_id", "product_id"],
        how="left",
        validate="one_to_one",
    )

    if result["reported_stock_kg"].isna().any():
        missing_count = int(result["reported_stock_kg"].isna().sum())

        raise ShortageError(
            f"현재 재고 정보가 없는 농가·상품 예측이 {missing_count}건 있습니다."
        )

    result["delivery_lead_days"] = pd.to_numeric(
        result["oracle_delivery_lead_days"],
        errors="coerce",
    ).fillna(result["delivery_lead_days"]).clip(lower=0).astype(int)

    result["expected_7d_consumption_kg"] = result["predicted_7d_total_kg"]

    result["estimated_depletion_days"] = result.apply(
        lambda row: (
            float("inf")
            if row["predicted_daily_average_kg"] <= 0
            else row["reported_stock_kg"]
                 / row["predicted_daily_average_kg"]
        ),
        axis=1,
    )

    result["risk_level"] = result.apply(
        lambda row: _get_risk_level(
            row["estimated_depletion_days"],
            row["delivery_lead_days"],
        ),
        axis=1,
    )

    result["risk_label"] = result["risk_level"].map(RISK_LABEL)
    result["risk_priority"] = result["risk_level"].map(RISK_PRIORITY)

    result["recommended_supply_kg"] = (
            (
                    result["expected_7d_consumption_kg"]
                    + result["predicted_daily_average_kg"]
                    * result["delivery_lead_days"]
            )
            - result["reported_stock_kg"]
    ).clip(lower=0).round(2)

    return result.sort_values(
        [
            "risk_priority",
            "estimated_depletion_days",
            "farm_id",
            "product_id",
        ],
    ).reset_index(drop=True)


def save_shortage_result(
        shortage_frame: pd.DataFrame,
        settings: Settings | None = None,
) -> Path:
    """부족 위험 계산 결과를 CSV 파일로 저장한다."""
    settings = settings or get_settings()
    settings.prediction_artifacts_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
            settings.prediction_artifacts_dir / "shortage_risk_result.csv"
    )

    shortage_frame.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )

    return output_path


def calculate_and_save_oracle_shortage_risk(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """Oracle 재고와 XGBoost 7일 예측으로 부족 위험 결과를 생성·저장한다."""
    settings = settings or get_settings()
    daily_forecast = predict_next_seven_days_consumption(settings)
    forecast_summary = summarize_seven_day_forecast(daily_forecast)
    stock_frame = load_current_feed_profiles(settings)

    shortage_frame = calculate_shortage_risk(
        forecast_summary,
        stock_frame,
    )
    save_shortage_result(shortage_frame, settings)
    return shortage_frame
