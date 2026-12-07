"""원본 CSV 데이터를 읽고 예측용 DataFrame을 구성한다."""

from pathlib import Path

import pandas as pd

from feedbridge_ai.settings import Settings, get_settings


class DataSourceError(ValueError):
    """CSV 경로 또는 데이터 구조가 기대와 다를 때 발생한다."""


def _resolve_raw_directory(settings: Settings) -> Path:
    """원본 CSV가 위치한 data/raw 폴더를 확인한다."""
    raw_dir = settings.data_raw_dir

    if raw_dir.is_dir():
        return raw_dir

    raise DataSourceError(
        f"원본 데이터 폴더를 찾을 수 없습니다: {raw_dir}\n"
        "CSV 파일을 data/raw에 배치하세요."
    )


def _read_csv(file_name: str, settings: Settings) -> pd.DataFrame:
    """UTF-8 BOM을 포함할 수 있는 CSV 파일을 읽는다."""
    csv_path = _resolve_raw_directory(settings) / file_name

    if not csv_path.is_file():
        raise DataSourceError(f"CSV 파일을 찾을 수 없습니다: {csv_path}")

    return pd.read_csv(csv_path, encoding="utf-8-sig")


def _require_columns(
        frame: pd.DataFrame,
        required_columns: set[str],
        source_name: str,
) -> None:
    """필수 컬럼 누락 여부를 확인한다."""
    missing = required_columns - set(frame.columns)

    if missing:
        missing_text = ", ".join(sorted(missing))
        raise DataSourceError(
            f"{source_name}에 필수 컬럼이 없습니다: {missing_text}"
        )


def load_daily_consumptions(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """농가·상품·사용일별 사료 소비 기록을 읽는다."""
    settings = settings or get_settings()

    consumptions = _read_csv("farm_daily_consumptions.csv", settings)

    _require_columns(
        consumptions,
        {
            "consumption_id",
            "farm_id",
            "product_id",
            "usage_date",
            "consumed_kg",
            "data_source",
        },
        "farm_daily_consumptions.csv",
    )

    consumptions["consumption_id"] = pd.to_numeric(
        consumptions["consumption_id"],
        errors="raise",
    ).astype("int64")

    consumptions["farm_id"] = pd.to_numeric(
        consumptions["farm_id"],
        errors="raise",
    ).astype("int64")

    consumptions["product_id"] = pd.to_numeric(
        consumptions["product_id"],
        errors="raise",
    ).astype("int64")

    consumptions["usage_date"] = pd.to_datetime(
        consumptions["usage_date"],
        errors="raise",
    )

    consumptions["consumed_kg"] = pd.to_numeric(
        consumptions["consumed_kg"],
        errors="raise",
    ).astype("float64")

    duplicate_count = consumptions.duplicated(
        subset=["farm_id", "product_id", "usage_date"],
    ).sum()

    if duplicate_count:
        raise DataSourceError(
            "farm_id, product_id, usage_date 조합이 중복되었습니다: "
            f"{duplicate_count}건"
        )

    return consumptions.sort_values(
        ["farm_id", "product_id", "usage_date"],
    ).reset_index(drop=True)


def load_products(settings: Settings | None = None) -> pd.DataFrame:
    """상품명·축종·급여단계 정보가 포함된 상품 데이터를 읽는다."""
    settings = settings or get_settings()

    products = _read_csv("products.csv", settings)

    _require_columns(
        products,
        {
            "product_id",
            "product_name",
            "livestock_type",
            "feeding_stage",
            "safety_stock_kg",
        },
        "products.csv",
    )

    products["product_id"] = pd.to_numeric(
        products["product_id"],
        errors="raise",
    ).astype("int64")

    products["safety_stock_kg"] = pd.to_numeric(
        products["safety_stock_kg"],
        errors="coerce",
    )

    return products


def load_farms(settings: Settings | None = None) -> pd.DataFrame:
    """농가명과 배송 소요일 정보가 포함된 농가 데이터를 읽는다."""
    settings = settings or get_settings()

    farms = _read_csv("farms.csv", settings)

    _require_columns(
        farms,
        {
            "farm_id",
            "farm_name",
            "delivery_lead_days",
            "is_active",
        },
        "farms.csv",
    )

    farms["farm_id"] = pd.to_numeric(
        farms["farm_id"],
        errors="raise",
    ).astype("int64")

    farms["delivery_lead_days"] = pd.to_numeric(
        farms["delivery_lead_days"],
        errors="coerce",
    ).fillna(0).astype("int64")

    return farms


def load_consumption_dataset(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """소비량 예측에 필요한 소비·농가·상품 정보를 하나로 결합한다."""
    settings = settings or get_settings()

    consumptions = load_daily_consumptions(settings)

    products = load_products(settings)[
        [
            "product_id",
            "product_name",
            "livestock_type",
            "feeding_stage",
            "safety_stock_kg",
        ]
    ]

    farms = load_farms(settings)[
        [
            "farm_id",
            "farm_name",
            "delivery_lead_days",
            "is_active",
        ]
    ]

    dataset = consumptions.merge(
        products,
        on="product_id",
        how="left",
        validate="many_to_one",
    ).merge(
        farms,
        on="farm_id",
        how="left",
        validate="many_to_one",
    )

    if dataset["product_name"].isna().any():
        raise DataSourceError("소비 기록에 연결되지 않는 상품 ID가 있습니다.")

    if dataset["farm_name"].isna().any():
        raise DataSourceError("소비 기록에 연결되지 않는 농가 ID가 있습니다.")

    return dataset.sort_values(
        ["farm_id", "product_id", "usage_date"],
    ).reset_index(drop=True)
