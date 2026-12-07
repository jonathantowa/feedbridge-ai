"""Oracle의 농가별 사료 보유량을 읽는 데이터 소스."""

from __future__ import annotations

import oracledb
import pandas as pd

from feedbridge_ai.settings import Settings, get_settings


class OracleDataSourceError(RuntimeError):
    """Oracle 연결 또는 재고 조회를 수행할 수 없을 때 발생한다."""


def _require_connection_settings(settings: Settings) -> None:
    """Oracle 연결에 필요한 환경변수가 모두 설정됐는지 확인한다."""
    missing = [
        name for name, value in {
            "ORACLE_USER": settings.oracle_user,
            "ORACLE_PASSWORD": settings.oracle_password,
            "ORACLE_DSN": settings.oracle_dsn,
        }.items() if not value
    ]

    if missing:
        raise OracleDataSourceError(
            ".env에 Oracle 연결 정보를 입력하세요: " + ", ".join(missing)
        )


def load_current_feed_profiles(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """farm_feed_profiles의 농가·상품별 현재 보고 재고를 읽는다."""
    settings = settings or get_settings()
    _require_connection_settings(settings)

    query = """
        SELECT
            profile.farm_id,
            profile.product_id,
            profile.reported_stock_kg,
            profile.reported_at,
            farm.delivery_lead_days AS oracle_delivery_lead_days
        FROM farm_feed_profiles profile
        JOIN farms farm ON farm.farm_id = profile.farm_id
        WHERE profile.reported_stock_kg IS NOT NULL
    """

    try:
        with oracledb.connect(
                user=settings.oracle_user,
                password=settings.oracle_password,
                dsn=settings.oracle_dsn,
        ) as connection:
            stock_frame = pd.read_sql(query, con=connection)
    except oracledb.Error as error:
        raise OracleDataSourceError(
            f"Oracle 재고 조회에 실패했습니다: {error}"
        ) from error

    if stock_frame.empty:
        raise OracleDataSourceError(
            "farm_feed_profiles에 보고된 재고가 없습니다."
        )

    # Oracle은 별칭을 지정하지 않은 컬럼명을 대문자로 반환한다.
    stock_frame.columns = [str(column).lower() for column in stock_frame.columns]

    stock_frame["farm_id"] = pd.to_numeric(
        stock_frame["farm_id"], errors="raise",
    ).astype("int64")
    stock_frame["product_id"] = pd.to_numeric(
        stock_frame["product_id"], errors="raise",
    ).astype("int64")
    stock_frame["reported_stock_kg"] = pd.to_numeric(
        stock_frame["reported_stock_kg"], errors="raise",
    )
    stock_frame["reported_at"] = pd.to_datetime(
        stock_frame["reported_at"], errors="raise",
    )

    return stock_frame


def load_business_farm_ids(
        business_id: int,
        settings: Settings | None = None,
) -> set[int]:
    """Oracle farms 마스터에서 사업자에 소속된 농가 ID를 조회한다."""
    settings = settings or get_settings()
    _require_connection_settings(settings)
    query = "SELECT farm_id FROM farms WHERE business_id = :business_id"
    try:
        with oracledb.connect(
                user=settings.oracle_user,
                password=settings.oracle_password,
                dsn=settings.oracle_dsn,
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute(query, business_id=int(business_id))
                return {int(row[0]) for row in cursor.fetchall()}
    except oracledb.Error as error:
        raise OracleDataSourceError(
            f"Oracle 사업자 농가 조회에 실패했습니다: {error}"
        ) from error
