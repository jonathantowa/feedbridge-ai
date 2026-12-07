"""V4 CSV를 기준으로 Oracle의 시연용 소비 이력과 재고를 재구성한다."""

from __future__ import annotations

from datetime import datetime

import oracledb
import pandas as pd

from feedbridge_ai.data_source import load_daily_consumptions, load_farms
from feedbridge_ai.settings import Settings, get_settings


def _require_oracle_settings(settings: Settings) -> None:
    if not all((settings.oracle_user, settings.oracle_password, settings.oracle_dsn)):
        raise RuntimeError(".env의 ORACLE_USER, ORACLE_PASSWORD, ORACLE_DSN을 확인하세요.")


def _snapshot_table(connection: oracledb.Connection, table_name: str, settings: Settings) -> None:
    """재구성 전 Oracle 행 전체를 로컬 CSV로 보관한다."""
    query = f"SELECT * FROM {table_name}"
    with connection.cursor() as cursor:
        cursor.execute(query)
        columns = [column[0].lower() for column in cursor.description]
        rows = cursor.fetchall()

    snapshot_dir = settings.data_snapshots_dir
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    pd.DataFrame(rows, columns=columns).to_csv(
        snapshot_dir / f"oracle_before_v4_{table_name.lower()}_{suffix}.csv",
        index=False,
        encoding="utf-8-sig",
    )


def seed_v4_operational_data(
        settings: Settings | None = None,
        history_days: int = 60,
) -> dict[str, int | str]:
    """V4 최근 소비 이력과 270개 현재 재고를 Oracle에 적재한다."""
    settings = settings or get_settings()
    _require_oracle_settings(settings)

    farms = load_farms(settings)
    consumptions = load_daily_consumptions(settings)
    max_usage_date = consumptions["usage_date"].max()
    min_usage_date = max_usage_date - pd.Timedelta(days=history_days - 1)
    recent_consumptions = consumptions[
        consumptions["usage_date"] >= min_usage_date
    ].copy()

    recent_consumptions["usage_date"] = recent_consumptions["usage_date"].dt.date
    latest_seven = recent_consumptions[
        pd.to_datetime(recent_consumptions["usage_date"])
        >= max_usage_date - pd.Timedelta(days=6)
    ]

    daily_average = (
        latest_seven.groupby(["farm_id", "product_id"], as_index=False)["consumed_kg"]
        .mean()
        .rename(columns={"consumed_kg": "daily_average_kg"})
    )

    coverage_days = [3, 6, 12]
    daily_average["coverage_days"] = daily_average.apply(
        lambda row: coverage_days[(int(row.farm_id) * 13 + int(row.product_id) * 7) % 3],
        axis=1,
    )
    daily_average["reported_stock_kg"] = (
        daily_average["daily_average_kg"] * daily_average["coverage_days"]
    ).round(2)
    reported_at = (max_usage_date + pd.Timedelta(hours=18)).to_pydatetime()

    with oracledb.connect(
            user=settings.oracle_user,
            password=settings.oracle_password,
            dsn=settings.oracle_dsn,
    ) as connection:
        _snapshot_table(connection, "farm_daily_consumptions", settings)
        _snapshot_table(connection, "farm_feed_profiles", settings)

        with connection.cursor() as cursor:
            # V4의 사업자 구분을 Oracle 농가 마스터에 반영한다.
            cursor.executemany(
                "UPDATE farms SET business_id = :1 WHERE farm_id = :2",
                [
                    (int(row.business_id), int(row.farm_id))
                    for row in farms.itertuples()
                ],
            )

            cursor.execute("DELETE FROM farm_feed_profiles")
            cursor.execute("DELETE FROM farm_daily_consumptions")

            cursor.executemany(
                """
                INSERT INTO farm_daily_consumptions (
                    farm_id, product_id, usage_date, consumed_kg, data_source
                ) VALUES (:1, :2, :3, :4, 'SIMULATED')
                """,
                [
                    (
                        int(row.farm_id),
                        int(row.product_id),
                        row.usage_date,
                        float(row.consumed_kg),
                    )
                    for row in recent_consumptions.itertuples()
                ],
            )

            profiles_to_insert = [
                (
                    int(row.farm_id),
                    int(row.product_id),
                    float(row.reported_stock_kg),
                    reported_at,
                )
                for row in daily_average.itertuples()
            ]
            cursor.executemany(
                """
                INSERT INTO farm_feed_profiles (
                    farm_id, product_id, reported_stock_kg, reported_at, data_source
                ) VALUES (:1, :2, :3, :4, 'SIMULATED')
                """,
                profiles_to_insert,
            )

        connection.commit()

    return {
        "history_days": history_days,
        "consumption_rows": len(recent_consumptions),
        "profile_pairs": len(daily_average),
        "profiles_inserted": len(profiles_to_insert),
        "forecast_base_date": str(max_usage_date.date()),
    }


if __name__ == "__main__":
    print(seed_v4_operational_data())
