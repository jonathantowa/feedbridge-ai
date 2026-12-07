"""로그인 사업자 범위의 Oracle 운영 데이터만 읽는다."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from threading import RLock
from time import monotonic

import oracledb

from feedbridge_ai.oracle_source import _require_connection_settings
from feedbridge_ai.settings import Settings, get_settings


TABLES = {
    "farms": ("농가", "SELECT f.* FROM farms f WHERE f.business_id = :business_id"),
    "products": ("상품", "SELECT p.* FROM products p WHERE p.business_id = :business_id"),
    "farm_feed_profiles": ("농가별 사료 보유량", "SELECT fp.* FROM farm_feed_profiles fp JOIN farms f ON f.farm_id = fp.farm_id JOIN products p ON p.product_id = fp.product_id WHERE f.business_id = :business_id AND p.business_id = :business_id"),
    "farm_daily_consumptions": ("농가별 일일 소비량", "SELECT dc.* FROM farm_daily_consumptions dc JOIN farms f ON f.farm_id = dc.farm_id JOIN products p ON p.product_id = dc.product_id WHERE f.business_id = :business_id AND p.business_id = :business_id"),
    "suppliers": ("공급업체", "SELECT s.* FROM suppliers s WHERE s.business_id = :business_id"),
    "supplier_products": ("공급업체별 상품", "SELECT sp.* FROM supplier_products sp JOIN suppliers s ON s.supplier_id = sp.supplier_id JOIN products p ON p.product_id = sp.product_id WHERE s.business_id = :business_id AND p.business_id = :business_id"),
}

# 같은 사업자의 반복 질문에서 Oracle 전체 조회를 매번 수행하지 않도록 한다.
# 운영 데이터 변경이 반영되도록 짧은 TTL을 사용한다.
SNAPSHOT_TTL_SECONDS = 120.0
_snapshot_cache: dict[tuple, tuple[float, dict[str, list[dict]]]] = {}
_snapshot_lock = RLock()


def _value(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    return value


def load_business_tables(
        business_id: int,
        settings: Settings | None = None,
        table_names: list[str] | None = None,
) -> dict[str, list[dict]]:
    """각 조회에 사업자 ID를 바인딩하고 관계 양쪽의 소유권을 확인한다."""
    settings = settings or get_settings()
    _require_connection_settings(settings)
    requested = tuple(table_names or TABLES.keys())
    cache_key = (int(business_id), str(settings.oracle_dsn), *requested)
    now = monotonic()
    with _snapshot_lock:
        cached = _snapshot_cache.get(cache_key)
        if cached and now - cached[0] < SNAPSHOT_TTL_SECONDS:
            return cached[1]
    result = {}
    with oracledb.connect(user=settings.oracle_user, password=settings.oracle_password, dsn=settings.oracle_dsn) as connection:
        for table in requested:
            _, sql = TABLES[table]
            with connection.cursor() as cursor:
                cursor.execute(sql, business_id=int(business_id))
                columns = [column[0].lower() for column in cursor.description]
                result[table] = [dict(zip(columns, map(_value, row))) for row in cursor]
    with _snapshot_lock:
        _snapshot_cache[cache_key] = (monotonic(), result)
    return result


def clear_business_snapshot(business_id: int | None = None) -> None:
    """재고·상품 변경 직후 해당 사업자 스냅샷을 비운다."""
    with _snapshot_lock:
        if business_id is None:
            _snapshot_cache.clear()
        else:
            for key in [key for key in _snapshot_cache if key[0] == int(business_id)]:
                _snapshot_cache.pop(key, None)
