from feedbridge_ai.llm import ai_agent_oracle


def test_every_operational_query_binds_business_id(monkeypatch):
    calls = []

    class Cursor:
        description = [("FARM_ID",)]

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def execute(self, sql, **params):
            calls.append((sql, params))

        def __iter__(self):
            return iter([(1,)])

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def cursor(self):
            return Cursor()

    monkeypatch.setattr(ai_agent_oracle, "_require_connection_settings", lambda _: None)
    monkeypatch.setattr(ai_agent_oracle.oracledb, "connect", lambda **_: Connection())
    settings = ai_agent_oracle.get_settings()
    result = ai_agent_oracle.load_business_tables(7, settings)
    assert set(result) == set(ai_agent_oracle.TABLES)
    assert all(params == {"business_id": 7} for _, params in calls)
    assert all(":business_id" in sql for sql, _ in calls)
    for table in ("farm_feed_profiles", "farm_daily_consumptions", "supplier_products"):
        sql = ai_agent_oracle.TABLES[table][1]
        assert sql.count("business_id = :business_id") == 2
