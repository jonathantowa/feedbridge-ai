from feedbridge_ai.llm.ai_agent_answer import answer_business_question, selected_tables


def _tables():
    return {
        "farms": [{"farm_id": 1, "farm_name": "A 농가"}, {"farm_id": 2, "farm_name": "B 농가"}],
        "products": [{"product_id": 10, "product_name": "볏짚"}],
        "farm_feed_profiles": [
            {"farm_id": 1, "product_id": 10, "reported_stock_kg": 100, "reported_at": "2026-12-03"},
            {"farm_id": 2, "product_id": 10, "reported_stock_kg": 20, "reported_at": "2026-12-03"},
        ],
        "farm_daily_consumptions": [
            {"farm_id": 1, "product_id": 10, "usage_date": "2026-12-01", "consumed_kg": 5},
            {"farm_id": 1, "product_id": 10, "usage_date": "2026-12-02", "consumed_kg": 7},
        ],
        "suppliers": [{"supplier_id": 3, "supplier_name": "C 업체"}],
        "supplier_products": [{"supplier_id": 3, "product_id": 10, "lead_time_days": 2, "is_active": "Y"}],
    }


def test_stock_total_does_not_multiply_by_consumption_rows():
    assert "120.00kg" in answer_business_question("총 보유량은?", _tables())


def test_supplier_product_relation_and_lead_time():
    answer = answer_business_question("C 업체가 취급하는 상품과 납품 소요일은?", _tables())
    assert "C 업체 → 볏짚: 납품 2일" in answer


def test_farm_question_selects_farm_table():
    assert selected_tables("관리 중인 농가가 몇 개야?") == ["farms"]
    assert "2건" in answer_business_question("관리 중인 농가가 몇 개야?", _tables())


def test_product_type_question_returns_product_list():
    answer = answer_business_question("상품 종류는 어떻게 돼?", _tables())
    assert "현재 사업자 상품은 총 1종" in answer
    assert "볏짚" in answer
