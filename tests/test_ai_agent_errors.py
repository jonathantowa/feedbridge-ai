import pandas as pd
import pytest

from feedbridge_ai.llm import ai_agent


def _settings(tmp_path):
    settings = ai_agent.get_settings()
    settings = settings.model_copy(update={"artifacts_dir": tmp_path})
    return settings


def test_missing_shortage_result_is_reported(tmp_path):
    with pytest.raises(ai_agent.ChatbotError, match="부족 위험 결과 파일이 없습니다"):
        ai_agent.ask_saved_result_chatbot(
            "이번 주 우선 공급 대상은?",
            _settings(tmp_path),
        )


def test_ollama_connection_error_is_reported(monkeypatch):
    frame = pd.DataFrame({
        "farm_id": [1], "farm_name": ["테스트 농가"],
        "product_id": [1], "product_name": ["테스트 사료"],
        "predicted_daily_average_kg": [10.0], "reported_stock_kg": [20.0],
        "estimated_depletion_days": [2.0], "delivery_lead_days": [1],
        "risk_level": ["URGENT"], "risk_label": ["긴급"],
        "recommended_supply_kg": [50.0], "risk_priority": [1],
    })

    class OfflineClient:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("offline")

    monkeypatch.setattr(ai_agent, "Client", OfflineClient)
    with pytest.raises(ai_agent.ChatbotError, match="Ollama 서버에 연결하지 못했습니다"):
        ai_agent.ask_chatbot("우선 공급 대상은?", frame)
