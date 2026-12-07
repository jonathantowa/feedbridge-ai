"""Ollama/Qwen 호출 전용 모듈.

업무 데이터 조회와 집계는 이 모듈에 두지 않고, 선집계된 결과만 받아 자연어로 설명한다.
"""
from __future__ import annotations

import pandas as pd
from ollama import Client, ResponseError

from feedbridge_ai.settings import Settings, get_settings


class OllamaAgentError(RuntimeError):
    """Ollama 연결·응답 생성 오류."""


def _format_context(frame: pd.DataFrame, aggregate: pd.DataFrame | None = None) -> str:
    aggregate = aggregate if aggregate is not None else frame
    # 복합 자연어 질문도 전체 위험 결과를 모델에 보내지 않는다.
    # Python이 우선순위로 정렬한 상위 행만 설명용 문맥으로 사용한다.
    frame = frame.head(8)
    lines = [
        "[FeedBridge 계산 결과]",
        f"전체 대상: {len(aggregate)}건",
        f"전체 농가 수: {aggregate['farm_id'].nunique()}개",
        f"전체 상품 수: {aggregate['product_id'].nunique()}개",
        "",
        "[질문과 관련된 결과]",
    ]
    labels = {"farm_name":"농가", "product_name":"상품", "risk_label":"위험 상태",
              "predicted_daily_average_kg":"예상 일평균 소비량(kg)", "reported_stock_kg":"현재 재고(kg)",
              "estimated_depletion_days":"예상 소진일", "delivery_lead_days":"배송 소요일",
              "recommended_supply_kg":"권장 공급량(kg)"}
    for row in frame.itertuples(index=False):
        values = []
        for name in ("farm_name", "product_name", "risk_label", "predicted_daily_average_kg",
                     "reported_stock_kg", "estimated_depletion_days", "delivery_lead_days",
                     "recommended_supply_kg"):
            if hasattr(row, name):
                values.append(f"{labels[name]}={getattr(row, name)}")
        lines.append(" | ".join(values))
    return "\n".join(lines)


def _system_prompt() -> str:
    return (
        "당신은 FeedBridge 사료 공급 운영 AI 에이전트입니다. "
        "제공된 FeedBridge 계산 결과만 근거로 한국어로 답하세요. "
        "수치나 대상을 만들지 말고, 결과에 없는 정보는 확인할 수 없다고 설명하세요. "
        "Python이 계산한 수치와 위험 등급은 변경하지 말고 짧고 실무적으로 답하세요. "
        "사용자가 무엇을 질문할 수 있는지, 어떤 질문을 하면 되는지 묻는 경우에는 "
        "재고 현황·소비량·공급업체·예측·공급 범위와 대표 질문 예시를 안내하세요. "
        "그런 안내 질문에 대해 데이터가 없다고 말하지 마세요. "
        "DB 테이블명, 컬럼명, 내부 파라미터명, ID 필드명은 사용자에게 절대 노출하지 말고 "
        "반드시 농가명·상품명·현재 재고·예상 소진일·권장 공급량 같은 업무용 한국어 표현으로 바꾸세요."
    )


def ask_ollama(
        question: str,
        result_frame: pd.DataFrame,
        settings: Settings | None = None,
        extra_context: str | None = None,
) -> str:
    """선집계 결과를 Qwen에 전달해 자연어 설명을 생성한다."""
    settings = settings or get_settings()
    context = _format_context(result_frame)
    if extra_context:
        context = f"{extra_context}\n\n{context}"
    # Qwen 2b의 입력 한도를 넘지 않도록 선집계 문맥을 제한한다.
    # 원본 데이터 전체가 아니라 질문 관련 요약만 전달하는 것이 원칙이다.
    max_context_chars = 6500
    if len(context) > max_context_chars:
        context = context[:max_context_chars].rsplit("\n", 1)[0]
        context += "\n(문맥이 길어 관련 요약 일부만 전달했습니다.)"
    try:
        response = Client(host=settings.ollama_base_url).chat(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": _system_prompt()},
                {"role": "user", "content": f"{context}\n\n[사용자 질문]\n{question.strip()}"},
            ],
            options={"temperature": 0.2, "num_ctx": 2048, "num_predict": 256},
            think=False,
        )
    except ResponseError as error:
        if "prompt is longer" in str(error.error).lower() or "context length" in str(error.error).lower():
            raise OllamaAgentError("질문에 필요한 데이터가 많아 요약 범위를 줄여 다시 질문해 주세요. 농가명·상품명·기간을 함께 지정하면 더 빠르게 답할 수 있습니다.") from error
        raise OllamaAgentError(f"Ollama 응답 생성에 실패했습니다: {error.error}") from error
    except Exception as error:
        raise OllamaAgentError("Ollama 서버에 연결하지 못했습니다. 실행 상태와 모델명을 확인하세요.") from error
    answer = response.message.content.strip()
    if not answer:
        raise OllamaAgentError("Ollama가 빈 응답을 반환했습니다.")
    return answer
