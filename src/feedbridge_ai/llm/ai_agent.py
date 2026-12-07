"""Ollama Qwen 기반 FeedBridge 운영 챗봇."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
from ollama import Client, ResponseError

from feedbridge_ai.settings import Settings, get_settings
from feedbridge_ai.llm.ai_agent_oracle import load_business_tables
from feedbridge_ai.llm.ai_agent_answer import answer_business_question, business_context, selected_tables
from feedbridge_ai.llm.ai_agent_ollama import OllamaAgentError, ask_ollama

# GTX 1060 3GB 환경에서도 대기 시간을 과도하게 늘리지 않도록,
# 우선순위 질문에 필요한 대상만 LLM 문맥으로 전달한다.
MAX_CONTEXT_ROWS = 5


class ChatbotError(RuntimeError):
    """챗봇 실행에 필요한 계산 결과 또는 Ollama 연결이 없을 때 발생한다."""


def _build_agent_snapshot(tables: dict[str, list[dict]], shortage_frame: pd.DataFrame) -> str:
    """Ollama에 항상 전달할 사업자 핵심 요약 스냅샷."""
    stock = sum(float(row.get("reported_stock_kg") or 0) for row in tables["farm_feed_profiles"])
    consumption = sum(float(row.get("consumed_kg") or 0) for row in tables["farm_daily_consumptions"])
    suppliers = ", ".join(str(row.get("supplier_name")) for row in tables["suppliers"][:10]) or "등록 없음"
    risk_rows = shortage_frame.sort_values(["risk_priority", "estimated_depletion_days"]).head(5) if not shortage_frame.empty and "risk_priority" in shortage_frame else None
    risks = ", ".join(f"{row.farm_name}/{row.product_name}" for row in risk_rows.itertuples()) if risk_rows is not None and not risk_rows.empty else "확인된 상위 위험 대상 없음"
    return ("[현재 사업자 핵심 요약]\n"
            f"관리 농가 {len(tables['farms'])}개, 등록 상품 {len(tables['products'])}종, 총 보고 재고 {stock:,.2f}kg\n"
            f"최근 소비 데이터 합계 {consumption:,.2f}kg, 공급업체: {suppliers}\n"
            f"부족 위험 상위 대상: {risks}")


def _require_columns(
        shortage_frame: pd.DataFrame,
) -> None:
    """챗봇 답변에 필요한 부족 위험 결과 컬럼을 확인한다."""
    required_columns = {
        "farm_id",
        "farm_name",
        "product_id",
        "product_name",
        "predicted_daily_average_kg",
        "reported_stock_kg",
        "estimated_depletion_days",
        "delivery_lead_days",
        "risk_level",
        "risk_label",
        "recommended_supply_kg",
    }

    missing_columns = required_columns - set(shortage_frame.columns)

    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ChatbotError(
            f"부족 위험 결과에 필요한 컬럼이 없습니다: {missing_text}"
        )


def _select_context_rows(
        question: str,
        shortage_frame: pd.DataFrame,
) -> pd.DataFrame:
    """질문에 특정 농가·상품이 있으면 우선 선택하고, 없으면 위험 순으로 선택한다."""
    searchable_columns = [
        "farm_id",
        "farm_name",
        "product_id",
        "product_name",
    ]

    question_text = question.lower()
    matched_rows = pd.Series(False, index=shortage_frame.index)

    for column in searchable_columns:
        matched_rows |= shortage_frame[column].astype(str).str.lower().str.contains(
            question_text,
            regex=False,
        )

    selected = shortage_frame[matched_rows]

    if selected.empty:
        selected = shortage_frame.sort_values(
            [
                "risk_priority",
                "estimated_depletion_days",
                "farm_id",
                "product_id",
            ],
        ).head(MAX_CONTEXT_ROWS)

    return selected.head(MAX_CONTEXT_ROWS).copy()


def _format_context(
        shortage_frame: pd.DataFrame,
        aggregate_frame: pd.DataFrame | None = None,
) -> str:
    """LLM에 전달할 계산 결과를 읽기 쉬운 텍스트로 구성한다."""
    aggregate_frame = aggregate_frame if aggregate_frame is not None else shortage_frame
    total_count = len(aggregate_frame)
    urgent_count = int((aggregate_frame["risk_level"] == "URGENT").sum())
    check_count = int((aggregate_frame["risk_level"] == "CHECK").sum())
    normal_count = int((aggregate_frame["risk_level"] == "NORMAL").sum())

    lines = [
        "[FeedBridge 계산 결과]",
        f"전체 대상: {total_count}건",
        f"전체 농가 수: {aggregate_frame['farm_id'].nunique()}개",
        f"전체 상품 수: {aggregate_frame['product_id'].nunique()}개",
        f"긴급: {urgent_count}건 / 확인 필요: {check_count}건 / 양호: {normal_count}건",
        "",
        "[질문과 관련된 농가·상품 목록]",
    ]

    for row in shortage_frame.itertuples(index=False):
        depletion_days = (
            "소진 없음"
            if pd.isna(row.estimated_depletion_days)
               or row.estimated_depletion_days == float("inf")
            else f"{row.estimated_depletion_days:.1f}일"
        )

        lines.append(
            " | ".join(
                [
                    f"농가={row.farm_name}(ID:{row.farm_id})",
                    f"상품={row.product_name}(ID:{row.product_id})",
                    f"상태={row.risk_label}",
                    f"예측 일소비량={row.predicted_daily_average_kg:.2f}kg",
                    f"현재 재고={row.reported_stock_kg:.2f}kg",
                    f"예상 소진={depletion_days}",
                    f"배송 소요일={row.delivery_lead_days}일",
                    f"권장 공급량={row.recommended_supply_kg:.2f}kg",
                ]
            )
        )

    return "\n".join(lines)


def _build_system_prompt() -> str:
    """계산 결과만 근거로 답하도록 Qwen의 역할을 제한한다."""
    return """
당신은 FeedBridge 사료 공급 운영 보조 챗봇입니다.
반드시 제공된 [FeedBridge 계산 결과]만 근거로 한국어로 답변하세요.

규칙:
1. 수치, 농가, 상품, 위험 등급을 임의로 만들거나 추측하지 마세요.
2. 계산 결과에 없는 정보는 "현재 계산 결과에서 확인할 수 없습니다."라고 답하세요.
3. 긴급 또는 확인 필요 대상은 농가명, 상품명, 예상 소진일, 권장 공급량을 포함하세요.
4. 답변은 핵심만 짧고 실무적으로 작성하세요.
   단, 전체 농가 수·상품 수처럼 집계값을 묻는 질문은 제공된 전체 집계값을 우선 사용하세요.
5. 소비량 예측값과 위험 등급은 이미 Python 모델과 업무 규칙이 계산한 값입니다.
   이를 변경하거나 재계산하지 말고 설명만 하세요.
""".strip()


def _answer_count_question(question: str, shortage_frame: pd.DataFrame) -> str | None:
    """단순한 전체 건수 질문은 LLM 추론 없이 정확한 집계값으로 답한다."""
    text = question.replace(" ", "").lower()
    if any(token in text for token in ("농가몇", "농가수", "관리중인농가", "관리농가")):
        return f"현재 사업자 기준 관리 중인 농가는 총 {shortage_frame['farm_id'].nunique()}개입니다."
    if any(token in text for token in ("상품몇", "상품수", "상품종류", "상품목록", "사료종류")):
        return f"현재 사업자 기준 등록된 상품은 총 {shortage_frame['product_id'].nunique()}종입니다."
    return None


def _answer_summary_question(question: str, shortage_frame: pd.DataFrame) -> str | None:
    """화면의 주요 표 요약 질문은 전체 범위를 사용해 결정적으로 답한다."""
    text = question.replace(" ", "").lower()
    if any(token in text for token in ("보유량", "재고", "사료보유")) and any(token in text for token in ("얼마", "총", "합계", "현황")):
        total = shortage_frame["reported_stock_kg"].sum()
        return f"현재 사업자 기준 총 사료 보유량은 {total:,.2f}kg입니다."
    if any(token in text for token in ("일일소비", "소비량", "평균소비")) and any(token in text for token in ("얼마", "총", "평균", "현황")):
        average = shortage_frame["predicted_daily_average_kg"].mean()
        return f"현재 사업자 기준 예측 일평균 소비량은 {average:,.2f}kg입니다."
    return None


def ask_chatbot(
        question: str,
        shortage_frame: pd.DataFrame,
        settings: Settings | None = None,
        extra_context: str | None = None,
        business_data: bool = False,
) -> str:
    """부족 위험 계산 결과를 근거로 Qwen에게 운영 질문을 전달한다."""
    if not question or not question.strip():
        raise ChatbotError("질문을 입력하세요.")

    settings = settings or get_settings()
    _require_columns(shortage_frame)

    if not business_data:
        deterministic_answer = _answer_count_question(question, shortage_frame)
        if deterministic_answer is not None:
            return deterministic_answer
        deterministic_answer = _answer_summary_question(question, shortage_frame)
        if deterministic_answer is not None:
            return deterministic_answer

    selected_rows = _select_context_rows(question, shortage_frame)
    context = _format_context(selected_rows, aggregate_frame=shortage_frame)
    if extra_context:
        context = f"{extra_context}\n\n{context}"

    try:
        client = Client(host=settings.ollama_base_url)
        response = client.chat(
            model=settings.ollama_model,
            messages=[
                {
                    "role": "system",
                    "content": _build_system_prompt(),
                },
                {
                    "role": "user",
                    "content": (
                        f"{context}\n\n"
                        f"[사용자 질문]\n{question.strip()}"
                    ),
                },
            ],
            options={
                "temperature": 0.2,
                "num_ctx": 2048,
                # 우선 공급 대상과 근거를 끝까지 출력할 수 있도록 여유를 둔다.
                # 지나치게 긴 보고서가 되지 않도록 256토큰으로 제한한다.
                "num_predict": 256,
            },
            think=False,
        )
    except ResponseError as error:
        raise ChatbotError(
            f"Ollama 응답 생성에 실패했습니다: {error.error}"
        ) from error
    except Exception as error:
        raise ChatbotError(
            "Ollama 서버에 연결하지 못했습니다. "
            "Ollama 실행 상태와 모델명을 확인하세요."
        ) from error

    answer = response.message.content.strip()

    if not answer:
        raise ChatbotError("Ollama가 빈 응답을 반환했습니다.")

    return answer


def load_saved_shortage_result(
        settings: Settings | None = None,
) -> pd.DataFrame:
    """저장된 부족 위험 CSV 결과를 읽는다."""
    settings = settings or get_settings()

    result_path: Path = (
            settings.prediction_artifacts_dir / "shortage_risk_result.csv"
    )

    if not result_path.is_file():
        raise ChatbotError(
            f"부족 위험 결과 파일이 없습니다: {result_path}\n"
            "먼저 shortage.py로 부족 위험 결과를 생성하세요."
        )

    return pd.read_csv(result_path, encoding="utf-8-sig")


def ask_saved_result_chatbot(
        question: str,
        settings: Settings | None = None,
) -> str:
    """저장된 부족 위험 결과를 사용해 질문에 답한다."""
    settings = settings or get_settings()
    shortage_frame = load_saved_shortage_result(settings)

    return ask_chatbot(
        question=question,
        shortage_frame=shortage_frame,
        settings=settings,
    )


def ask_business_result_chatbot(
        question: str,
        business_id: int,
        intent_code: str | None = None,
        settings: Settings | None = None,
) -> str:
    """버튼 요청만 Python에서 계산하고, 자유 입력은 항상 Ollama에 위임한다."""
    settings = settings or get_settings()
    # 자연어 질문은 표현별 분기를 거치지 않고 항상 에이전트로 보낸다.
    tables = load_business_tables(business_id, settings)
    tables = {name: tables.get(name, []) for name in (
        "farms", "products", "farm_feed_profiles", "farm_daily_consumptions",
        "suppliers", "supplier_products",
    )}
    if intent_code and not intent_code.startswith("예측·공급:"):
        direct_answer = answer_business_question(question, tables)
        if direct_answer is not None:
            return direct_answer
    try:
        from feedbridge_ai.business_forecast import read_result
        result = read_result(business_id)
        shortage_frame = pd.DataFrame(result['items']) if result and result['items'] else pd.DataFrame(columns=['farm_id','product_id'])
        farm_ids = {row["farm_id"] for row in tables["farms"]}
        product_ids = {row["product_id"] for row in tables["products"]}
        scoped_frame = shortage_frame[
            shortage_frame["farm_id"].isin(farm_ids) &
            shortage_frame["product_id"].isin(product_ids)
        ].copy()
    except ChatbotError:
        scoped_frame = pd.DataFrame()
    if intent_code and intent_code.startswith("예측·공급:") and scoped_frame.empty:
        return "현재 사업자의 예측 결과가 없습니다. AI 소비량 예측 화면에서 최신 데이터로 분석해 주세요."
    if scoped_frame.empty:
        scoped_frame = pd.DataFrame(columns=["farm_id", "product_id", "risk_level"])

    if intent_code and intent_code.startswith("예측·공급:") and not scoped_frame.empty:
        if "우선 공급" in question or "권장 공급량" in question:
            rows = scoped_frame[scoped_frame['recommended_supply_kg'].notna()].sort_values(["risk_priority", "estimated_depletion_days"]).head(5)
            return "우선 공급 대상과 권장 공급량입니다:\n" + "\n".join(
                f"- {row.farm_name} / {row.product_name}: {row.recommended_supply_kg:,.2f}kg"
                for row in rows.itertuples()
            )
        if "예상 소진일" in question or "부족" in question:
            rows = scoped_frame[scoped_frame['estimated_depletion_days'].notna()].sort_values(["estimated_depletion_days", "risk_priority"]).head(5)
            return "예상 소진일이 빠른 농가·상품입니다:\n" + "\n".join(
                f"- {row.farm_name} / {row.product_name}: {row.estimated_depletion_days:.1f}일"
                for row in rows.itertuples()
            )
        if "7일" in question and "소비량" in question:
            return f"현재 사업자 기준 향후 7일 예상 소비량은 {scoped_frame['expected_7d_consumption_kg'].sum():,.2f}kg입니다."

    try:
        return ask_ollama(
            question=question,
            result_frame=scoped_frame,
            settings=settings,
            extra_context=_build_agent_snapshot(tables, scoped_frame) + "\n\n" + business_context(question, tables),
        )
    except OllamaAgentError as error:
        raise ChatbotError(str(error)) from error


if __name__ == "__main__":
    user_question = input("FeedBridge 운영 질문: ").strip()

    if user_question:
        print()
        print(ask_saved_result_chatbot(user_question))
