"""FeedBridge AI FastAPI 서비스 진입점."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from feedbridge_ai.llm.ai_agent import (
    ChatbotError,
    ask_business_result_chatbot,
    ask_saved_result_chatbot,
)
from feedbridge_ai.oracle_source import OracleDataSourceError
from feedbridge_ai.shortage import (
    ShortageError,
    calculate_and_save_oracle_shortage_risk,
)
from feedbridge_ai.models.xgboost_consumption import (
    predict_next_day_consumption,
    predict_next_seven_days_consumption,
    summarize_seven_day_forecast,
    train_xgboost_consumption_model,
)
from feedbridge_ai.settings import get_settings

app = FastAPI(
    title="FeedBridge AI API",
    description="사료 소비량 예측, 부족 위험 분석, 운영 챗봇 API",
    version="0.1.0",
)

WEB_DIRECTORY = Path(__file__).resolve().parent / "web"

app.mount(
    "/static",
    StaticFiles(directory=str(WEB_DIRECTORY / "static")),
    name="static",
)

templates = Jinja2Templates(
    directory=str(WEB_DIRECTORY / "templates"),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    """운영 챗봇 질문 요청 형식."""

    question: str = Field(
        min_length=1,
        max_length=500,
        examples=["이번 주 우선 공급 대상은?"],
    )
    intent_code: str | None = Field(default=None, max_length=80)


def _read_json_file(file_path: Path) -> dict:
    """JSON 결과 파일을 읽는다."""
    if not file_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"결과 파일이 없습니다: {file_path.name}",
        )

    return json.loads(file_path.read_text(encoding="utf-8"))


@app.get("/", response_class=HTMLResponse)
def get_home(request: Request):
    """독립 시연용 AI 운영 화면을 제공한다."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/health")
def get_health() -> dict:
    """모델 파일과 부족 위험 결과 파일의 존재 여부를 확인한다."""
    settings = get_settings()

    return {
        "status": "ok",
        "xgboost_model_ready": (
                settings.model_artifacts_dir / "xgboost_consumption.json"
        ).is_file(),
        "gru_model_ready": (
                settings.model_artifacts_dir / "gru_consumption.pt"
        ).is_file(),
        "shortage_result_ready": (
                settings.prediction_artifacts_dir / "shortage_risk_result.csv"
        ).is_file(),
        "ollama_model": settings.ollama_model,
    }


@app.post("/api/models/xgboost/train")
def train_xgboost() -> dict:
    """XGBoost 소비량 예측 모델을 학습하고 결과를 저장한다."""
    try:
        return train_xgboost_consumption_model()
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"XGBoost 학습에 실패했습니다: {error}",
        ) from error


@app.get("/api/models/xgboost/metadata")
def get_xgboost_metadata() -> dict:
    """저장된 XGBoost 모델의 학습·검증 성능 정보를 반환한다."""
    settings = get_settings()

    return _read_json_file(
        settings.model_artifacts_dir
        / "xgboost_consumption_metadata.json"
    )


@app.get("/api/forecasts/xgboost/next-day")
def get_xgboost_next_day_forecast() -> dict:
    """농가·상품별 다음 날 사료 소비량 예측 목록을 반환한다."""
    try:
        forecast_frame = predict_next_day_consumption()

        return {
            "model": "XGBoost",
            "count": len(forecast_frame),
            "items": jsonable_encoder(
                forecast_frame.to_dict(orient="records"),
            ),
        }
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error),
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"다음 날 예측 생성에 실패했습니다: {error}",
        ) from error


@app.get("/api/forecasts/xgboost/seven-days")
def get_xgboost_seven_day_forecast() -> dict:
    """농가·상품별 XGBoost 7일 반복 예측과 집계를 반환한다."""
    try:
        settings = get_settings()
        daily_path = (
            settings.prediction_artifacts_dir
            / "xgboost_7day_forecast_daily.csv"
        )
        summary_path = (
            settings.prediction_artifacts_dir
            / "xgboost_7day_forecast_summary.csv"
        )

        # 화면 조회는 이미 검증된 저장 결과를 우선 사용한다.
        # 결과 파일이 없을 때만 재귀 예측을 수행해 첫 화면의 대기 시간을 줄인다.
        if daily_path.is_file() and summary_path.is_file():
            import pandas as pd

            daily_forecast = pd.read_csv(daily_path, encoding="utf-8-sig")
            summary_forecast = pd.read_csv(summary_path, encoding="utf-8-sig")
        else:
            daily_forecast = predict_next_seven_days_consumption()
            summary_forecast = summarize_seven_day_forecast(daily_forecast)
        return {
            "model": "XGBoost",
            "forecast_days": 7,
            "daily_count": len(daily_forecast),
            "summary_count": len(summary_forecast),
            "daily_items": jsonable_encoder(
                daily_forecast.to_dict(orient="records"),
            ),
            "summary_items": jsonable_encoder(
                summary_forecast.to_dict(orient="records"),
            ),
        }
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"7일 예측 생성에 실패했습니다: {error}",
        ) from error


@app.get("/api/shortages")
def get_shortage_results() -> dict:
    """저장된 부족 위험 계산 결과를 반환한다."""
    settings = get_settings()

    result_path = (
            settings.prediction_artifacts_dir / "shortage_risk_result.csv"
    )

    if not result_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=(
                "부족 위험 결과가 없습니다. "
                "Oracle 재고 연동과 shortage.py 계산을 먼저 완료하세요."
            ),
        )

    import pandas as pd

    shortage_frame = pd.read_csv(
        result_path,
        encoding="utf-8-sig",
    )

    return {
        "count": len(shortage_frame),
        "items": jsonable_encoder(
            shortage_frame.to_dict(orient="records"),
        ),
    }


@app.post("/api/shortages/refresh")
def refresh_shortage_results() -> dict:
    """Oracle 재고와 7일 예측을 결합해 부족 위험 결과를 새로 계산한다."""
    try:
        shortage_frame = calculate_and_save_oracle_shortage_risk()
        return {
            "count": len(shortage_frame),
            "items": jsonable_encoder(
                shortage_frame.to_dict(orient="records"),
            ),
        }
    except OracleDataSourceError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ShortageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"부족 위험 계산에 실패했습니다: {error}",
        ) from error


@app.post("/api/chat")
def ask_operation_chatbot(request: ChatRequest) -> dict:
    """부족 위험 계산 결과를 근거로 Qwen 운영 챗봇 답변을 생성한다."""
    try:
        answer = ask_saved_result_chatbot(request.question)

        return {
            "question": request.question,
            "answer": answer,
        }
    except ChatbotError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error


@app.get("/api/forecast/business/{business_id}")
def business_forecast(business_id: int) -> dict:
    """Spring이 인증한 사업자의 농가·상품에 해당하는 저장 예측만 반환한다."""
    from feedbridge_ai.business_forecast import read_result
    result = read_result(business_id)
    return result or {'model':'XGBoost','items':[],'daily_items':[],'actual_items':[],'excluded':[],'generated_at':None}

@app.post('/api/forecast/business/{business_id}/refresh')
def refresh_business_forecast(business_id: int) -> dict:
    from feedbridge_ai.business_forecast import analyze
    try:
        return analyze(business_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=503, detail='최신 데이터 분석에 실패했습니다. 기존 결과는 유지됩니다.') from error


@app.post("/api/chat/business/{business_id}")
def ask_business_operation_chatbot(
        business_id: int,
        request: ChatRequest,
) -> dict:
    """Spring Boot가 전달한 사업자 범위 안에서만 운영 질문에 답한다."""
    try:
        answer = ask_business_result_chatbot(
            question=request.question,
            business_id=business_id,
            intent_code=request.intent_code,
        )
        return {
            "question": request.question,
            "business_id": business_id,
            "answer": answer,
        }
    except ChatbotError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "feedbridge_ai.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
