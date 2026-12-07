<div align="center">

# FeedBridge AI | 사료 소비량 예측 및 공급 위험 분석 서비스

**Python · XGBoost · PyTorch GRU · FastAPI · Oracle · Ollama를 활용한 사료 소비량 예측 및 업무 지원 AI 서비스**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat-square&logo=fastapi&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Main%20Forecast-189FDD?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU%20Experimental-EE4C2C?style=flat-square)
![Oracle](https://img.shields.io/badge/Oracle-Database-C74634?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-475569?style=flat-square)

[전체 FeedBridge 프로젝트](https://github.com/jonathantowa/feedbridge)

[프로젝트 개요 및 기여](#1-프로젝트-개요-및-기여) · [시스템 아키텍처](#3-시스템-아키텍처) · [핵심 구현](#4-핵심-구현) · [트러블슈팅 및 검증](#6-트러블슈팅-및-검증) · [실행 화면](#5-주요-기능-및-실행-화면) · [실행 방법](#8-설치-및-실행)

</div>

<h3 align="center">프로젝트 시연 영상 (53초)</h3>

<!-- VIDEO_EMBED_AI_STANDALONE: GitHub README 편집 화면에서 이 주석 아래 빈 줄에 feedbridge-ai-independent-demo.mp4를 드래그 앤 드롭합니다. -->

<p align="center"><em>독립 AI 분석 화면에서 사료 소비량 예측 조회, AI 공급 지원 조회 및 AI 운영 에이전트의 데이터 기반 질의응답을 시연합니다.</em></p>
<p align="center"><a href="docs/video/feedbridge-ai-independent-demo.mp4">시연 영상 파일 보기 (MP4)</a></p>

## 1. 프로젝트 개요 및 기여

Python 기반으로 농가·상품별 사료 소비량을 예측하고, 현재 보유량과 결합해 공급 부족 위험을 분석하는 AI 서비스입니다. Oracle 운영 데이터를 읽기 전용으로 조회하며, XGBoost 예측 결과와 Ollama 기반 자연어 질의응답을 통해 업무 판단을 지원합니다.

이 저장소는 전체 [FeedBridge 프로젝트](https://github.com/jonathantowa/feedbridge)의 Python AI 모듈을 독립적으로 구성한 저장소입니다.

### 1.1 프로젝트 요약

- 주력 예측 모델: XGBoost
- 비교·실험 모델: PyTorch GRU
- API: FastAPI
- 데이터베이스: Oracle, `python-oracledb`
- 자연어 질의응답: Ollama / Qwen
- 주요 결과: 7일 소비량 예측, 예상 소진일, 공급 위험, 권장 공급량

**업무 지원 AI 에이전트의 범위**

이 프로젝트의 AI 에이전트는 사업자별 운영 데이터를 읽기 전용으로 조회하고, Python 집계 및 XGBoost 예측 결과를 바탕으로 자연어 답변을 제공하는 업무 지원형 구조입니다. 데이터 변경이나 외부 업무 실행 없이 조회·집계·예측 결과 설명을 수행합니다.

### 1.2 개발 목적

- 일별 사료 소비 이력으로 다음 날 및 향후 7일 소비량 예측
- 현재 보유량과 예측 소비량을 비교해 공급 부족 위험 분석
- XGBoost와 GRU의 예측 성능 비교
- 사업자별 Oracle 데이터를 바탕으로 재고·소비·공급 관련 질의응답 제공
- 수치 계산과 자연어 생성을 분리해 응답의 일관성과 운영 가능성 확보

### 1.3 담당 업무

- Python·FastAPI 기반 AI 서비스 구성
- XGBoost 주력 예측 모델 및 GRU 비교 모델 구현
- 학습 데이터 전처리와 시간 순서 기반 검증 구성
- 7일 반복 예측 및 부족 위험·권장 공급량 계산
- Oracle 사업자별 읽기 전용 조회 및 집계
- Ollama 기반 자연어 질의응답 연동
- Spring Boot·React 서비스와의 AI API 연동

## 2. 기술 스택

| 구분 | 기술 |
| --- | --- |
| Language / Environment | Python 3.12, Conda |
| Data Processing | pandas, NumPy |
| Machine Learning | XGBoost |
| Deep Learning | PyTorch, GRU |
| Evaluation | scikit-learn, MAE, RMSE, 7일 누적 MAE |
| API | FastAPI, Uvicorn, Pydantic Settings |
| Database | Oracle, python-oracledb |
| LLM | Ollama / Qwen |
| Visualization | Matplotlib, HTML, CSS, JavaScript |
| Test / Packaging | pytest, pyproject.toml, environment.yml |

세부 버전은 `pyproject.toml`, `environment.yml`, `requirements.lock.txt`를 기준으로 확인합니다.

## 3. 시스템 아키텍처

```mermaid
flowchart TD
    CSV[V4 학습 CSV] --> PRE[전처리 및 피처 생성]
    PRE --> X[XGBoost 회귀]
    PRE --> G[GRU 시계열 비교]
    X --> E[모델 평가]
    G --> E
    X --> F[향후 7일 반복 예측]
    O[(Oracle 운영 데이터)] --> R[부족 위험 및 공급량 계산]
    F --> R
    R --> API[FastAPI]
    API --> UI[독립 AI 분석 화면]
    B[Spring Boot / React] -->|인증된 사업자 범위| API
    API --> A[업무 지원 AI 에이전트]
    A --> Q[Python 조회 및 집계]
    A --> L[Ollama / Qwen]
    Q --> O
```

### 역할 분리

- **XGBoost**: 소비량 수치 예측
- **GRU**: 시계열 비교·실험 모델
- **Python 집계 로직**: 보유량, 소비량, 예상 소진일, 공급 위험 계산
- **Ollama**: 계산된 결과를 사용자가 이해하기 쉬운 자연어로 설명
- **FastAPI**: 예측·분석·질의응답 API 제공
- **Oracle**: 운영 농가·상품·소비량·재고·공급업체 데이터 저장

Spring Boot는 로그인 세션에서 사업자 범위를 확인한 뒤 AI 서비스를 호출합니다. Python은 전달받은 범위 안에서만 Oracle을 읽기 전용으로 조회합니다. FastAPI 단독 접근은 로컬 개발용이며, 공개 배포 시 별도 인증과 네트워크 보호가 필요합니다.

## 4. 핵심 구현

### 4.1 학습 데이터 및 전처리

V4 시연용 CSV 데이터를 사용하며, 예측 단위는 `farm_id + product_id + usage_date`입니다. 개발 당시 약 49만 건의 일별 소비 기록을 활용했습니다.

학습 데이터는 개인정보와 운영상 민감정보를 포함하지 않는 시연·검증용 데이터 기준입니다. CSV 학습 데이터와 Oracle 운영 데이터는 역할을 구분합니다.

- CSV: 모델 학습·평가 및 예측 산출
- Oracle: 현재 보유량, 농가, 상품, 소비량, 공급업체 운영 정보 조회

농가·상품별 시간 순서를 유지하면서 달력 정보, 직전 소비량, 이동평균 등 과거 데이터 기반 피처를 생성합니다. GRU는 과거 30일 시퀀스를 입력으로 사용하고, 7일은 예측 대상 기간입니다.

### 4.2 XGBoost 및 GRU 모델

#### XGBoost — 주력 예측 모델

농가·상품별 과거 소비량 통계와 시간 관련 피처를 활용해 다음 날 소비량을 예측하는 회귀 모델입니다. 정형 데이터에 강하고, 현재 시연 데이터처럼 조합별 데이터 기간이 제한적인 환경에서도 비교적 안정적으로 적용할 수 있어 운영용 주력 모델로 선택했습니다.

7일 예측은 다음 날 예측값을 다음 입력 이력에 반영하는 반복 예측 방식입니다.

```text
최근 소비 이력
  → 1일 차 예측
  → 예측값을 이력에 추가
  → 2일 차 예측
  → ...
  → 7일 차 예측
```

#### GRU — 시계열 비교 모델

PyTorch 기반 GRU가 농가·상품별 과거 30일 소비량 시퀀스를 입력받아 시간적 패턴을 학습합니다. 충분한 시계열 데이터가 확보되었을 때 확장 가능성을 확인하기 위한 비교 모델로 활용했습니다.

### 4.3 모델 평가 및 선정

오차 지표는 낮을수록 좋습니다. 아래 결과는 V4 시연 데이터의 시간 순서 검증 실행 기록 기준이며, 실제 농가 운영 전체의 정확도를 보장하지 않습니다.

| 모델 | MAE (kg) | RMSE (kg) | 7일 누적 MAE (kg) |
| --- | ---: | ---: | ---: |
| **XGBoost** | **5.7045** | **11.8714** | **17.2379** |
| GRU | 6.2165 | 12.6110 | 19.2239 |

세 지표에서 XGBoost의 오차가 더 낮았기 때문에 FeedBridge 통합 서비스의 주력 모델로 선택했습니다. GRU는 비교·실험 모델로 유지합니다.

### 4.4 부족 위험 및 공급량 분석

단순히 다음 날 예측값에 7을 곱하지 않고, 7일 반복 예측의 누적 소비량을 사용합니다.

- 7일 예상 소비량과 현재 보유량 비교
- 예측 일평균 소비량 기반 예상 소진일 계산
- 긴급·확인 필요·양호 위험 단계 분류
- 권장 공급량 및 공급 우선 확인 대상 산출
- 공급업체별 취급 상품과 납품 소요일 참조

### 4.5 Oracle 조회 및 집계

Python은 다음 Oracle 테이블을 사업자 범위 안에서 읽기 전용으로 조회합니다.

- `PRODUCTS`
- `FARMS`
- `FARM_FEED_PROFILES`
- `FARM_DAILY_CONSUMPTIONS`
- `SUPPLIERS`
- `SUPPLIER_PRODUCTS`

보유량과 소비량은 원본 행 기준으로 별도 집계한 뒤 조인하여, 다중 조인으로 합계가 중복되는 문제를 방지합니다. 계정 및 인증 정보는 업무 질의 대상에서 제외합니다.

### 4.6 Ollama 기반 자연어 질의응답

Ollama는 수치 계산 모델이 아니라, Python에서 계산한 결과를 자연어로 설명하는 역할을 담당합니다.

```text
Oracle 조회
  → Python 필터·집계
  → XGBoost 예측 결과 결합
  → Ollama가 질문 의도에 맞게 설명
```

독립 AI 분석 화면의 AI 운영 에이전트는 별도의 예상 질문 버튼 없이 사용자가 직접 질문을 입력하는 방식으로 제공됩니다. 시연에서는 운영 데이터에 근거한 재고 수치 답변과 공급 우선순위에 대한 자연어 답변을 확인했습니다.

통합 FeedBridge의 사업자 화면에서는 예상 질문 버튼과 직접 입력을 구분하며, 예상 질문은 정형 집계 결과를 우선 사용하고 자연어 질문은 사업자 범위의 요약 데이터를 Ollama에 전달하는 방식으로 구성했습니다. 모든 원본 행에 대한 임의 분석을 보장하는 범용 에이전트는 아닙니다.

## 5. 주요 기능 및 실행 화면

아래 화면은 Spring Boot·React 통합 화면이 아닌 FastAPI 기반 독립 AI 분석 화면(`http://127.0.0.1:8000/`)에서 촬영한 결과입니다.

### 5.1 AI 소비량 예측

- 관리 농가 수, 총 보고 재고, 7일 예상 소비량 및 평균 재고 소진일 확인
- XGBoost 기반 향후 7일 소비량 추이 및 품목별 소비량 확인
- 검증 MAE·RMSE, 재고 위험 비중 및 우선 공급 대상 확인
- 예측 조회 및 농가·상품별 예상 소비량 상세 결과 확인

<p align="center">
  <img src="docs/img/ai-dashboard-overview.png" alt="독립 AI 소비량 예측 대시보드" width="960">
</p>
<p align="center"><em>AI 소비량 예측 — 주요 지표, 7일 소비량 추이 및 재고 위험 현황</em></p>

<details>
<summary><strong>향후 7일 예상 소비량 상세 결과</strong></summary>

<p align="center">
  <img src="docs/img/ai-consumption-forecast.png" alt="향후 7일 예상 소비량 상세 결과" width="960">
</p>
<p align="center"><em>농가·상품별 소비량 예측 결과</em></p>

</details>

XGBoost와 GRU의 비교 평가 수치는 [4.3 모델 평가 및 선정](#43-모델-평가-및-선정)에 정리했습니다.

### 5.2 AI 공급 지원

현재 보유량과 예상 소비량을 비교하여 부족 위험을 확인하고, 공급 우선 검토 대상을 제공합니다.

- 긴급·확인 필요·양호 위험 단계 분류
- 농가·상품별 부족 위험 및 예상 소진일 확인
- 권장 공급량 및 공급 우선순위 검토

<p align="center">
  <img src="docs/img/ai-supply-support.png" alt="독립 AI 공급 지원 화면" width="960">
</p>
<p align="center"><em>AI 공급 지원 — 농가·상품별 공급 위험 및 권장 공급량</em></p>

### 5.3 AI 운영 에이전트

독립 분석 화면에서 질문을 직접 입력하여 재고 현황 및 공급 우선순위에 관한 데이터 기반 답변을 확인할 수 있습니다. 별도의 예상 질문 버튼은 제공하지 않습니다.

<p align="center">
  <img src="docs/img/ai-agent-chat.png" alt="독립 AI 운영 에이전트 질의응답" width="380">
</p>
<p align="center"><em>AI 운영 에이전트 — 업무 질문 및 답변</em></p>

Spring Boot·React 기반 통합 서비스에도 FastAPI 질의응답 기능을 연동했습니다. 통합 화면의 예상 질문 버튼과 사업자별 질의응답 기능은 [전체 FeedBridge 프로젝트](https://github.com/jonathantowa/feedbridge)에서 확인할 수 있습니다.

## 6. 트러블슈팅 및 검증

### 6.1 주요 트러블슈팅

| 문제 | 원인 또는 확인한 부분 | 해결 및 대응 |
| --- | --- | --- |
| CSV와 Oracle 식별자 불일치 | 학습 데이터와 Oracle 재고의 농가·상품 조합 불일치 | 시연 데이터의 조합을 V4 기준으로 정리 |
| GPU 미사용 | PyTorch CPU 환경에서 GRU 실행 | CPU 환경에서 학습 및 비교 평가 진행 (GPU 가속 학습 미수행) |
| 집계 범위 오류 | 상위 상세 행만으로 전체 수치를 답변할 때 오류 발생 | 상위 상세 행과 전체 집계값 분리 |
| LLM 컨텍스트 초과 | 소형 로컬 모델의 입력 문맥 한계 | 전달 문맥 제한 및 정형 질문·자연어 질문의 처리 경로 분리 |
| Spring Boot·FastAPI 요청 본문 오류 | 요청 본문 전달 과정에서 422 오류 발생 | 명시적 DTO와 HTTP 요청 구성 수정 |

### 6.2 검증 결과

- XGBoost·GRU 학습 및 모델 저장 실행
- MAE·RMSE·7일 누적 MAE 비교
- 270개 농가·상품 조합의 7일 예측 생성
- Oracle 부족 위험 결과 조회
- FastAPI 직접 호출 및 Ollama 응답 확인
- 에이전트 pytest 7건 통과 및 Python 문법 검사
- React AI 위젯 빌드 성공

시연 데이터 기준 예측 결과는 다음과 같습니다.

| 항목 | 결과 |
| --- | ---: |
| 농가·상품 예측 조합 | 270개 |
| 7일 일별 예측 | 1,890건 |
| Oracle 최근 60일 소비 기록 | 16,200건 |
| Oracle 재고 프로필 | 270개 |
| 부족 위험 결과 | 270건 |
| 긴급 / 확인 필요 / 양호 | 71 / 108 / 91건 |

위 수치는 V4 시연 데이터 적재 당시 기준이며 실시간 운영 수치가 아닙니다.

## 7. 프로젝트 구조 및 API

### 7.1 프로젝트 구조

<details>
<summary>프로젝트 디렉터리 구조 보기</summary>

```text
feedbridge-ai/
├── pyproject.toml
├── environment.yml
├── requirements.lock.txt
├── .env.example
├── data/
│   ├── raw/
│   └── snapshots/
├── artifacts/
│   ├── models/
│   ├── metrics/
│   ├── predictions/
│   └── reports/
├── src/feedbridge_ai/
│   ├── main.py
│   ├── settings.py
│   ├── evaluate.py
│   ├── shortage.py
│   ├── models/
│   ├── llm/
│   └── web/
├── tests/
└── docs/
    ├── img/
    │   ├── ai-dashboard-overview.png
    │   ├── ai-consumption-forecast.png
    │   ├── ai-supply-support.png
    │   └── ai-agent-chat.png
    └── video/
        └── feedbridge-ai-independent-demo.mp4
```

</details>

### 7.2 주요 API

| API | 용도 |
| --- | --- |
| `GET /health` | 서비스 상태 확인 |
| `GET /api/forecasts/xgboost/seven-days` | 농가·상품별 7일 소비량 예측 |
| `POST /api/chat/business/{business_id}` | 사업자별 업무 질문 처리 |
| `GET /api/shortages` | 저장된 부족 위험 결과 조회 |
| `POST /api/shortages/refresh` | Oracle 재고와 예측 결과를 결합해 부족 위험 갱신 |
| `GET /` | 독립 AI 분석 화면 |
| `GET /docs` | FastAPI API 문서 |

### 7.3 주요 모듈

주요 모듈은 다음과 같습니다.

| 모듈 | 역할 |
| --- | --- |
| `models/xgboost_consumption.py` | XGBoost 학습·예측 |
| `models/gru_consumption.py` | GRU 학습·예측 |
| `ai_agent.py` | 질문 흐름 조정 |
| `ai_agent_answer.py` | 정형 질문 처리 및 집계 답변 |
| `ai_agent_oracle.py` | 사업자 범위 Oracle 조회 |
| `ai_agent_ollama.py` | Ollama 통신 및 자연어 응답 |
| `shortage.py` | 부족 위험 및 공급량 계산 |

## 8. 설치 및 실행

모든 명령은 이 독립 저장소의 루트 디렉터리에서 실행한다고 가정합니다.

### 8.1 Python 환경 구성

```powershell
conda env create -f environment.yml
conda activate feedbridge-ai
python -m pip install -e .
```

Conda 환경이 이미 있다면 활성화 후 `python -m pip install -e .`만 실행합니다.

### 8.2 저장된 산출물 기반 실행

저장된 모델 산출물과 예측 결과가 준비되어 있고 실행에 필요한 의존성이 구성된 환경에서는 학습 없이 기본 FastAPI 화면과 저장된 7일 예측 결과를 확인하는 방식으로 실행합니다. 공개 저장소에 포함된 산출물과 Oracle 미연동 상태에서의 실제 실행 범위는 별도로 확인해야 합니다.

```powershell
python -m uvicorn feedbridge_ai.main:app --host 127.0.0.1 --port 8000
```

- 독립 분석 화면: `http://127.0.0.1:8000/`
- API 문서: `http://127.0.0.1:8000/docs`

단, 부족 위험 갱신·사업자별 Oracle 질의·다음 날 예측 재생성은 Oracle 접속 정보와 운영 테이블이 준비되어야 합니다. Ollama 자연어 질의응답은 Ollama 서버가 실행 중이어야 합니다.

### 8.3 모델 학습 및 예측 재생성

V4 CSV를 `data/raw/`에 준비한 뒤 실행합니다.

```powershell
python -m feedbridge_ai.models.xgboost_consumption
python -m feedbridge_ai.models.gru_consumption
python -m feedbridge_ai.evaluate
```

학습 후 모델·지표·예측 산출물이 `artifacts/`에 생성되는지 확인합니다. 학습과 API 서버 실행은 별도 단계입니다.

### 8.4 Oracle 연동

`.env.example`을 참고해 로컬 `.env`를 생성합니다.

```dotenv
ORACLE_USER=your_user
ORACLE_PASSWORD=your_password
ORACLE_DSN=localhost:1521/FREEPDB1
```

실제 자격증명과 운영 데이터는 공개 저장소에 올리지 않습니다. FastAPI 단독 실행 시에도 사업자 데이터 범위와 인증 경계를 별도로 보호해야 합니다.

### 8.5 Ollama 연동

코드 및 `.env.example`에 정의된 모델명과 동일한 모델을 준비합니다.

```powershell
ollama pull qwen3.5:2b
```

Ollama 서버의 기본 주소는 `http://127.0.0.1:11434`입니다. 모델명은 실제 배포 시 사용하는 Ollama 모델 태그와 일치해야 합니다.

### 8.6 테스트

```powershell
python -m pytest
```

## 9. 한계 및 개선 방향

- 실제 현업 데이터와 다중 시간 구간을 활용한 모델 검증 확대
- 장기 반복 예측 오차와 기준 모델 대비 성능 평가
- 예측 불확실성 및 신뢰구간 제공
- 운영 데이터 갱신에 따른 예측 재생성·캐시 무효화 정책 개선
- 자연어 복합 질의의 정확성·근거·응답 시간 평가
- FastAPI 중계 인증 및 사업자 데이터 격리 통합 테스트 강화
- 민감 데이터, 모델 산출물, 환경 변수의 공개·보호 정책 점검

현재 결과는 시연·검증 데이터 기준이며, 실제 운영 환경에서의 일반화 성능과 모든 자연어 질의의 정확성을 보장하지 않습니다.
