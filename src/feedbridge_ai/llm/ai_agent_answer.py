"""질문 조건 해석, 사업자 데이터 집계 및 답변 구성."""
from __future__ import annotations

import re
from datetime import date, timedelta
from feedbridge_ai.llm.ai_agent_oracle import TABLES

KEYWORDS = {
    "farms": ("농가", "농장", "사육장"),
    "products": ("상품", "품목", "사료", "사료 종류", "축종", "급여 단계", "포장", "안전재고", "공급 상태"),
    "farm_feed_profiles": ("보유량", "재고", "보고 시각"),
    "farm_daily_consumptions": ("소비량", "소비 기록", "사용일", "사용량"),
    "suppliers": ("공급업체", "공급 업체", "업체", "거래처"),
    "supplier_products": ("공급업체별 상품", "취급", "납품 소요일", "납기", "공급 가능한", "납품 가능"),
}


def normalize_question(question: str) -> str:
    """업무에서 자주 쓰는 표현을 동일한 의도로 정규화한다."""
    normalized = re.sub(r"\s+", "", question.lower())
    replacements = {
        "품목": "상품",
        "사료종류": "상품종류",
        "등록된사료": "등록상품",
        "보유재고": "재고",
        "남은재고": "재고",
        "거래처": "공급업체",
        "납품업체": "공급업체",
        "몇종": "종류수",
        "몇가지": "종류수",
        "어떤사료": "어떤상품",
    }
    for source, target in replacements.items():
        normalized = normalized.replace(source, target)
    return normalized

def selected_tables(question: str) -> list[str]:
    question = normalize_question(question)
    selected = [table for table, terms in KEYWORDS.items() if any(term in question for term in terms)]
    if any(term in question for term in ("공급업체", "업체")) and any(term in question for term in ("상품", "사료", "납품", "취급")):
        selected = ["supplier_products"]
    elif "보유량" in question or "재고" in question:
        selected = ["farm_feed_profiles"]
    elif "소비량" in question or "소비 기록" in question:
        selected = ["farm_daily_consumptions"]
    elif "공급업체" in question or "업체" in question:
        selected = ["suppliers"]
    elif "상품" in question or "사료 종류" in question:
        selected = ["products"]
    elif "농가" in question:
        selected = ["farms"]
    return selected or list(TABLES)

def _scope_rows(question: str, table: str, tables: dict[str, list[dict]]) -> tuple[list[dict], str]:
    """명칭·코드와 날짜 조건을 적용한다. 조인 행의 수를 늘리지 않는다."""
    rows = tables[table]
    farm_ids = {r["farm_id"] for r in tables["farms"] if str(r.get("farm_name", "")) in question}
    product_ids = {r["product_id"] for r in tables["products"] if
                   str(r.get("product_name", "")) in question or str(r.get("product_code", "")) in question}
    supplier_ids = {r["supplier_id"] for r in tables["suppliers"] if str(r.get("supplier_name", "")) in question}
    for match in re.finditer(r"(?:농가|상품|공급업체)\s*(?:ID)?\s*[:#]?\s*(\d+)", question):
        value = int(match.group(1))
        prefix = question[max(0, match.start()-4):match.start()+4]
        if "공급업체" in prefix: supplier_ids.add(value)
        elif "상품" in prefix: product_ids.add(value)
        else: farm_ids.add(value)
    if farm_ids and table in ("farms", "farm_feed_profiles", "farm_daily_consumptions"):
        rows = [r for r in rows if r["farm_id"] in farm_ids]
    if product_ids and table in ("products", "farm_feed_profiles", "farm_daily_consumptions", "supplier_products"):
        rows = [r for r in rows if r["product_id"] in product_ids]
    if supplier_ids and table in ("suppliers", "supplier_products"):
        rows = [r for r in rows if r["supplier_id"] in supplier_ids]
    label = "전체 기간"
    if table == "farm_daily_consumptions":
        match = re.search(r"(?:최근|지난)\s*(\d{1,3})\s*일", question)
        if match:
            days = int(match.group(1))
            if not 1 <= days <= 366: return [], "기간은 1~366일로 지정해 주세요"
            start = date.today() - timedelta(days=days-1)
            rows = [r for r in rows if date.fromisoformat(str(r["usage_date"])[:10]) >= start]
            label = f"{start.isoformat()}~{date.today().isoformat()}"
        else:
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", question)
            if dates:
                start, end = date.fromisoformat(dates[0]), date.fromisoformat(dates[-1])
                rows = [r for r in rows if start <= date.fromisoformat(str(r["usage_date"])[:10]) <= end]
                label = f"{start.isoformat()}~{end.isoformat()}"
    return rows, label

def answer_business_question(question: str, tables: dict[str, list[dict]]) -> str | None:
    """운영 질문의 조회·집계는 전체 사업자 데이터로 계산한다."""
    original_question = question
    normalized_question = normalize_question(question)
    selected = selected_tables(normalized_question)
    compact = normalized_question

    # 예상 질문 버튼의 즉시 응답: 같은 재고 테이블이라도 집계 기준을 구분한다.
    if "전체총재고량" in compact or "총재고량" in compact:
        total = sum(float(r.get("reported_stock_kg") or 0) for r in tables["farm_feed_profiles"])
        return f"현재 사업자 기준 전체 보고 보유량은 {total:,.2f}kg입니다."
    if "농가별보유량" in compact:
        names = {r.get("farm_id"): r.get("farm_name") for r in tables["farms"]}
        grouped = {}
        for row in tables["farm_feed_profiles"]:
            grouped[row.get("farm_id")] = grouped.get(row.get("farm_id"), 0) + float(row.get("reported_stock_kg") or 0)
        return "농가별 보고 보유량입니다:\n" + "\n".join(
            f"- {names.get(farm_id, farm_id)}: {amount:,.2f}kg" for farm_id, amount in sorted(grouped.items(), key=lambda item: -item[1])
        )
    if "상품별재고" in compact:
        names = {r.get("product_id"): r.get("product_name") for r in tables["products"]}
        grouped = {}
        for row in tables["farm_feed_profiles"]:
            grouped[row.get("product_id")] = grouped.get(row.get("product_id"), 0) + float(row.get("reported_stock_kg") or 0)
        return "상품별 보고 재고입니다:\n" + "\n".join(
            f"- {names.get(product_id, product_id)}: {amount:,.2f}kg" for product_id, amount in sorted(grouped.items(), key=lambda item: -item[1])
        )
    if "등록된공급업체" in compact or "공급업체목록" in compact:
        return "등록된 공급업체입니다:\n" + "\n".join(
            f"- {row.get('supplier_name')}" for row in tables["suppliers"]
        )
    if "supplier_products" in selected and any(term in compact for term in ("공급업체", "업체", "상품", "사료", "납품", "취급")):
        rows, _ = _scope_rows(original_question, "supplier_products", tables)
        supplier_names = {r["supplier_id"]: r["supplier_name"] for r in tables["suppliers"]}
        product_names = {r["product_id"]: r["product_name"] for r in tables["products"]}
        return f"공급업체별 상품 {len(rows)}건:\n" + "\n".join(
            f"{supplier_names.get(r['supplier_id'])} → {product_names.get(r['product_id'])}: "
            f"납품 {r['lead_time_days']}일, {'활성' if r['is_active'] == 'Y' else '비활성'}"
            for r in rows[:30]
        ) + (f"\n나머지 {len(rows)-30}건은 업체명이나 상품명을 지정해 주세요." if len(rows)>30 else "")
    if len(selected) == 1:
        table = selected[0]
        rows, period = _scope_rows(original_question, table, tables)
        if table == "farm_daily_consumptions" and any(term in compact for term in ("소비량", "합계", "평균", "얼마")):
            total = sum(float(r["consumed_kg"] or 0) for r in rows)
            if "평균" in compact:
                days = len({str(r["usage_date"])[:10] for r in rows})
                return f"{period} 기록일 기준 총 {total:,.2f}kg, 기록일 평균 {total/days:,.2f}kg입니다." if days else f"{period}에 기록된 소비량이 없습니다. 미기록일은 0으로 계산하지 않았습니다."
            return f"{period} 소비량은 {total:,.2f}kg ({len(rows)}건)입니다."
        if table == "farm_feed_profiles" and any(term in compact for term in ("보유량", "재고", "합계", "얼마")):
            total = sum(float(r["reported_stock_kg"] or 0) for r in rows)
            return f"현재 보고 보유량은 {total:,.2f}kg ({len(rows)}건)입니다. 마지막 보고 시각은 각 농가별로 다를 수 있습니다."
        if any(term in compact for term in ("몇", "개수", "건수", "종류수")):
            return f"{TABLES[table][0]}: {len(rows)}건 ({period})"
        if table == "products" and any(term in compact for term in ("종류", "어떤", "무엇")):
            names = [str(row.get("product_name")) for row in rows if row.get("product_name")]
            return f"현재 사업자 상품은 총 {len(rows)}종입니다:\n" + "\n".join(f"- {name}" for name in names)
        if any(term in compact for term in ("목록", "전체", "어떻게", "알려줘", "보여줘")):
            if len(rows) <= 20:
                names = {r["farm_id"]: r["farm_name"] for r in tables["farms"]}
                products = {r["product_id"]: r["product_name"] for r in tables["products"]}
                return f"{TABLES[table][0]} {len(rows)}건 ({period}):\n" + "\n".join(
                    ", ".join([f"농가={names.get(row.get('farm_id'))}" if row.get('farm_id') else "",
                               f"상품={products.get(row.get('product_id'))}" if row.get('product_id') else ""] +
                              [f"{key}={value}" for key,value in row.items() if value is not None and key not in ('business_id',)])
                    for row in rows)
            return f"{TABLES[table][0]} {len(rows)}건입니다. 농가·상품·업체명이나 기간을 지정하면 해당 범위의 상세 내용을 보여드릴 수 있습니다."
    if any(term in compact for term in ("몇", "개수", "건수", "종류수")):
        return "\n".join(f"{TABLES[table][0]}: {len(tables[table])}건" for table in selected)
    if any(term in compact for term in ("총보유량", "보유량합계", "총재고", "재고합계")):
        total = sum(float(row["reported_stock_kg"] or 0) for row in tables["farm_feed_profiles"])
        return f"현재 사업자 농가의 총 보고 보유량은 {total:,.2f}kg입니다."
    if any(term in compact for term in ("총소비량", "소비량합계")):
        total = sum(float(row["consumed_kg"] or 0) for row in tables["farm_daily_consumptions"])
        return f"현재 사업자 농가의 전체 기록 소비량 합계는 {total:,.2f}kg입니다."
    return None

def business_context(question: str, tables: dict[str, list[dict]]) -> str:
    """관련 행만 작은 로컬 모델에 전달하고 전체 건수는 별도 제공한다."""
    lines = ["[현재 사업자 운영 데이터]"]
    labels = {
        "farm_name":"농가", "product_name":"상품", "supplier_name":"공급업체",
        "reported_stock_kg":"현재 재고(kg)", "consumed_kg":"소비량(kg)",
        "usage_date":"사용일", "reported_at":"보고 시각", "lead_time_days":"납품 소요일",
        "delivery_lead_days":"배송 소요일", "risk_label":"위험 상태",
    }
    def display_row(row):
        return ", ".join(f"{labels[key]}={value}" for key, value in row.items()
                         if value is not None and key in labels)
    selected = selected_tables(question)
    # 인식되지 않은 자유 질문은 전체 원본을 넣지 않고 스키마와 표본만 전달한다.
    # 이후 Qwen이 질문의 의도를 설명하거나 추가 조건을 요청할 수 있다.
    known_terms = any(term in normalize_question(question) for terms in KEYWORDS.values() for term in terms)
    if not known_terms:
        lines.append("지원 질문 범위: 재고 현황, 소비량, 공급업체, 예측·공급")
        lines.append("예시: 전체 재고량, 농가별 보유량, 최근 소비량, 상품별 공급업체, 납품 소요일, 7일 예상 소비량, 부족 농가, 우선 공급 대상")
        lines.append("질문과 직접 연결되는 업무 대상이 지정되지 않았습니다. 안내 질문이면 지원 범위를 설명하고, 업무 질문이면 필요한 농가·상품·기간을 확인하세요.")
        for table, rows in tables.items():
            lines.append(f"{TABLES[table][0]}: {len(rows)}건")
            if rows:
                lines.append("표본: " + display_row(rows[0]))
        return "\n".join(lines)
    for table in selected:
        rows = tables[table]
        lines.append(f"{TABLES[table][0]} 전체 {len(rows)}건")
        matches = [row for row in rows if any(str(value) in question for value in row.values()
                                                if isinstance(value, str) and len(value) >= 3)]
        subset = matches or rows[:5]
        for row in subset[:8]:
            lines.append(display_row(row))
        if len(rows) > len(subset[:8]): lines.append("상세 행은 일부입니다. 전체 건수와 혼동하지 마세요.")
    return "\n".join(lines)

