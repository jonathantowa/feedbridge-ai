"""사업자별 최신 Oracle 스냅샷으로 추론하고 원자적으로 결과를 교체한다."""
import json
import os
from datetime import datetime
from threading import Lock
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from feedbridge_ai.settings import get_settings
from feedbridge_ai.llm.ai_agent_oracle import clear_business_snapshot, load_business_tables
from feedbridge_ai.models.xgboost_consumption import load_xgboost_consumption_model, build_next_day_features_from_history, summarize_seven_day_forecast
from feedbridge_ai.features import get_xgboost_feature_columns
from feedbridge_ai.shortage import calculate_shortage_risk

_locks={}
_guard=Lock()
def result_path(business_id):
    return get_settings().prediction_artifacts_dir / f'business_{int(business_id)}_forecast.json'
def read_result(business_id):
    path=result_path(business_id)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
def clean(frame):
    return json.loads(frame.replace([np.inf,-np.inf],np.nan).to_json(orient='records',date_format='iso'))
def analyze(business_id):
    with _guard:
        lock=_locks.setdefault(int(business_id),Lock())
    if not lock.acquire(blocking=False):
        raise ValueError('현재 사업자의 분석이 진행 중입니다.')
    try:
        return _analyze(business_id)
    finally:
        lock.release()
def _analyze(business_id):
    settings=get_settings()
    now=datetime.now(ZoneInfo('Asia/Seoul'))
    today=pd.Timestamp(now.date())
    clear_business_snapshot(business_id)
    tables=load_business_tables(business_id,settings)
    farms=pd.DataFrame(tables['farms']);products=pd.DataFrame(tables['products']);cons=pd.DataFrame(tables['farm_daily_consumptions'])
    if farms.empty or products.empty or cons.empty:raise ValueError('분석에 필요한 농가·상품·소비 이력이 부족합니다.')
    farms=farms[farms.is_active.eq('Y')]
    history=cons.merge(farms[['farm_id','farm_name','delivery_lead_days']],on='farm_id').merge(products[['product_id','product_name','livestock_type','feeding_stage']],on='product_id')
    history['usage_date']=pd.to_datetime(history['usage_date']).dt.normalize()
    history=history[history.usage_date<=today]
    excluded=[];groups=[]
    for (f,p),g in history.groupby(['farm_id','product_id']):
        g=g.sort_values('usage_date');recent=g.tail(30)
        if len(recent)<30 or recent.usage_date.max()!=today or not recent.usage_date.diff().dropna().eq(pd.Timedelta(days=1)).all():
            excluded.append({'farm_id':int(f),'product_id':int(p),'reason':'오늘까지 연속 30일의 소비 기록이 필요합니다.'});continue
        groups.append(g)
    if not groups:raise ValueError('오늘까지 연속 30일의 소비 기록이 없습니다. 누락 기록을 확인해 주세요.')
    history=pd.concat(groups,ignore_index=True);actual=history[history.usage_date>=today-pd.Timedelta(days=13)].copy()
    model=load_xgboost_consumption_model(settings);frames=[]
    for day in range(1,8):
        frame=build_next_day_features_from_history(history)
        frame['predicted_consumed_kg']=model.predict(frame[get_xgboost_feature_columns()]).clip(min=0)
        frame['forecast_date']=frame['usage_date'];frame['forecast_day']=day;frame['model_name']='XGBoost';frames.append(frame.copy())
        frame['consumed_kg']=frame.predicted_consumed_kg
        history=pd.concat([history,frame[history.columns]],ignore_index=True)
    daily=pd.concat(frames,ignore_index=True);summary=summarize_seven_day_forecast(daily)
    stock=pd.DataFrame(tables['farm_feed_profiles'])
    items=[]
    for _,r in summary.iterrows():
        match=stock[(stock.farm_id==r.farm_id)&(stock.product_id==r.product_id)] if not stock.empty else pd.DataFrame()
        row=r.to_dict();reason=None
        if match.empty:reason='보유량 미등록'
        else:
            report=pd.to_datetime(match.iloc[0].reported_at,errors='coerce')
            age=now.replace(tzinfo=None)-report.to_pydatetime() if pd.notna(report) else None
            if age is None or age.total_seconds()<0 or age.days>=7:reason='보유량 보고 시각 확인 필요'
        if reason:
            row.update(reported_stock_kg=None if match.empty else match.iloc[0].reported_stock_kg,expected_7d_consumption_kg=r.predicted_7d_total_kg,estimated_depletion_days=None,recommended_supply_kg=None,risk_level='UNKNOWN',risk_label='정보 확인',risk_priority=4,reason=reason)
            items.append(row)
        else:
            match=match.copy();match['oracle_delivery_lead_days']=r.delivery_lead_days
            items.extend(calculate_shortage_risk(pd.DataFrame([r]),match).to_dict(orient='records'))
    result={'model':'XGBoost','business_id':int(business_id),'generated_at':now.isoformat(),'data_as_of':today.date().isoformat(),'forecast_start_date':(today+pd.Timedelta(days=1)).date().isoformat(),'forecast_end_date':(today+pd.Timedelta(days=7)).date().isoformat(),'items':clean(pd.DataFrame(items)),'daily_items':clean(daily[['farm_id','product_id','feeding_stage','product_name','forecast_date','predicted_consumed_kg']]),'actual_items':clean(actual[['farm_id','product_id','usage_date','consumed_kg']]),'excluded':excluded}
    path=result_path(business_id);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8');os.replace(temp,path)
    return result
