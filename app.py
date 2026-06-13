"""
app.py
Global Macro Dashboard: 국가별 거시경제지표 분석 대시보드
2025-17541 이정윤
"""

from __future__ import annotations

import os
import warnings
from html import escape
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA

import wb_collect 

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Global Macro Dashboard", page_icon="🌐", layout="wide")

# 깔끔한 인터페이스를 위한 경량 CSS : AI 작성
st.markdown("""
<style>
:root {
    --bg: #f6f8ff;
    --card: rgba(255, 255, 255, 0.92);
    --line: #e7eaf5;
    --muted: #64748b;
    --text: #172033;
    --primary: #4f46e5;
    --primary-soft: #eef2ff;
    --shadow: 0 18px 45px rgba(15, 23, 42, 0.07);
}
.stApp {
    background:
        radial-gradient(circle at top left, rgba(99, 102, 241, 0.13), transparent 34rem),
        linear-gradient(180deg, #f7f9ff 0%, #ffffff 48%, #f8fafc 100%);
    color: var(--text);
}
.block-container {
    padding-top: 1.6rem;
    padding-bottom: 3.4rem;
    max-width: 1220px;
}
#MainMenu, footer {visibility: hidden;}
h1, h2, h3, h4 {letter-spacing: -0.025em; color: #0f172a;}
h1 {font-size: 2.55rem !important; line-height: 1.12;}
h2 {margin-top: .1rem;}
hr {margin: 1.35rem 0; border-color: #edf0f7;}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f8faff 0%, #ffffff 100%);
    border-right: 1px solid #e8ebf6;
    min-width: 310px !important;
    width: 310px !important;
}
section[data-testid="stSidebar"] > div:first-child {width: 310px !important;}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding: 1.05rem .95rem;}
.sidebar-brand {
    padding: .08rem .08rem .36rem;
    overflow: visible;
}
.sidebar-brand-title {
    display: flex;
    align-items: center;
    gap: .46rem;
    color: #2d3142;
    font-weight: 850;
    font-size: 1.26rem;
    line-height: 1.08;
    letter-spacing: -0.052em;
    white-space: nowrap;
}
.sidebar-brand-title .brand-emoji {
    flex: 0 0 auto;
    font-size: 1.42rem;
    line-height: 1;
}
.sidebar-brand-subtitle {
    margin-top: .28rem;
    color: #808492;
    font-size: .76rem;
    font-weight: 600;
    line-height: 1.08;
    letter-spacing: -0.045em;
    white-space: nowrap;
    word-break: keep-all;
    overflow: visible;
}
section[data-testid="stSidebar"] hr {
    margin: .42rem 0 .82rem;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] {
    margin-top: .1rem;
}
section[data-testid="stSidebar"] label {font-weight: 650; color: #334155;}
section[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 12px;
    padding: .32rem .45rem;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {background: #eef2ff;}
section[data-testid="stSidebar"] .stButton > button {
    justify-content: flex-start;
    min-height: 2.7rem;
    padding-left: .9rem;
    border-radius: 16px;
    font-size: .96rem;
    letter-spacing: -0.025em;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.045);
    white-space: nowrap;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"],
section[data-testid="stSidebar"] .stButton button[data-testid="baseButton-primary"],
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%) !important;
    border-color: transparent !important;
    box-shadow: 0 14px 30px rgba(79, 70, 229, 0.24) !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"],
section[data-testid="stSidebar"] .stButton button[data-testid="baseButton-secondary"],
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"] {
    background: rgba(255, 255, 255, .82) !important;
    border-color: #e1e7f5 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover,
section[data-testid="stSidebar"] .stButton button[data-testid="baseButton-secondary"]:hover,
section[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-secondary"]:hover {
    background: #eef4ff !important;
    border-color: #c7d2fe !important;
}
[data-testid="stMetric"] {
    background: linear-gradient(180deg, rgba(255,255,255,.98), rgba(248,250,255,.96));
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 16px 18px;
    box-shadow: var(--shadow);
}
[data-testid="stMetricLabel"] {opacity: .72; font-size: .82rem;}
[data-testid="stMetricValue"] {letter-spacing: -0.03em;}
div[data-testid="stExpander"] details {
    border-radius: 16px !important;
    border-color: var(--line) !important;
    background: rgba(255,255,255,.82);
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.045);
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--line) !important;
    border-radius: 20px !important;
    background: rgba(255, 255, 255, .84) !important;
    box-shadow: 0 16px 42px rgba(15, 23, 42, 0.055);
}
.stPlotlyChart {
    border: 1px solid #e9edf7;
    border-radius: 18px;
    padding: 8px;
    background: #ffffff;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.04);
}
.stButton > button {
    border-radius: 14px;
    border: 1px solid #dfe4f2;
    background: #ffffff;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.05);
    transition: all .16s ease;
    font-weight: 650;
}
.stButton > button:hover {
    border-color: #c7d2fe;
    transform: translateY(-1px);
    box-shadow: 0 12px 24px rgba(79, 70, 229, 0.12);
}
div[data-testid="stSelectbox"], div[data-testid="stSlider"], div[data-testid="stSelectSlider"] {padding-top: .15rem;}
.currency-note {
    margin-top: .12rem;
    color: var(--muted);
    font-size: .82rem;
    line-height: 1.45;
}
.currency-title {
    margin: .05rem 0 .32rem;
    color: #64748b;
    font-size: .82rem;
    font-weight: 800;
    letter-spacing: -0.02em;
}
.currency-status {
    margin-top: .45rem;
    color: #667085;
    font-size: .8rem;
    line-height: 1.42;
}
.currency-rate {
    color: #7b8497;
    font-weight: 620;
}
.hero-card {
    padding: 2rem 2.15rem;
    border: 1px solid #e5e9f6;
    border-radius: 26px;
    background:
        linear-gradient(135deg, rgba(79,70,229,.10), rgba(14,165,233,.08)),
        rgba(255,255,255,.88);
    box-shadow: var(--shadow);
    margin-bottom: .75rem;
}
.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: .35rem;
    padding: .28rem .7rem;
    border-radius: 999px;
    background: #eef2ff;
    color: #4338ca;
    font-weight: 750;
    font-size: .82rem;
    margin-bottom: .7rem;
}
.hero-card h1 {margin: .1rem 0 .4rem 0;}
.hero-card p {
    max-width: none;
    margin: .4rem 0 0;
    color: #475569;
    font-size: 1.02rem;
    line-height: 1.72;
    word-break: keep-all;
}
.hero-copy-line {
    display: block;
    white-space: nowrap;
}
.feature-list {
    margin-top: 1rem;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: .75rem;
}
.feature-pill {
    padding: .72rem .82rem;
    border-radius: 16px;
    background: rgba(255,255,255,.82);
    border: 1px solid #e9edf7;
    color: #334155;
    font-weight: 650;
}
.currency-actions {
    height: .08rem;
    margin: 0 0 .05rem 0;
}
.currency-bottom-spacer {
    height: 1.9rem;
}
.stButton button[kind="primary"],
.stButton button[data-testid="baseButton-primary"],
.stButton button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #4f46e5 0%, #2563eb 100%) !important;
    color: #ffffff !important;
    border-color: transparent !important;
    box-shadow: 0 10px 22px rgba(79, 70, 229, 0.20) !important;
}
.stButton button[kind="primary"] p,
.stButton button[data-testid="baseButton-primary"] p,
.stButton button[data-testid="stBaseButton-primary"] p {
    color: #ffffff !important;
    font-weight: 800 !important;
}
.stButton button[kind="secondary"],
.stButton button[data-testid="baseButton-secondary"],
.stButton button[data-testid="stBaseButton-secondary"] {
    color: #334155 !important;
    background: #ffffff !important;
    border-color: #dfe6f5 !important;
}
.stButton button[kind="secondary"] p,
.stButton button[data-testid="baseButton-secondary"] p,
.stButton button[data-testid="stBaseButton-secondary"] p {
    color: #334155 !important;
}
.indicator-panel {
    padding: .45rem .1rem .55rem;
}
.indicator-title-row {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: .9rem;
}
.indicator-title-row h3 {
    margin: 0;
    font-size: 1.28rem;
}
.indicator-pill {
    display: inline-flex;
    align-items: center;
    white-space: nowrap;
    border-radius: 999px;
    padding: .36rem .72rem;
    background: #f8fafc;
    border: 1px solid #e5e9f2;
    color: #64748b;
    font-size: .82rem;
    font-weight: 650;
}
.desc-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    grid-auto-rows: minmax(200px, auto);
    align-items: stretch;
    gap: 1rem;
}
.desc-card {
    min-height: 200px;
    height: 100%;
    padding: 1.22rem 1.18rem 1.7rem;
    border: 1px solid #e7ebf6;
    border-radius: 18px;
    background: linear-gradient(180deg, #ffffff 0%, #fbfcff 100%);
    box-shadow: 0 10px 24px rgba(15, 23, 42, 0.035);
    overflow: visible;
}
.desc-label {
    margin-bottom: .55rem;
    color: #4338ca;
    font-weight: 800;
    font-size: .9rem;
    letter-spacing: -0.01em;
}
.desc-card p {
    margin: 0;
    color: #334155;
    line-height: 1.76;
    word-break: keep-all;
    overflow-wrap: anywhere;
    font-size: .95rem;
}
.control-spacer {height: .55rem;}
.top-filter-spacer {height: 2.25rem;}
@media (max-width: 900px) {
    .feature-list, .desc-grid {grid-template-columns: 1fr;}
    .hero-card {padding: 1.5rem;}
    .hero-copy-line {display: inline; white-space: normal;}
    .indicator-title-row {display: block;}
    .indicator-pill {margin-top: .55rem;}
}
</style>
""", unsafe_allow_html=True)

CACHE_CSV = "worldbank_data.csv"

# 지표 설명(정의/계산식/경제적 의미/해석 팁). usd=True 인 지표는 원화 환산 대상.
INDICATOR_INFO = {
    "GDP": {
        "code": "NY.GDP.MKTP.CD", "unit": "현재 US$", "usd": True,
        "정의": "한 국가가 일정 기간(보통 1년) 동안 생산한 모든 최종 재화·서비스의 시장가치 합계.",
        "계산식": "GDP = 소비(C) + 투자(I) + 정부지출(G) + 순수출(X − M)",
        "의미": "경제 규모를 나타내는 가장 대표적인 지표. 한 나라 경제의 '덩치'를 보여준다.",
        "팁": "인구가 많을수록 커지므로 절대 규모만으로 잘사는 나라라 단정할 수 없다. 1인당 GDP와 함께 보자.",
    },
    "1인당 GDP": {
        "code": "NY.GDP.PCAP.CD", "unit": "현재 US$", "usd": True,
        "정의": "GDP를 총인구로 나눈 값. 국민 1인당 평균 생산량(소득 수준의 근사치).",
        "계산식": "1인당 GDP = GDP ÷ 총인구",
        "의미": "국가 간 생활수준·소득수준을 비교할 때 쓰는 핵심 지표. 규모가 아닌 평균적 풍요도를 보여준다.",
        "팁": "평균값이라 소득 불평등(분배)은 드러나지 않는다. 같은 1인당 GDP라도 분배 구조는 다를 수 있다.",
    },
    "GDP 성장률": {
        "code": "NY.GDP.MKTP.KD.ZG", "unit": "연 %", "usd": False,
        "정의": "실질 GDP(물가 영향 제거)가 전년 대비 증가한 비율.",
        "계산식": "성장률 = (당해 실질GDP − 전년 실질GDP) ÷ 전년 실질GDP × 100",
        "의미": "경기의 확장·수축을 보여주는 핵심 지표. 음수면 경기 후퇴(역성장)다.",
        "팁": "선진국은 2~3%만 돼도 양호, 개도국은 더 높게 나오는 경향이 있다(따라잡기 효과).",
    },
    "물가상승률": {
        "code": "FP.CPI.TOTL.ZG", "unit": "연 %", "usd": False,
        "정의": "소비자물가지수(CPI)가 전년 대비 상승한 비율, 즉 인플레이션율.",
        "계산식": "물가상승률 = (당해 CPI − 전년 CPI) ÷ 전년 CPI × 100",
        "의미": "화폐 구매력의 변화를 보여준다. 적정 수준(보통 2% 내외)을 넘으면 통화당국이 금리 인상으로 대응한다.",
        "팁": "음수면 디플레이션. 너무 낮아도(0% 부근) 침체 신호일 수 있어 적당한 양(+)이 건강하다.",
    },
    "실업률": {
        "code": "SL.UEM.TOTL.ZS", "unit": "% (노동인구 대비)", "usd": False,
        "정의": "일할 의사·능력이 있으나 일자리를 구하지 못한 사람의 비율(ILO 모델 추정치).",
        "계산식": "실업률 = 실업자 수 ÷ 경제활동인구 × 100",
        "의미": "노동시장의 건강 상태를 보여준다. 경기와 대체로 역방향으로 움직인다.",
        "팁": "구직 포기자는 통계에서 빠지므로, 실업률이 낮다고 항상 고용이 좋은 건 아니다.",
    },
    "실질금리": {
        "code": "FR.INR.RINR", "unit": "%", "usd": False,
        "정의": "명목 대출금리에서 인플레이션을 차감한 실질 이자율(기준금리의 근사 지표).",
        "계산식": "실질금리 ≈ 명목금리 − 기대 인플레이션",
        "의미": "자금의 실질 조달 비용. 투자·저축 결정과 통화정책 기조를 가늠하게 해 준다.",
        "팁": "World Bank 특성상 일부 국가는 결측이 많다. 상관·예측에서 데이터가 빌 수 있다.",
    },
    "인구": {
        "code": "SP.POP.TOTL", "unit": "명", "usd": False,
        "정의": "해당 연도의 한 국가 총인구(거주 기준).",
        "계산식": "출생·사망·이주를 반영한 추계 인구",
        "의미": "시장 규모·노동력의 기반. GDP 등 절대 규모 지표를 해석할 때 분모로 함께 본다.",
        "팁": "GDP와 강하게 양(+)의 상관을 보이는 경우가 많다(큰 나라일수록 GDP도 큼).",
    },
    "수출 비중": {
        "code": "NE.EXP.GNFS.ZS", "unit": "% (GDP 대비)", "usd": False,
        "정의": "재화·서비스 수출액이 GDP에서 차지하는 비율.",
        "계산식": "수출 비중 = 수출액 ÷ GDP × 100",
        "의미": "경제가 대외 수요에 얼마나 의존하는지를 보여준다. 높을수록 수출 주도형 경제다.",
        "팁": "싱가포르 등 도시국가·중계무역국은 100%를 넘기도 한다(재수출 포함).",
    },
    "무역의존도": {
        "code": "NE.TRD.GNFS.ZS", "unit": "% (GDP 대비)", "usd": False,
        "정의": "수출과 수입의 합이 GDP에서 차지하는 비율(개방도 지표).",
        "계산식": "무역의존도 = (수출 + 수입) ÷ GDP × 100",
        "의미": "경제의 대외 개방 정도를 보여준다. 높을수록 세계경기 변동에 민감하다.",
        "팁": "한국처럼 무역의존도가 높은 나라는 글로벌 충격에 더 크게 흔들리는 경향이 있다.",
    },
    "경상수지": {
        "code": "BN.CAB.XOKA.GD.ZS", "unit": "% (GDP 대비)", "usd": False,
        "정의": "상품·서비스·소득·이전을 합한 대외수지가 GDP에서 차지하는 비율.",
        "계산식": "경상수지 = 경상거래 수입 − 지출 (GDP 대비 %)",
        "의미": "흑자면 대외순저축(돈이 들어옴), 적자면 대외순차입(돈이 나감)을 의미한다.",
        "팁": "지속적 흑자/적자는 환율·외채와 연결된다. 부호(+/−)를 먼저 확인하자.",
    },
    "총투자": {
        "code": "NE.GDI.FTOT.ZS", "unit": "% (GDP 대비)", "usd": False,
        "정의": "총고정자본형성(설비·건설 등 고정자산 투자)이 GDP에서 차지하는 비율.",
        "계산식": "총투자 비중 = 총고정자본형성 ÷ GDP × 100",
        "의미": "미래 생산능력에 대한 투자 강도를 보여준다. 성장 동력의 선행지표로 본다.",
        "팁": "성장률과 양(+)의 상관을 보이는 경우가 많다. 고성장 개도국에서 특히 높다.",
    },
}

PAGES = ["홈", "지표 설명", "랭킹 보드", "상관관계 분석", "예측 시뮬레이션"]
NAV_LABELS = {
    "홈": "🏠 대시보드",
    "지표 설명": "📖 지표 설명",
    "랭킹 보드": "🏆 랭킹 보드",
    "상관관계 분석": "🔗 상관관계 분석",
    "예측 시뮬레이션": "🔮 예측 시뮬레이션",
}
PAGE_DESC = {
    "지표 설명": "각 지표의 정의·계산식·의미를 확인하고, 세계 평균 추이와 주요국을 비교합니다.",
    "랭킹 보드": "특정 연도·지표로 국가 순위를 보고, 기준 국가 대비 상대값으로도 비교합니다.",
    "상관관계 분석": "한 국가의 지표들이 서로 어떻게 움직이는지 상관계수로 분석합니다.",
    "예측 시뮬레이션": "ARIMA 시계열 모델로 특정 지표의 향후 추세를 신뢰구간과 함께 예측합니다.",
}


# 숫자/단위 변환 
def human_num(x) -> str:
    """큰 수를 조/억/만 단위로, 작은 수는 소수 2자리로."""
    if pd.isna(x):
        return ""
    ax = abs(x)
    if ax >= 1e12:
        return f"{x/1e12:,.2f}조"
    if ax >= 1e8:
        return f"{x/1e8:,.2f}억"
    if ax >= 1e4:
        return f"{x/1e4:,.2f}만"
    return f"{x:,.2f}"


def _pick_scale(maxabs: float):
    if maxabs >= 1e12:
        return 1e12, "조"
    if maxabs >= 1e8:
        return 1e8, "억"
    if maxabs >= 1e4:
        return 1e4, "만"
    return 1.0, ""


def scaled(series: pd.Series, info: dict, krw_on: bool, rate):
    """
    표시용으로 시리즈를 (필요시 원화 환산 후) 보기 좋은 단위로 스케일.
    반환: (스케일된 시리즈, 단위 라벨 문자열)
    """
    s = series.astype(float).copy()
    cur = ""
    if info.get("usd") and krw_on and rate:
        s = s * rate
        cur = " ₩"
    elif info.get("usd"):
        cur = " $"
    arr = s.to_numpy()
    maxabs = float(np.nanmax(np.abs(arr))) if arr.size and not np.all(np.isnan(arr)) else 0.0
    div, suf = _pick_scale(maxabs)
    s = s / div
    if cur:                                   # 통화 지표
        unit = (suf + cur).strip()
    elif info["code"] == "SP.POP.TOTL":       # 인구(명)
        unit = (suf + " 명").strip()
    elif "%" in info["unit"]:                 # 비율 지표
        unit = "%"
    else:
        unit = info["unit"]
    return s, unit


# World Bank 데이터 수집: BeautifulSoup
@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    if os.path.exists(CACHE_CSV):
        return pd.read_csv(CACHE_CSV)
    bar = st.progress(0.0, text="World Bank Open Data 수집 준비 중...")
    df = wb_collect.collect(progress=lambda p, m: bar.progress(p, text=m))
    bar.empty()
    df.to_csv(CACHE_CSV, index=False, encoding="utf-8-sig")
    return df


# 실시간 시장 데이터 수집 (yfinance) 
@st.cache_data(ttl=3600, show_spinner=False)
def get_market(ticker: str, period: str = "1y") -> pd.DataFrame | None:
    try:
        import yfinance as yf
        h = yf.Ticker(ticker).history(period=period)
        if h.empty:
            return None
        return h.reset_index()[["Date", "Close"]].dropna()
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def get_usdkrw() -> tuple | None:
    h = get_market("KRW=X", period="5d")
    if h is None or h.empty:
        return None
    rate = float(h["Close"].iloc[-1])
    asof = pd.to_datetime(h["Date"].iloc[-1]).strftime("%Y-%m-%d")
    return rate, asof


# 통화 전환 컨트롤
def currency_switch(info: dict, key: str, disabled: bool = False):
    """
    USD 지표일 때 달러/원화 표시를 고르는 2버튼 컨트롤을 보여준다.
    기본 토글보다 시각적으로 덜 튀도록 작은 세그먼트 버튼처럼 배치한다.
    """
    if not info.get("usd") or disabled:
        return False, None
    fx = get_usdkrw()
    if fx is None:
        st.markdown(
            "<div class='currency-note'>⚠️ 실시간 환율을 불러오지 못해 원화 표시를 사용할 수 없습니다.</div>",
            unsafe_allow_html=True,
        )
        return False, None

    rate, asof = fx
    state_key = f"{key}_krw_on"
    if state_key not in st.session_state:
        st.session_state[state_key] = bool(st.session_state.get(key, False))

    st.markdown("<div class='currency-title'>통화 표시</div>", unsafe_allow_html=True)
    st.markdown("<div class='currency-actions'></div>", unsafe_allow_html=True)
    usd_col, krw_col = st.columns(2, gap="small")
    with usd_col:
        if st.button(
            "달러 표시",
            key=f"{key}_usd_btn",
            use_container_width=True,
            type="primary" if not st.session_state[state_key] else "secondary",
        ):
            st.session_state[state_key] = False
            st.rerun()
    with krw_col:
        if st.button(
            "원화 표시",
            key=f"{key}_krw_btn",
            use_container_width=True,
            type="primary" if st.session_state[state_key] else "secondary",
        ):
            st.session_state[state_key] = True
            st.rerun()

    on = bool(st.session_state[state_key])
    st.markdown(
        f"<div class='currency-status'>현재: <b>{'원화 표시' if on else '달러 표시'}</b><br>"
        f"<span class='currency-rate'>1 USD = {rate:,.1f}원 · {asof}</span></div>",
        unsafe_allow_html=True,
    )
    return on, rate


# 차트 헬퍼 
def style_fig(fig, height=360):
    fig.update_layout(height=height, margin=dict(t=24, b=10, l=10, r=10),
                      plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(size=13),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eef0f5")
    return fig


# 네비게이션 상태 
st.session_state.setdefault("page", "홈")


def goto(page: str):
    st.session_state.page = page


# 사이드바 
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title"><span class="brand-emoji">🌐</span><span>Global Macro Dashboard</span></div>
            <div class="sidebar-brand-subtitle">World Bank 거시지표 분석 대시보드</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    for idx, nav_page in enumerate(PAGES):
        clicked = st.button(
            NAV_LABELS[nav_page],
            key=f"nav_{idx}",
            use_container_width=True,
            type="primary" if nav_page == st.session_state.page else "secondary",
        )
        if clicked and nav_page != st.session_state.page:
            st.session_state.page = nav_page
            st.rerun()
    st.divider()
    if st.button("🔄 데이터 새로 수집", use_container_width=True,
                 help="캐시를 비우고 World Bank에서 데이터를 다시 수집합니다."):
        get_data.clear()
        if os.path.exists(CACHE_CSV):
            os.remove(CACHE_CSV)
        st.rerun()
    st.markdown("""
    **데이터 출처**
    - World Bank Open Data (v2 API)
    - Yahoo Finance(yfinance)
    """)

try:
    df = get_data()
except Exception as e:
    st.error(f"데이터 수집에 실패했습니다: {e}\n\n네트워크 연결을 확인한 뒤 "
             "사이드바의 '데이터 새로 수집'을 눌러 다시 시도하세요.")
    st.stop()

page = st.session_state.page
INDICATOR_LIST = list(INDICATOR_INFO.keys())
COUNTRY_LIST = sorted(df["country"].unique())
KR_DEFAULT = COUNTRY_LIST.index("Korea, Rep.") if "Korea, Rep." in COUNTRY_LIST else 0


def page_header(title: str, emoji: str):
    st.markdown(f"## {emoji}  {title}")
    if title in PAGE_DESC:
        st.caption(PAGE_DESC[title])
    st.write("")


def indicator_description_panel(ind: str, info: dict):
    """지표 설명 영역을 2x2 동일 높이 카드로 렌더링한다."""
    items = [
        ("정의", info["정의"]),
        ("계산식", info["계산식"]),
        ("경제적 의미", info["의미"]),
        ("해석 팁", info["팁"]),
    ]
    cards = "".join(
        f"""
        <div class="desc-card">
            <div class="desc-label">{escape(title)}</div>
            <p>{escape(body)}</p>
        </div>
        """
        for title, body in items
    )
    st.markdown(
        f"""
        <div class="indicator-panel">
            <div class="indicator-title-row">
                <h3>{escape(ind)}</h3>
                <span class="indicator-pill">{escape(info['code'])} · 원자료 단위: {escape(info['unit'])}</span>
            </div>
            <div class="desc-grid">{cards}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# 1) 홈
if page == "홈":
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">🌐 World Bank Open Data</div>
            <h1>Global Macro Dashboard</h1>
            <p>
                <span class="hero-copy-line">각종 거시경제 데이터를 한국어 인터페이스로 정리해 국가별 흐름을 쉽게 비교할 수 있게 했습니다.</span>
                <span class="hero-copy-line">GDP·1인당 GDP·성장률·물가상승률·실업률·실질금리 등을 한 화면에서 분석·예측합니다.</span>
            </p>
            <div class="feature-list">
                <div class="feature-pill">① 핵심 지표 선별</div>
                <div class="feature-pill">② 국가별 랭킹 비교</div>
                <div class="feature-pill">③ 상관관계·예측 분석</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "이 앱은 방대한 World Bank 데이터를 자주 쓰이는 핵심 지표 중심으로 묶고, "
        "지표 설명·랭킹·상관관계·예측을 **하나의 인터페이스**에서 볼 수 있게 구성했습니다."
    )

    st.divider()
    st.markdown("#### 📈 실시간 시장 지표")
    mc1, mc2 = st.columns(2, gap="large")
    with mc1:
        st.markdown("**코스피 (KOSPI · 최근 1년)**")
        kospi = get_market("^KS11", "1y")
        if kospi is None:
            st.info("코스피 데이터를 불러오지 못했습니다(네트워크 또는 yfinance 제한).")
        else:
            f = px.line(kospi, x="Date", y="Close", labels={"Date": "", "Close": "지수"})
            f.update_traces(line=dict(color="#4f46e5", width=2),
                            hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.1f}<extra></extra>")
            st.plotly_chart(style_fig(f, 300), use_container_width=True)
    with mc2:
        st.markdown("**원/달러 환율 (USD/KRW · 최근 1년)**")
        fx = get_market("KRW=X", "1y")
        if fx is None:
            st.info("환율 데이터를 불러오지 못했습니다(네트워크 또는 yfinance 제한).")
        else:
            f = px.line(fx, x="Date", y="Close", labels={"Date": "", "Close": "원/달러"})
            f.update_traces(line=dict(color="#0ea5e9", width=2),
                            hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.1f}원<extra></extra>")
            st.plotly_chart(style_fig(f, 300), use_container_width=True)
    st.caption("시장 지표: Yahoo Finance(yfinance) · 거시지표: World Bank Open Data")

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("수집 국가 수", f"{df['country'].nunique()}개국")
    m2.metric("지표 수", f"{df['indicator'].nunique()}개")
    m3.metric("데이터 기간", f"{int(df['year'].min())}–{int(df['year'].max())}")

    st.write("")
    st.markdown("#### 바로 가기")
    c1, c2, c3, c4 = st.columns(4)
    c1.button("📖 지표 설명", use_container_width=True, on_click=goto, args=("지표 설명",))
    c2.button("🏆 랭킹 보드", use_container_width=True, on_click=goto, args=("랭킹 보드",))
    c3.button("🔗 상관관계 분석", use_container_width=True, on_click=goto, args=("상관관계 분석",))
    c4.button("🔮 예측", use_container_width=True, on_click=goto, args=("예측 시뮬레이션",))


# 2) 지표 설명
elif page == "지표 설명":
    page_header("지표 설명", "📖")

    with st.container(border=True):
        select_col, _ = st.columns([2, 1])
        with select_col:
            ind = st.selectbox("지표 선택", INDICATOR_LIST)
        info = INDICATOR_INFO[ind]
        st.markdown("<div class='control-spacer'></div>", unsafe_allow_html=True)
        toggle_col, _ = st.columns([1, 2])
        with toggle_col:
            krw_on, rate = currency_switch(info, key="desc_krw")
        st.markdown("<div class='top-filter-spacer'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        indicator_description_panel(ind, info)

    sub = df[df["indicator"] == ind].copy()

    cL, cR = st.columns(2, gap="large")
    with cL:
        st.markdown("##### 전 세계 평균 추이")
        wa = sub.groupby("year")["value"].mean().reset_index()
        ys, unit = scaled(wa["value"], info, krw_on, rate)
        wa["disp"] = ys
        fig = px.line(wa, x="year", y="disp", markers=True, labels={"year": "연도", "disp": unit})
        fig.update_traces(line=dict(color="#4f46e5", width=2),
                          hovertemplate="%{x}년<br>%{y:,.2f} " + unit + "<extra></extra>")
        fig.update_yaxes(title=unit)
        st.plotly_chart(style_fig(fig, 330), use_container_width=True)
    with cR:
        st.markdown("##### 주요국 비교 (최신 연도)")
        latest = int(sub["year"].max())
        majors = ["Korea, Rep.", "United States", "China", "Japan", "Germany",
                  "United Kingdom", "France", "India", "Brazil"]
        snap = sub[(sub["year"] == latest) & (sub["country"].isin(majors))].sort_values("value", ascending=False)
        if snap.empty:
            snap = sub[sub["year"] == latest].sort_values("value", ascending=False).head(10)
        ys, unit = scaled(snap["value"], info, krw_on, rate)
        snap = snap.assign(disp=ys.values)
        fig2 = px.bar(snap, x="country", y="disp", labels={"country": "", "disp": unit}, title=f"{latest}년")
        fig2.update_traces(marker_color="#6366f1",
                           hovertemplate="%{x}<br>%{y:,.2f} " + unit + "<extra></extra>")
        fig2.update_yaxes(title=unit)
        st.plotly_chart(style_fig(fig2, 330), use_container_width=True)


# 3) 랭킹 보드
elif page == "랭킹 보드":
    page_header("랭킹 보드", "🏆")

    with st.container(border=True):
        c1, c2 = st.columns(2)
        ind = c1.selectbox("지표 선택", INDICATOR_LIST)
        info = INDICATOR_INFO[ind]
        sub = df[df["indicator"] == ind]
        years = sorted(sub["year"].unique())
        year = c2.select_slider("연도 선택", options=years, value=years[-1])

        c3, _ = st.columns([2, 1])
        base = c3.selectbox("기준 국가 (선택 시 상대값 모드)", ["(선택 안 함)"] + COUNTRY_LIST)
        relative = base != "(선택 안 함)"
        st.markdown("<div class='control-spacer'></div>", unsafe_allow_html=True)
        toggle_col, _ = st.columns([1, 2])
        with toggle_col:
            krw_on, rate = currency_switch(info, key="rank_krw", disabled=relative)
        st.markdown("<div class='top-filter-spacer'></div>", unsafe_allow_html=True)

    with st.expander("ℹ️ '상대값 모드'가 뭔가요?"):
        st.markdown(
            "기준 국가를 **100**으로 놓고, 다른 나라들이 그 대비 몇인지로 환산해 보여주는 모드입니다.\n\n"
            "- 예) 1인당 GDP에서 **한국을 기준(=100)** 으로 선택 → 미국 ≈ 180, 일본 ≈ 95 처럼 표시\n"
            "- 미국 180 = 미국이 한국의 **1.8배**, 일본 95 = 한국의 **0.95배**\n\n"
            "단위가 큰 지표를 **한국 대비 몇 배인지** 직관적으로 비교할 때 유용합니다. "
            "기준 국가를 '(선택 안 함)'으로 두면 원래 값 그대로 보여주는 일반 모드입니다."
        )

    snap = sub[sub["year"] == year][["country", "value"]].dropna().copy()
    total_n = len(snap)
    if snap.empty:
        st.warning("선택한 연도의 데이터가 없습니다.")
        st.stop()

    if relative:
        if base not in snap["country"].values:
            st.warning(f"{base}의 {year}년 데이터가 없어 상대값을 계산할 수 없습니다.")
            st.stop()
        base_val = snap.loc[snap["country"] == base, "value"].iloc[0]
        snap["disp"] = snap["value"] / base_val * 100
        unit = f"{base}=100 기준"
    else:
        ys, unit = scaled(snap["value"], info, krw_on, rate)
        snap["disp"] = ys.values

    snap = snap.sort_values("disp", ascending=False).reset_index(drop=True)
    snap.insert(0, "순위", snap.index + 1)
    top, bottom = snap.head(10), snap.tail(10)

    st.info(f"이 지표·연도에 데이터가 있는 국가는 **총 {total_n}개국**입니다. "
            f"아래는 그중 상위·하위 10개국입니다.")

    cc1, cc2 = st.columns(2, gap="large")
    for col, data, label, color in [
        (cc1, top, f"Top 10  ·  전체 {total_n}개국 중", "#6366f1"),
        (cc2, bottom, f"Bottom 10  ·  전체 {total_n}개국 중", "#94a3b8"),
    ]:
        with col:
            st.markdown(f"##### {label}")
            fig = px.bar(data.sort_values("disp"), x="disp", y="country",
                         orientation="h", labels={"disp": unit, "country": ""})
            fig.update_traces(marker_color=color,
                              hovertemplate="%{y}<br>%{x:,.2f} " + unit + "<extra></extra>")
            fig.update_xaxes(title=unit)
            st.plotly_chart(style_fig(fig, 400), use_container_width=True)

    st.markdown(f"##### 전체 순위 테이블  ·  총 {total_n}개국")
    show = snap.copy()
    if relative:
        show["원자료"] = show["value"].apply(human_num)
        show[unit] = show["disp"].round(1)
        show = show[["순위", "country", "원자료", unit]].rename(columns={"country": "국가"})
    else:
        show[f"값 ({unit})"] = show["disp"].apply(lambda v: f"{v:,.2f}")
        show = show[["순위", "country", f"값 ({unit})"]].rename(columns={"country": "국가"})
    st.dataframe(show, use_container_width=True, hide_index=True, height=380)


# 4) 상관관계 분석
elif page == "상관관계 분석":
    page_header("상관관계 분석", "🔗")

    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        country = c1.selectbox("국가 선택", COUNTRY_LIST, index=KR_DEFAULT)
        cdf = df[df["country"] == country]
        yrs = sorted(cdf["year"].unique())
        yr_range = c2.select_slider("연도 범위", options=yrs, value=(yrs[0], yrs[-1]))

    cdf = cdf[(cdf["year"] >= yr_range[0]) & (cdf["year"] <= yr_range[1])]
    wide = cdf.pivot_table(index="year", columns="indicator", values="value").reindex(columns=INDICATOR_LIST)
    corr = wide.corr()

    st.markdown("##### 상관계수 히트맵")
    st.caption("값은 −1~+1. **+1에 가까울수록 같이 오르고, −1에 가까울수록 반대로 움직입니다.** "
               "0 부근이면 뚜렷한 관계가 없다는 뜻이며, 상관관계가 곧 인과관계는 아닙니다.")
    if corr.dropna(how="all").empty:
        st.warning("선택 구간에 상관계수를 계산할 데이터가 부족합니다.")
        st.stop()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=560, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.notna(r):
                pairs.append((cols[i], cols[j], r))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    st.markdown("##### 상관계수 상위 지표 쌍")
    if not pairs:
        st.info("계산 가능한 지표 쌍이 없습니다.")
    else:
        labels = [f"{a} ↔ {b}   (r = {r:+.2f}, "
                  f"{'강한 양' if r > 0.5 else '강한 음' if r < -0.5 else '약함'})"
                  for a, b, r in pairs]
        choice = st.selectbox("쌍을 선택하면 회귀선 포함 산점도를 표시합니다", labels)
        a, b, r = pairs[labels.index(choice)]
        sc = wide[[a, b]].dropna()
        fig2 = px.scatter(sc, x=a, y=b, trendline="ols",
                          title=f"{a} vs {b}   ·   r = {r:+.2f}, n = {len(sc)}")
        fig2.update_traces(marker=dict(color="#6366f1", size=8, opacity=0.75))
        st.plotly_chart(style_fig(fig2, 430), use_container_width=True)


# 5) 예측 시뮬레이션
elif page == "예측 시뮬레이션":
    page_header("예측 시뮬레이션", "🔮")

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        country = c1.selectbox("국가 선택", COUNTRY_LIST, index=KR_DEFAULT)
        ind = c2.selectbox("지표 선택", INDICATOR_LIST)
        horizon = c3.slider("예측 기간 (년)", 1, 10, 5)
        info = INDICATOR_INFO[ind]
        st.markdown("<div class='control-spacer'></div>", unsafe_allow_html=True)
        toggle_col, _ = st.columns([1, 2])
        with toggle_col:
            krw_on, rate = currency_switch(info, key="fc_krw")
        st.markdown("<div class='top-filter-spacer'></div>", unsafe_allow_html=True)

    with st.expander("ℹ️ ARIMA 모델이 뭔가요?"):
        st.markdown(
            """
ARIMA는 과거 값, 값의 변화폭, 과거 예측오차를 함께 참고해 미래 값을 추정하는 시계열 모델입니다. 이 화면에서는 여러 **ARIMA(p, d, q)** 조합을 비교한 뒤, 그중 **AIC가 가장 낮은 모델**을 선택합니다.

- **p**: 과거 값을 얼마나 참고할지 정합니다.
- **d**: 추세를 줄이기 위해 데이터를 몇 번 차분할지 정합니다.
- **q**: 과거 예측오차를 얼마나 반영할지 정합니다.

**AIC는 낮을수록 우선 선택**한다고 보면 됩니다. 같은 후보 모델끼리 비교할 때, 데이터 설명력은 높고 불필요한 복잡도는 낮은 모델에 더 좋은 점수를 줍니다. AIC 차이가 2 미만이면 큰 차이가 없고, 4~7 정도면 낮은 쪽이 꽤 유리하며, 10 이상 벌어지면 낮은 쪽이 뚜렷하게 낫다고 해석하면 됩니다.

그래프의 예측선은 모델이 예상한 평균 경로이고, **95% 신뢰구간**은 예측 불확실성 범위입니다. 신뢰구간이 넓을수록 미래 값을 확신하기 어렵다는 뜻입니다. 다만 팬데믹·전쟁·금융위기처럼 과거 패턴에 없던 구조적 충격은 충분히 반영하기 어렵습니다.
            """
        )

    ts = (df[(df["country"] == country) & (df["indicator"] == ind)]
          .sort_values("year")[["year", "value"]].dropna())
    if len(ts) < 10:
        st.warning("ARIMA 학습에 필요한 데이터(최소 10개 연도)가 부족합니다. 다른 국가/지표를 선택하세요.")
        st.stop()

    raw = ts["value"].astype(float).values
    mult = rate if (krw_on and rate) else 1.0
    y = raw * mult
    years = ts["year"].astype(int).values

    # 표시 단위 스케일 (예측 전체에 동일 적용)
    _, unit = scaled(pd.Series(y), info, False, None) if not (info.get("usd") and krw_on) \
        else (None, None)
    div, suf = _pick_scale(float(np.nanmax(np.abs(y))))
    if info.get("usd"):
        unit = (suf + (" ₩" if krw_on else " $")).strip()
    elif info["code"] == "SP.POP.TOTL":
        unit = (suf + " 명").strip()
    elif "%" in info["unit"]:
        unit, div, suf = "%", 1.0, ""
    else:
        unit = info["unit"]

    @st.cache_data(show_spinner=False)
    def fit_arima(values: tuple, max_p=3, max_q=3):
        vals = np.array(values, dtype=float)
        best = None
        for d in (0, 1, 2):
            for p in range(max_p + 1):
                for q in range(max_q + 1):
                    if p == 0 and q == 0:
                        continue
                    try:
                        m = ARIMA(vals, order=(p, d, q)).fit()
                        if best is None or m.aic < best[0]:
                            best = (m.aic, (p, d, q), m)
                    except Exception:
                        continue
        return best

    best = fit_arima(tuple(y))
    if best is None:
        st.error("ARIMA 모델 적합에 실패했습니다. 다른 국가/지표를 선택하세요.")
        st.stop()

    aic, order, model = best
    m1, m2 = st.columns(2)
    m1.metric("선택된 ARIMA 차수 (p, d, q)", str(order))
    m2.metric("AIC (낮을수록 우선 선택)", f"{aic:.1f}")

    fc = model.get_forecast(steps=horizon)
    mean, ci = fc.predicted_mean, fc.conf_int(alpha=0.05)
    lower, upper = ci[:, 0], ci[:, 1]
    fyears = list(range(int(years[-1]) + 1, int(years[-1]) + 1 + horizon))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years, y=y / div, mode="lines+markers", name="실측치",
                             line=dict(color="#4f46e5", width=2)))
    fig.add_trace(go.Scatter(x=fyears, y=mean / div, mode="lines+markers", name="예측치",
                             line=dict(color="#ef4444", dash="dash", width=2)))
    fig.add_trace(go.Scatter(x=fyears + fyears[::-1],
                             y=list(upper / div) + list(lower / div)[::-1],
                             fill="toself", fillcolor="rgba(239,68,68,0.13)",
                             line=dict(color="rgba(255,255,255,0)"),
                             name="95% 신뢰구간", hoverinfo="skip"))
    fig.update_yaxes(title=unit)
    fig.update_xaxes(title="연도")
    st.plotly_chart(style_fig(fig, 440), use_container_width=True)

    pred_df = pd.DataFrame({
        "연도": fyears,
        f"예측값 ({unit})": [f"{v/div:,.2f}" for v in mean],
        "하한 (95%)": [f"{v/div:,.2f}" for v in lower],
        "상한 (95%)": [f"{v/div:,.2f}" for v in upper],
    })
    st.dataframe(pred_df, use_container_width=True, hide_index=True)