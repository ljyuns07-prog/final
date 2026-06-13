# -*- coding: utf-8 -*-
"""
wb_collect.py
World Bank Open Data 수집 모듈 (BeautifulSoup)

이 모듈의 collect() 함수를 app.py가 직접 호출하여 데이터 소스로 사용한다.
즉, '수집 → 앱'이 하나의 파이프라인으로 연결되어 있다.
(12~13주차 BeautifulSoup 학습 내용 적용 — World Bank Indicators API의 XML 응답을 파싱)

standalone 실행 시(`python wb_collect.py`)에는 결과를 worldbank_data.csv로도 저장한다.
"""

import time
import pandas as pd
import requests
from bs4 import BeautifulSoup

# 지표 코드 → 한국어 표기명
INDICATORS = {
    "NY.GDP.MKTP.CD":    "GDP",
    "NY.GDP.PCAP.CD":    "1인당 GDP",
    "NY.GDP.MKTP.KD.ZG": "GDP 성장률",
    "FP.CPI.TOTL.ZG":    "물가상승률",
    "SL.UEM.TOTL.ZS":    "실업률",
    "FR.INR.RINR":       "실질금리",
    "SP.POP.TOTL":       "인구",
    "NE.EXP.GNFS.ZS":    "수출 비중",
    "NE.TRD.GNFS.ZS":    "무역의존도",
    "BN.CAB.XOKA.GD.ZS": "경상수지",
    "NE.GDI.FTOT.ZS":    "총투자",
}

# 주요 46개국(ISO-2). 세미콜론으로 묶어 한 번의 호출로 여러 국가를 받는다.
COUNTRIES = [
    "KR", "US", "JP", "CN", "DE", "GB", "FR", "IT", "CA", "AU",
    "IN", "BR", "RU", "MX", "ID", "TR", "SA", "ZA", "AR", "NL",
    "CH", "SE", "NO", "DK", "FI", "PL", "BE", "AT", "ES", "PT",
    "GR", "IE", "CZ", "HU", "IL", "SG", "MY", "TH", "VN", "PH",
    "NZ", "EG", "NG", "CL", "CO", "PE",
]

DATE_RANGE = "1995:2023"
BASE = "https://api.worldbank.org/v2"


def _parse_xml(content: bytes, indicator_code: str) -> list[dict]:
    """World Bank XML 응답을 BeautifulSoup로 파싱해 레코드 리스트로 반환."""
    soup = BeautifulSoup(content, features="xml")
    rows = []
    # 각 데이터 레코드는 <wb:value>를 정확히 하나 가지므로, value 태그의 부모를
    # 레코드로 보면 루트 컨테이너(<wb:data>)와 혼동되지 않는다.
    for value_tag in soup.find_all("value"):
        rec = value_tag.parent
        country_tag = rec.find("country", recursive=False)
        iso3_tag = rec.find("countryiso3code", recursive=False)
        date_tag = rec.find("date", recursive=False)
        if country_tag is None or date_tag is None:
            continue
        raw = value_tag.get_text(strip=True)
        if raw == "":                       # 결측 제외
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        rows.append({
            "country_code": iso3_tag.get_text(strip=True) if iso3_tag else "",
            "country": country_tag.get_text(strip=True),
            "year": int(date_tag.get_text(strip=True)),
            "indicator_code": indicator_code,
            "indicator": INDICATORS[indicator_code],
            "value": value,
        })
    return rows


def fetch_indicator(indicator_code: str) -> list[dict]:
    """한 지표에 대해 모든 대상 국가의 연도별 값을 수집."""
    url = f"{BASE}/country/{';'.join(COUNTRIES)}/indicator/{indicator_code}"
    params = {"date": DATE_RANGE, "format": "xml", "per_page": "20000"}
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return _parse_xml(resp.content, indicator_code)


def collect(progress=None) -> pd.DataFrame:
    """
    모든 지표를 수집해 long-format DataFrame으로 반환.
    progress: 진행률 콜백(0~1 float, str). Streamlit 진행바 연동용(선택).
    """
    all_rows = []
    n = len(INDICATORS)
    for i, code in enumerate(INDICATORS):
        if progress:
            progress((i) / n, f"수집 중: {INDICATORS[code]} ({code})")
        all_rows.extend(fetch_indicator(code))
        time.sleep(0.3)
    if progress:
        progress(1.0, "수집 완료")
    if not all_rows:
        raise RuntimeError("수집된 데이터가 없습니다. 네트워크 상태를 확인하세요.")
    df = pd.DataFrame(all_rows)
    return df.sort_values(["indicator_code", "country", "year"]).reset_index(drop=True)


if __name__ == "__main__":
    df = collect(progress=lambda p, m: print(f"[{p*100:5.1f}%] {m}"))
    df.to_csv("worldbank_data.csv", index=False, encoding="utf-8-sig")
    print(f"완료: worldbank_data.csv ({len(df)}행, "
          f"{df['country'].nunique()}개국, {df['indicator'].nunique()}개 지표)")
