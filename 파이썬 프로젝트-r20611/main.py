import argparse
import json
import os
import re
from datetime import date, datetime
from html import escape
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import requests
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

# ===== config =====
ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "cheongju_libraries.csv"
GEOCODE_CACHE = ROOT / "data" / "geocode_cache.json"
CHEONGJU_GEOJSON = ROOT / "data" / "cheongju_boundary.geojson"
OUTPUT_DIR = ROOT / "output"

DISTRICTS = ["상당구", "서원구", "흥덕구", "청원구"]
NAME_KEYS = ("SIG_KOR_NM", "sig_kor_nm", "name", "NAME", "adm_nm", "SIG_NM", "구명")

# 청주시 대략적인 범위. 이 밖의 좌표는 변환 오류로 본다.
BBOX = {"lat": (36.45, 36.82), "lon": (127.25, 127.70)}

# 기준 위치 (대략 좌표, 정확한 위치는 --lat/--lon 또는 --place 로 지정)
PRESETS = {
    "청주시청": (36.6426, 127.4890),
    "청주대학교": (36.6527, 127.4954),
    "충북대학교": (36.6283, 127.4562),
    "청주역(오송역)": (36.6200, 127.3270),
}
DEFAULT_PLACE = "청주시청"

WEEKDAYS = "월화수목금토일"


# ===== cleaning =====
TYPE_ORDER = ["공공도서관", "스마트도서관", "자료보존관", "작은도서관"]


def clean_address(addr) -> str:
    if not isinstance(addr, str):
        return ""
    a = re.sub(r"^\s*\d{5}\s+", "", addr.strip())  # 앞쪽 우편번호
    a = re.sub(r"\s+", " ", a)
    a = a.replace("충북 ", "충청북도 ", 1) if a.startswith("충북 ") else a
    if not a.startswith("충청북도"):
        if a.startswith("청주시"):
            a = "충청북도 " + a
        else:
            a = "충청북도 청주시 " + a
    return a


def extract_district(addr: str):
    m = re.search(r"(" + "|".join(DISTRICTS) + ")", addr or "")
    return m.group(1) if m else None


def load_raw(path=DATA_CSV) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def clean(df: pd.DataFrame):
    """정제된 표와 점검 결과(dict)를 돌려준다."""
    log = {"원본 행 수": len(df)}
    df = df.copy()
    for c in df.select_dtypes(["object", "string"]):
        df[c] = df[c].str.strip()
    df["도서관명"] = df["도서관명"].str.replace(r"\s+", " ", regex=True)

    log["누락 값(열별)"] = {c: int(n) for c, n in df.isna().sum().items() if n}
    dup = df.duplicated(subset=["도서관명"], keep="first")
    log["중복 도서관명 제거"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)

    df["주소_정제"] = df["주소"].map(clean_address)
    df["구"] = df["주소_정제"].map(extract_district)
    log["구를 못 찾은 행"] = int(df["구"].isna().sum())

    df["운영구분"] = df["운영구분"].fillna("미확인")
    text = df["운영시간"].fillna("") + df["휴관일"].fillna("")
    df["휴관중"] = text.str.contains("휴관중") | df["비고"].fillna("").eq("휴관중")
    # 과거 휴관 이력이 비고에 남은 경우 (현재 휴관과 구분)
    df["휴관이력"] = df["비고"].fillna("").str.contains("휴관") & ~df["휴관중"]
    df["분류"] = pd.Categorical(df["분류"], TYPE_ORDER, ordered=True)
    df = df.sort_values(["분류", "도서관명"]).reset_index(drop=True)
    df["분류"] = df["분류"].astype(str)
    df["좌표출처"] = df["위도"].notna().map({True: "원본 CSV", False: ""})
    df["실패사유"] = ""
    return df, log


# ===== geocode =====
ADDR_URL = "https://dapi.kakao.com/v2/local/search/address.json"
KEYWORD_URL = "https://dapi.kakao.com/v2/local/search/keyword.json"


def get_key():
    key = os.environ.get("KAKAO_REST_API_KEY")
    if key:
        return key
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("KAKAO_REST_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return None


def in_city(lat, lon) -> bool:
    return BBOX["lat"][0] <= lat <= BBOX["lat"][1] and BBOX["lon"][0] <= lon <= BBOX["lon"][1]


def _call(url, query, key):
    r = requests.get(url, params={"query": query, "size": 1},
                     headers={"Authorization": f"KakaoAK {key}"}, timeout=10)
    r.raise_for_status()
    docs = r.json().get("documents", [])
    if not docs:
        return None
    return float(docs[0]["y"]), float(docs[0]["x"])


def geocode_one(name, address, key):
    """(lat, lon, 출처, 실패사유) — 주소 검색 후 실패하면 '청주 + 이름' 키워드 검색."""
    try:
        for label, url, q in (("주소 검색", ADDR_URL, address),
                              ("키워드 검색", KEYWORD_URL, f"청주 {name}")):
            hit = _call(url, q, key)
            if hit and in_city(*hit):
                return hit[0], hit[1], label, ""
            if hit:
                return None, None, "", f"{label} 결과가 청주시 범위 밖({hit[0]:.4f}, {hit[1]:.4f})"
        return None, None, "", "주소·키워드 검색 결과 없음"
    except requests.HTTPError as e:
        return None, None, "", f"API 오류(HTTP {e.response.status_code}): 키 또는 사용량 확인"
    except requests.RequestException as e:
        return None, None, "", f"네트워크 오류: {type(e).__name__}"


def fill_coordinates(df: pd.DataFrame):
    """좌표가 없는 행을 채우고 (df, 실패 목록 df)를 돌려준다."""
    df = df.copy()
    cache = json.loads(GEOCODE_CACHE.read_text("utf-8")) if GEOCODE_CACHE.exists() else {}
    key = get_key()
    for i, row in df[df["위도"].isna() | df["경도"].isna()].iterrows():
        ck = row["주소_정제"]
        if ck in cache:
            df.loc[i, ["위도", "경도"]] = cache[ck]
            df.loc[i, "좌표출처"] = "카카오(캐시)"
            continue
        if not key:
            df.loc[i, "실패사유"] = "카카오 API 키(KAKAO_REST_API_KEY)가 설정되지 않음"
            continue
        lat, lon, how, why = geocode_one(row["도서관명"], ck, key)
        if lat is None:
            df.loc[i, "실패사유"] = why
        else:
            df.loc[i, ["위도", "경도"]] = [lat, lon]
            df.loc[i, "좌표출처"] = f"카카오({how})"
            cache[ck] = [lat, lon]
    GEOCODE_CACHE.parent.mkdir(exist_ok=True)
    GEOCODE_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), "utf-8")
    failed = df[df["위도"].isna() | df["경도"].isna()]
    failed = failed[["분류", "도서관명", "주소", "주소_정제", "실패사유"]]
    return df, failed


# ===== hours =====
_RANGE = re.compile(r"([월화수목금토일])\s*[-~]\s*([월화수목금토일])")
_T24 = re.compile(r"(\d{1,2}):(\d{2})\s*[-~]\s*(\d{1,2}):(\d{2})")
_TKR = re.compile(r"(오전|오후)?\s*(\d{1,2})시(?:\s*(\d{1,2})분)?\s*~\s*(오전|오후)?\s*(\d{1,2})시(?:\s*(\d{1,2})분)?")


def _days(seg):
    m = _RANGE.search(seg)
    if m:
        a, b = WEEKDAYS.index(m.group(1)), WEEKDAYS.index(m.group(2))
        return {(a + k) % 7 for k in range((b - a) % 7 + 1)}
    if re.search(r"매일|상시|365|연중", seg):
        return set(range(7))
    if "평일" in seg:
        return set(range(5))
    if "주말" in seg:
        return {5, 6}
    return None


def _hm(h, m, ampm):
    h = int(h)
    if ampm == "오후" and h < 12:
        h += 12
    return h * 60 + int(m or 0)


def _times(seg):
    m = _T24.search(seg)
    if m:
        return int(m[1]) * 60 + int(m[2]), int(m[3]) * 60 + int(m[4])
    m = _TKR.search(seg)
    if m:
        end_ampm = m[4] or m[1]
        return _hm(m[2], m[3], m[1]), _hm(m[5], m[6], end_ampm)
    return None


def parse_hours(text):
    """[(요일집합, 시작분, 끝분), ...]  해석 못 하면 빈 목록."""
    if not isinstance(text, str) or "휴관중" in text:
        return []
    out, days = [], None
    for seg in text.split("/"):
        d = _days(seg)
        days = d if d is not None else days
        t = _times(seg)
        if days is not None and t:
            out.append((days, t[0], t[1]))
    return out


def closed_weekdays(text):
    if not isinstance(text, str):
        return set()
    s = {WEEKDAYS.index(c) for c in re.findall(r"([월화수목금토일])요일", text)}
    if "주말" in text:
        s |= {5, 6}
    if re.search(r"연중무휴", text):
        return set()
    return s


def is_open(hours_text, closed_text, when: datetime):
    """True / False / None(정보 부족)."""
    if isinstance(hours_text, str) and "휴관중" in hours_text:
        return False
    slots = parse_hours(hours_text)
    if not slots:
        return None
    wd, minute = when.weekday(), when.hour * 60 + when.minute
    if wd in closed_weekdays(closed_text):
        return False
    return any(wd in d and s <= minute < e for d, s, e in slots)


def open_on(hours_text, closed_text, weekday: int):
    """그 요일에 문을 여는가 (True/False/None)."""
    slots = parse_hours(hours_text)
    if not slots:
        return None
    if weekday in closed_weekdays(closed_text):
        return False
    return any(weekday in d for d, _, _ in slots)


# ===== analysis =====
R_EARTH_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """두 지점(스칼라 또는 numpy 배열) 사이의 직선거리(km)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(np.asarray(lon2) - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(a))


def located(df):
    return df.dropna(subset=["위도", "경도"]).reset_index(drop=True)


def district_counts(df):
    """구별 전체 시설 수와 (좌표 확보된) 지도 표시 수, 유형별 교차표."""
    cross = pd.crosstab(df["구"], df["분류"]).reindex(DISTRICTS, fill_value=0)
    out = cross.copy()
    out.insert(0, "전체", cross.sum(axis=1))
    out["지도표시"] = df.dropna(subset=["위도"]).groupby("구").size().reindex(DISTRICTS, fill_value=0)
    out.loc["합계"] = out.sum()
    return out.astype(int).rename_axis("구").reset_index()


# ---------- 추천 ----------
WEIGHTS = {"거리": 0.5, "운영": 0.3, "유형": 0.2}
FAR_KM = 15.0  # 이 거리 이상이면 거리 점수 0


def recommend(df, lat, lon, when=None, *, districts=None,
              types=None, radius_km=None, top=3, weights=WEIGHTS, place="기준 위치"):
    """규칙 기반 점수(0~100)로 상위 N곳을 돌려준다. 사유 문장 포함."""
    when = when or datetime.now()
    d = located(df)
    if districts:
        d = d[d["구"].isin(districts)]
    if types:
        d = d[d["분류"].isin(types)]
    d = d[~d["휴관중"]].copy()
    d["거리_km"] = haversine_km(lat, lon, d["위도"].values, d["경도"].values).round(2)
    if radius_km:
        d = d[d["거리_km"] <= radius_km]
    if d.empty:
        return d.assign(점수=[], 추천사유=[])

    wd = ["월", "화", "수", "목", "금", "토", "일"][when.weekday()]
    rows = []
    for _, r in d.iterrows():
        s_dist = max(0.0, 1 - r["거리_km"] / FAR_KM)
        op = is_open(r["운영시간"], r["휴관일"], when)
        s_hours = {True: 1.0, None: 0.4, False: 0.0}[op]
        s_type = 1.0 if r["운영구분"] == "공립" else (0.6 if r["운영구분"] == "미확인" else 0.4)
        score = 100 * (weights["거리"] * s_dist + weights["운영"] * s_hours + weights["유형"] * s_type)

        why = [f"{place}에서 직선 {r['거리_km']:.1f}km"]
        why.append({True: f"{wd}요일 지금 열려 있어요", None: "운영시간 정보가 부족해 전화 확인이 필요해요",
                    False: f"{wd}요일 이 시간에는 닫혀 있어요"}[op])
        why.append("공립 시설" if r["운영구분"] == "공립" else f"{r['분류']}({r['운영구분']})")
        rows.append((score, " · ".join(why)))
    d["점수"] = [round(s, 1) for s, _ in rows]
    d["추천사유"] = [t for _, t in rows]
    d["지금개관"] = [is_open(r["운영시간"], r["휴관일"], when) for _, r in d.iterrows()]
    return d.sort_values(["점수", "거리_km"], ascending=[False, True]).head(top).reset_index(drop=True)


def nearest(df, lat, lon, n=1):
    d = located(df)
    d["거리_km"] = haversine_km(lat, lon, d["위도"].values, d["경도"].values).round(2)
    return d.sort_values("거리_km").head(n).reset_index(drop=True)


# ===== mapgen =====
TYPE_COLOR = {"공공도서관": "blue", "스마트도서관": "green", "자료보존관": "purple", "작은도서관": "orange"}
GU_STYLE = {
    "상당구": "#e53935",
    "서원구": "#1e88e5",
    "흥덕구": "#43a047",
    "청원구": "#8e24aa",
}


def _v(x):
    return escape(str(x)) if isinstance(x, str) and x.strip() else "정보 없음"


def _extract_gu_label(props: dict) -> str | None:
    if not isinstance(props, dict):
        return None
    for k in NAME_KEYS:
        val = str(props.get(k, "")).strip()
        for gu in DISTRICTS:
            if gu in val:
                return gu
    return None


def load_cheongju_geojson(geojson_path=CHEONGJU_GEOJSON):
    """청주시 경계 GeoJSON을 불러와 (원본 dict, 외곽 마스크 GeoJSON dict, 구 라벨 목록)을 반환한다."""
    p = Path(geojson_path)
    if not p.exists():
        return None, None, []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        features = data.get("features", [])
        polys = []
        labels = []
        for f in features:
            geom = f.get("geometry")
            if not geom:
                continue
            shp = shape(geom)
            polys.append(shp)
            gu_name = _extract_gu_label(f.get("properties", {}))
            if gu_name:
                pt = shp.representative_point()
                labels.append((gu_name, pt.y, pt.x))
        if not polys:
            return None, None, []
        city_union = unary_union(polys)
        outer_box = box(-180.0, -90.0, 180.0, 90.0)
        mask_geo = mapping(outer_box.difference(city_union))
        return data, mask_geo, labels
    except Exception:
        return None, None, []


def popup_html(r, ref=None):
    badges = ""
    if r["휴관중"]:
        badges += '<span style="background:#d32f2f;color:#fff;padding:1px 6px;border-radius:4px">휴관중</span> '
    if r["휴관이력"]:
        badges += '<span style="background:#f9a825;color:#000;padding:1px 6px;border-radius:4px">휴관 이력 있음</span> '
    dist = f"<tr><td>기준점 거리</td><td>{r['거리_km']:.2f}km</td></tr>" if ref and "거리_km" in r else ""
    note = f"<tr><td>비고</td><td>{_v(r['비고'])}</td></tr>" if isinstance(r["비고"], str) and r["비고"] != "휴관중" else ""
    return (f'<div style="font-family:sans-serif;font-size:13px;min-width:230px"><b style="font-size:15px">{escape(r["도서관명"])}</b><br>'
            f'{badges}<table style="margin-top:4px;line-height:1.5">'
            f'<tr><td>유형</td><td>{_v(r["분류"])} · {_v(r["운영구분"])}</td></tr>'
            f'<tr><td>구</td><td>{_v(r["구"])}</td></tr>'
            f'<tr><td>주소</td><td>{_v(r["주소_정제"])}</td></tr>'
            f'<tr><td>전화</td><td>{_v(r["전화번호"])}</td></tr>'
            f'<tr><td>운영시간</td><td>{_v(r["운영시간"])}</td></tr>'
            f'<tr><td>휴관일</td><td>{_v(r["휴관일"])}</td></tr>{dist}{note}</table></div>')


def _marker(r, ref=None, color=None):
    icon = "ban" if r["휴관중"] else "book"
    return folium.Marker([r["위도"], r["경도"]], tooltip=r["도서관명"],
                         popup=folium.Popup(popup_html(r, ref), max_width=320),
                         icon=folium.Icon(color="red" if r["휴관중"] else (color or TYPE_COLOR.get(r["분류"], "gray")),
                                          icon=icon, prefix="fa"))


def build_map(df, *, ref=None, radius_km=None, recs=None, missing=0):
    """ref=(이름, 위도, 경도). recs=추천 결과."""
    d = located(df)
    if ref:
        d = d.assign(거리_km=haversine_km(ref[1], ref[2], d["위도"].values, d["경도"].values).round(2))
    center = [ref[1], ref[2]] if ref else [d["위도"].mean(), d["경도"].mean()]
    m = folium.Map(location=center, zoom_start=11, tiles="OpenStreetMap", control_scale=True)

    geo_raw, mask_geo, gu_labels = load_cheongju_geojson()

    # 1. 청주시 외곽 반투명 회색 마스크
    if mask_geo:
        folium.GeoJson(
            data=mask_geo,
            name="청주시 외곽 마스크",
            style_function=lambda _: {
                "fillColor": "#1e1e1e",
                "fillOpacity": 0.55,
                "color": "#37474f",
                "weight": 1.5,
            },
            interactive=False,
        ).add_to(m)

    # 2. 청주시 4개 구 경계선
    if geo_raw:
        g_border = folium.FeatureGroup(name="구 경계선", show=True)
        folium.GeoJson(
            data=geo_raw,
            style_function=lambda feat: {
                "fill": False,
                "color": GU_STYLE.get(_extract_gu_label(feat.get("properties", {})), "#37474f"),
                "weight": 2.2,
                "opacity": 0.85,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=[k for k in NAME_KEYS if any(k in (f.get("properties") or {}) for f in geo_raw.get("features", []))],
                aliases=["행정구역"],
                sticky=True,
            ) if any(k in (f.get("properties") or {}) for f in geo_raw.get("features", []) for k in NAME_KEYS) else None,
            interactive=True,
        ).add_to(g_border)
        g_border.add_to(m)

    # 3. 청주시 4개 구 이름 라벨
    if gu_labels:
        g_label = folium.FeatureGroup(name="구 이름 라벨", show=True)
        for gu_name, lat, lon in gu_labels:
            border_col = GU_STYLE.get(gu_name, "#263238")
            folium.Marker(
                [lat, lon],
                icon=folium.DivIcon(
                    html=(
                        f'<div style="display:inline-block;padding:3px 9px;border-radius:999px;'
                        f'background:rgba(255,255,255,0.92);border:2px solid {border_col};'
                        f'color:#111;font-weight:700;font-size:12px;white-space:nowrap;'
                        f'box-shadow:0 1px 4px rgba(0,0,0,0.22);transform:translate(-50%,-50%);">'
                        f'{escape(gu_name)}</div>'
                    )
                ),
            ).add_to(g_label)
        g_label.add_to(m)

    for _, r in d[d["구"].isin(DISTRICTS)].iterrows():
        _marker(r, ref).add_to(m)
    for t, color in TYPE_COLOR.items():
        sub = d[d["분류"] == t]
        if sub.empty:
            continue
        g = folium.FeatureGroup(name=t, show=False)
        for _, r in sub.iterrows():
            folium.CircleMarker([r["위도"], r["경도"]], radius=9, color=color, fill=True, fill_opacity=0.35,
                                tooltip=f"{r['도서관명']} ({t})").add_to(g)
        g.add_to(m)

    if ref:
        g = folium.FeatureGroup(name=f"기준 위치: {ref[0]}", show=True)
        folium.Marker(ref[1:], tooltip=f"기준 위치: {ref[0]}", icon=folium.Icon(color="black", icon="star", prefix="fa")).add_to(g)
        if radius_km:
            folium.Circle(ref[1:], radius=radius_km * 1000, color="#1976d2", fill=True, fill_opacity=0.08,
                          tooltip=f"반경 {radius_km:g}km").add_to(g)
        g.add_to(m)
    if ref and recs is not None and len(recs):
        g = folium.FeatureGroup(name="추천 Top (연결선)", show=True)
        for i, r in recs.iterrows():
            folium.PolyLine([ref[1:], [r["위도"], r["경도"]]], color="#d81b60", weight=3, dash_array="6",
                            tooltip=f"{i + 1}위 {r['도서관명']} · {r['거리_km']:.1f}km · {r['점수']}점").add_to(g)
            folium.Marker([r["위도"], r["경도"]], icon=folium.DivIcon(
                html=f'<div style="background:#d81b60;color:#fff;border-radius:50%;width:22px;height:22px;text-align:center;'
                     f'line-height:22px;font-weight:bold;margin:-38px 0 0 14px">{i + 1}</div>')).add_to(g)
        g.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


# ===== report =====
def build_report(df, log, failed, counts, recs, ref_name):
    n_total, n_loc = len(df), int(df["위도"].notna().sum())
    L = ["길찾는 판다스 - 청주시 도서관 요약 리포트", f"생성일: {date.today():%Y-%m-%d}", "=" * 50, "",
         "[1] 데이터 점검",
         f"- 원본 {log['원본 행 수']}행 → 중복 제거 후 {n_total}곳",
         f"- 누락 값: {log['누락 값(열별)']}",
         f"- 좌표 확보 {n_loc}곳 / 실패 {len(failed)}곳 (failed_geocoding.csv 에 사유 기록)",
         f"- 휴관중 표시 시설: {', '.join(df[df['휴관중']]['도서관명']) or '없음'}", "",
         "[2] 구별 도서관 수"]
    L += ["  " + line for line in counts.to_string(index=False).splitlines()]
    L += ["", "[3] 추천 (기준 위치: " + ref_name + ")"]
    if recs is None or len(recs) == 0:
        L.append("- 조건에 맞는 도서관이 없어요.")
    for i, r in recs.iterrows() if recs is not None else []:
        L.append(f"{i + 1}. {r['도서관명']} ({r['점수']}점) - {r['추천사유']}")
    if len(failed):
        L += ["", "[참고] 좌표를 못 구한 시설이 많으면 카카오 REST API 키를 설정한 뒤 다시 실행하세요."]
    return "\n".join(L) + "\n"


# ===== pipeline =====
def prepare():
    df, log = clean(load_raw())
    df, failed = fill_coordinates(df)
    return df, log, failed


def resolve_ref(place=None, lat=None, lon=None):
    if lat is not None and lon is not None:
        return (place or "지정 위치", float(lat), float(lon))
    place = place or DEFAULT_PLACE
    if place not in PRESETS:
        raise SystemExit(f"알 수 없는 기준 위치예요: {place} (가능: {', '.join(PRESETS)} 또는 --lat/--lon)")
    return (place, *PRESETS[place])


def run(place=None, lat=None, lon=None, radius=1.5, top=3, out=OUTPUT_DIR, when=None):
    out.mkdir(exist_ok=True)
    df, log, failed = prepare()
    ref = resolve_ref(place, lat, lon)
    counts = district_counts(df)
    recs = recommend(df, ref[1], ref[2], when or datetime.now(), top=top, place=ref[0])

    df.drop(columns=["실패사유"]).to_csv(out / "cleaned_libraries.csv", index=False, encoding="utf-8-sig")
    failed.to_csv(out / "failed_geocoding.csv", index=False, encoding="utf-8-sig")
    counts.to_csv(out / "district_counts.csv", index=False, encoding="utf-8-sig")
    recs.drop(columns=["지금개관"], errors="ignore").to_csv(out / "recommendations.csv", index=False, encoding="utf-8-sig")
    m = build_map(df, ref=ref, radius_km=radius, recs=recs, missing=len(failed))
    m.save(out / "library_map.html")
    text = build_report(df, log, failed, counts, recs, ref[0])
    (out / "summary_report.txt").write_text(text, encoding="utf-8")
    return text


# ===== location =====
def current_location():
    try:
        j = requests.get("https://ipapi.co/json/", timeout=5).json()
        lat, lon = float(j["latitude"]), float(j["longitude"])
        return {"name": f"현재 위치(IP 추정, {j.get('city', '')})", "lat": lat, "lon": lon, "ok": True}
    except Exception:
        lat, lon = PRESETS[DEFAULT_PLACE]
        return {"name": f"{DEFAULT_PLACE}(현재 위치를 알 수 없어 대신 사용)", "lat": lat, "lon": lon, "ok": False}


# ===== CLI =====
def cli():
    ap = argparse.ArgumentParser(description="청주시 도서관 지도·분석·추천")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "nearby"):
        p = sub.add_parser(name)
        p.add_argument("--place", help=f"기준 위치 이름 ({', '.join(PRESETS)})")
        p.add_argument("--lat", type=float)
        p.add_argument("--lon", type=float)
        p.add_argument("--here", action="store_true", help="현재 위치(IP 기반 추정) 사용")
        p.add_argument("--top", type=int, default=3)
    sub.add_parser("site", help="게시용 정적 페이지(dist/index.html) 만들기")
    r = sub.choices["run"]
    r.add_argument("--radius", type=float, default=1.5, help="기준 위치 반경 원(km)")
    a = ap.parse_args()

    if a.cmd == "site":
        run()
        html = (OUTPUT_DIR / "library_map.html").read_text(encoding="utf-8")
        html = html.replace("<head>", '<head>\n<title>길찾는 판다스 - 청주시 도서관 지도</title>'
                            '\n<meta name="description" content="청주시 도서관 47곳의 위치와 구별 분포를 지도에서 확인해요.">', 1)
        (ROOT / "dist").mkdir(exist_ok=True)
        (ROOT / "dist" / "index.html").write_text(html, encoding="utf-8")
        print("dist/index.html 을 만들었어요.")
        return

    if a.here:
        loc = current_location()
        a.place, a.lat, a.lon = loc["name"], loc["lat"], loc["lon"]
        print(f"[현재 위치] {loc['name']} ({loc['lat']:.4f}, {loc['lon']:.4f})")

    if a.cmd == "run":
        print(run(a.place, a.lat, a.lon, a.radius, a.top))
        print("결과 파일은 output/ 폴더에 저장했어요 (library_map.html 을 브라우저로 여세요).")
    else:
        df, _, _ = prepare()
        ref = resolve_ref(a.place, a.lat, a.lon)
        n = nearest(df, ref[1], ref[2], 1).iloc[0]
        print(f"{ref[0]}에서 가장 가까운 도서관: {n['도서관명']} ({n['거리_km']}km) - {n['주소_정제']}, {n['전화번호']}")
        print("\n맞춤 추천 Top", a.top)
        for i, x in recommend(df, ref[1], ref[2], top=a.top, place=ref[0]).iterrows():
            print(f"{i + 1}. {x['도서관명']} ({x['점수']}점) - {x['추천사유']}")


# ===== 웹 화면 =====
def web():
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(page_title="길찾는 판다스", page_icon="📚", layout="wide")

    # Streamlit이 영어로 고정해 둔 선택 상자 문구를 한글로 바꾼다.
    components.html("""
    <script>
    const MAP = {"Select all": "전체 선택", "No results": "결과 없음"};
    const doc = window.parent.document;
    function translate(root) {
      const w = doc.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      let n;
      while ((n = w.nextNode())) {
        const t = n.nodeValue.trim();
        if (MAP[t] && n.nodeValue.trim() === t) n.nodeValue = n.nodeValue.replace(t, MAP[t]);
      }
    }
    new MutationObserver(() => translate(doc.body)).observe(doc.body, {childList: true, subtree: true, characterData: true});
    translate(doc.body);
    </script>
    """, height=0)

    @st.cache_data(show_spinner="도서관 데이터를 준비하고 있어요…")
    def load():
        return prepare()

    df, log, failed = load()
    st.title("📚 길찾는 판다스")
    st.caption("청주시 도서관 위치·구별 분포·맞춤 추천")

    with st.sidebar:
        st.header("조건")
        where = st.selectbox("기준 위치", list(PRESETS) + ["현재 위치(IP 추정)"])
        if where == "현재 위치(IP 추정)":
            loc = current_location()
            ref = (loc["name"], loc["lat"], loc["lon"])
        else:
            ref = (where, *PRESETS[where])
        gu = st.multiselect("구", DISTRICTS, default=DISTRICTS)
        types = st.multiselect("시설 유형", sorted(df["분류"].unique()), default=sorted(df["분류"].unique()))
        day = st.selectbox("요일", ["지금"] + list("월화수목금토일"))
        hour = st.slider("시각", 0, 23, datetime.now().hour) if day != "지금" else None
        radius = st.slider("기준 위치 반경(km)", 0.5, 5.0, 1.5, 0.5)

    when = datetime.now()
    if day != "지금":
        delta = "월화수목금토일".index(day) - when.weekday()
        when = when.replace(hour=hour, minute=0) + pd.Timedelta(days=delta)

    view = df[df["구"].isin(gu) & df["분류"].isin(types)]
    recs = recommend(df, ref[1], ref[2], when,
                     districts=gu, types=types, radius_km=radius, top=3, place=ref[0])

    c = st.columns(4)
    c[0].metric("조건에 맞는 시설", f"{len(view)}곳")
    c[1].metric("지도에 표시", f"{int(view['위도'].notna().sum())}곳")
    c[2].metric("좌표 변환 실패", f"{len(failed)}곳")
    c[3].metric("휴관중", f"{int(view['휴관중'].sum())}곳")
    if len(failed):
        st.warning(f"주소를 좌표로 바꾸지 못한 시설이 {len(failed)}곳 있어요. 카카오 REST API 키를 설정하면 대부분 채워져요.")

    tab_map, tab_rec, tab_stat, tab_data = st.tabs(["지도", "추천", "분석", "데이터"])

    with tab_map:
        m = build_map(view, ref=ref, radius_km=radius, recs=recs, missing=len(failed))
        components.html(m.get_root().render(), height=640)
        st.caption("오른쪽 위 레이어 상자에서 유형·기준 위치·추천 경로를 켜고 끌 수 있어요.")

    with tab_rec:
        st.subheader(f"{ref[0]} 기준 Top 3")
        if recs.empty:
            st.info("반경 안에 조건에 맞는 도서관이 없어요. 반경을 늘리거나 필터를 넓혀 보세요.")
        for i, r in recs.iterrows():
            with st.container(border=True):
                st.markdown(f"**{i + 1}위 · {r['도서관명']}**  ({r['점수']}점)")
                st.write(r["추천사유"])
                st.caption(f"{r['주소_정제']} · {r['전화번호'] if isinstance(r['전화번호'], str) else '전화 정보 없음'}")
        nn = nearest(df, ref[1], ref[2], 1)
        st.info(f"가장 가까운 도서관: **{nn.loc[0, '도서관명']}** ({nn.loc[0, '거리_km']}km)")

    with tab_stat:
        st.subheader("구별 도서관 수")
        counts = district_counts(df)
        st.bar_chart(counts[counts["구"] != "합계"].set_index("구")["전체"])
        st.dataframe(counts, hide_index=True, width='stretch')

    with tab_data:
        st.dataframe(view.drop(columns=["실패사유"]), hide_index=True, width='stretch')
        if len(failed):
            st.subheader("좌표 변환 실패 목록")
            st.dataframe(failed, hide_index=True, width='stretch')


def _in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if _in_streamlit():
    web()
elif __name__ == "__main__":
    cli()