"""원자료(KNHANES 2013-2023, NHANES 2011-2018/2021-2023)에서 분석 자료를 생성한다.

기준: Anemia_ML_Protocol_KNHANES_NHANES.docx v1.0 및 프로토콜_데이터_문제와_처리_기록.md.
출력: data/tier_a_full.csv.gz, data/paired_ab.csv.gz, 집계표(cohort_summary.csv 등).
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import pyreadstat
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KN_DIR = ROOT / "data" / "knhanes"
NH_DIR = ROOT / "data" / "nhanes"
OUT = HERE / "data"
SEED = 20261109

TIER_A = ["age", "sex", "education", "income", "marital", "height", "weight", "bmi", "waist",
          "sbp", "dbp", "smoking", "alcohol", "sleep", "hypertension_history", "diabetes_history",
          "dyslipidemia_history", "kidney_history", "menopause", "parity"]
TIER_B_ADD = ["fasting_glucose", "triglycerides", "hba1c", "total_cholesterol", "hdl", "ast", "alt",
              "egfr", "bun"]
CATEGORICAL = {"sex": [1, 2], "education": [0, 1, 2, 3], "income": [1, 2, 3, 4], "marital": [0, 1, 2],
               "smoking": [0, 1, 2], "alcohol": [0, 1, 2], "hypertension_history": [0, 1],
               "diabetes_history": [0, 1], "dyslipidemia_history": [0, 1], "kidney_history": [0, 1],
               "menopause": [0, 1], "parity": [0, 1]}
NH_CYCLES = {"G": "2011-2012", "H": "2013-2014", "I": "2015-2016", "J": "2017-2018", "L": "2021-2023"}
US_INCOME_CUTS = None  # DEMO_F에서 계산


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def valid(series, allowed):
    s = pd.to_numeric(series, errors="coerce")
    return s.where(s.isin(allowed))


def num(series, missing_codes=()):
    s = pd.to_numeric(series, errors="coerce")
    return s.where(~s.isin(missing_codes))


def mean_valid(frame):
    return frame.mean(axis=1, skipna=True)


def ckd_epi_2021(scr, age, sex):
    """CKD-EPI 2021 race-free. sex: 1 남, 2 여. scr mg/dL."""
    female = sex == 2
    kappa = np.where(female, 0.7, 0.9)
    alpha = np.where(female, -0.241, -0.302)
    ratio = scr / kappa
    egfr = (142 * np.minimum(ratio, 1) ** alpha * np.maximum(ratio, 1) ** -1.200
            * 0.9938 ** age * np.where(female, 1.012, 1.0))
    return pd.Series(egfr, index=scr.index).where(scr > 0)


# --------------------------------------------------------------------------- KNHANES
KN_COLS = ["year", "id", "age", "sex", "HE_HB", "HE_MCV", "HE_prg", "LW_ms", "LW_mp", "LW_pr", "LW_mt",
           "educ", "graduat", "ho_incm", "marri_1", "marri_2", "HE_ht", "HE_wt", "HE_BMI", "HE_wc",
           "HE_sbp1", "HE_sbp2", "HE_sbp3", "HE_dbp1", "HE_dbp2", "HE_dbp3", "BS1_1", "BS3_1", "BD1",
           "BD1_11", "BP8", "Total_slp_wk", "BP16_1", "BP16_11", "BP16_12", "BP16_13", "BP16_14",
           "DI1_dg", "DE1_dg", "DI2_dg", "DN1_dg", "HE_fst", "HE_glu", "HE_TG", "HE_HbA1c", "HE_chol",
           "HE_HDL_st2", "HE_ast", "HE_alt", "HE_alt_etc", "HE_crea", "HE_BUN", "wt_itvex", "kstrata",
           "psu", "N_EN", "N_PROT", "N_FE", "N_VITC"]


def load_knhanes_year(y):
    path = KN_DIR / f"HN{y:02d}_ALL(SAS)" / f"hn{y:02d}_all.sas7bdat"
    _, meta = pyreadstat.read_sas7bdat(path, metadataonly=True)
    lower = {c.lower(): c for c in meta.column_names}
    use = [lower[c.lower()] for c in KN_COLS if c.lower() in lower]
    d, _ = pyreadstat.read_sas7bdat(path, usecols=use)
    d.columns = [next(c for c in KN_COLS if c.lower() == col.lower()) for col in d.columns]
    for c in KN_COLS:
        if c not in d:
            d[c] = np.nan
    return d, path


def harmonize_knhanes(d):
    out = pd.DataFrame(index=d.index)
    out["country"] = "KNHANES"
    out["period"] = d["year"].astype(int).astype(str)
    out["year"] = d["year"].astype(int)
    out["pid"] = "KN" + d["id"].astype(str)
    out["age"] = num(d["age"])
    out["sex"] = valid(d["sex"], [1, 2])
    out["hb"] = num(d["HE_HB"]).where(lambda s: s > 0)
    out["mcv"] = num(d["HE_MCV"]).where(lambda s: s > 0)

    # 현재 임신(자기보고, 프로토콜 §6.1): 검진 당일 HE_prg=1 또는 건강설문 월경여부 '임신중'
    # (2014+ LW_ms=3, 2013 LW_mp=1). 미국의 RIDEXPRG(검진)+RHD143(면접)과 같은 구조.
    lw_ms = num(d["LW_ms"])
    lw_mp = num(d["LW_mp"])
    y2013 = out["year"] == 2013
    pregnant = (num(d["HE_prg"]) == 1) | ((~y2013) & (lw_ms == 3)) | (y2013 & (lw_mp == 1))
    out["pregnant_positive"] = pregnant & (out["sex"] == 2)

    # 학력: 0 고졸 미만, 1 고졸, 2 대학 경험·전문학위(학사 미만), 3 학사 이상
    educ = num(d["educ"], (88, 99))
    grad = num(d["graduat"], (8, 9))
    edu = pd.Series(np.nan, index=d.index)
    edu[educ.isin([1, 2, 3, 4])] = 0
    edu[(educ == 5) & grad.isin([2, 3, 4])] = 0
    edu[(educ == 5) & (grad == 1)] = 1
    edu[educ == 6] = 2
    edu[(educ == 7) & grad.isin([2, 3, 4])] = 2
    edu[(educ == 7) & (grad == 1)] = 3
    edu[educ == 8] = 3
    out["education"] = edu
    out["income"] = valid(d["ho_incm"], [1, 2, 3, 4])
    m1, m2 = num(d["marri_1"]), num(d["marri_2"])
    mar = pd.Series(np.nan, index=d.index)
    mar[m2 == 1] = 0
    mar[m2.isin([2, 3, 4])] = 1
    mar[m1 == 2] = 2
    out["marital"] = mar
    out["height"] = num(d["HE_ht"]).where(lambda s: s > 0)
    out["weight"] = num(d["HE_wt"]).where(lambda s: s > 0)
    out["bmi"] = num(d["HE_BMI"]).where(lambda s: s > 0)
    out["waist"] = num(d["HE_wc"]).where(lambda s: s > 0)
    # 한국 혈압: 유효 반복값 평균. 0 이하는 유효 코드 근거가 없어 평균에서 제외.
    sbp = d[["HE_sbp1", "HE_sbp2", "HE_sbp3"]].apply(pd.to_numeric, errors="coerce")
    dbp = d[["HE_dbp1", "HE_dbp2", "HE_dbp3"]].apply(pd.to_numeric, errors="coerce")
    out["sbp"] = mean_valid(sbp.where(sbp > 0))
    out["dbp"] = mean_valid(dbp.where(dbp > 0))
    out["kn_dbp_zero_dropped"] = (dbp == 0).sum(axis=1)
    # 흡연: 0 평생 100개비 미만, 1 과거, 2 현재
    bs1, bs3 = num(d["BS1_1"]), num(d["BS3_1"])
    smk = pd.Series(np.nan, index=d.index)
    smk[bs1.isin([1, 3])] = 0
    smk[(bs1 == 2) & (bs3 == 3)] = 1
    smk[(bs1 == 2) & bs3.isin([1, 2])] = 2
    out["smoking"] = smk
    # 음주: 0 지난1년 0회, 1 월1회 미만, 2 월1회 이상
    bd1, bd11 = num(d["BD1"]), num(d["BD1_11"])
    alc = pd.Series(np.nan, index=d.index)
    alc[bd11 == 1] = 0
    alc[bd11 == 2] = 1
    alc[bd11.isin([3, 4, 5, 6])] = 2
    alc[(bd1 == 1) & (bd11 == 8)] = 0
    out["alcohol"] = alc
    # 수면시간(시간)
    yr = out["year"]
    sleep = pd.Series(np.nan, index=d.index)
    a = yr.between(2013, 2015)
    sleep[a] = num(d.loc[a, "BP8"], (88, 99)).where(lambda s: s.between(1, 24))
    b = yr.between(2016, 2018)
    sleep[b] = num(d.loc[b, "Total_slp_wk"], (8888, 9999)) / 60
    c = yr.isin([2019, 2020, 2022, 2023])
    sleep[c] = num(d.loc[c, "BP16_1"], (88, 99))
    e = yr == 2021
    bh, bm = num(d.loc[e, "BP16_11"], (88, 99)), num(d.loc[e, "BP16_12"], (88, 99))
    wh, wm = num(d.loc[e, "BP16_13"], (88, 99)), num(d.loc[e, "BP16_14"], (88, 99))
    sleep[e] = (((wh * 60 + wm) - (bh * 60 + bm)) % 1440) / 60
    out["sleep"] = sleep
    for new, old in [("hypertension_history", "DI1_dg"), ("diabetes_history", "DE1_dg"),
                     ("dyslipidemia_history", "DI2_dg"), ("kidney_history", "DN1_dg")]:
        out[new] = valid(d[old], [0, 1])
    # 폐경: 자연폐경 1, 월경 중 0, 인공폐경·수유·기타·모름은 결측
    meno = pd.Series(np.nan, index=d.index)
    meno[(~y2013) & (lw_ms == 2)] = 0
    meno[(~y2013) & (lw_ms == 5)] = 1
    meno[y2013 & (lw_ms == 2)] = 0
    meno[y2013 & (lw_ms == 3) & (lw_mp == 3)] = 1
    out["menopause"] = meno
    # 출산 경험(20-59세 여성): 1 있음, 0 없음 또는 임신 경험 없음 분기
    lw_mt, lw_pr = num(d["LW_mt"]), num(d["LW_pr"])
    par = pd.Series(np.nan, index=d.index)
    par[lw_mt == 1] = 1
    par[lw_mt == 2] = 0
    par[(lw_mt == 8) & (lw_pr == 2)] = 0
    out["parity"] = par
    # Tier B
    out["fasting_hours"] = num(d["HE_fst"])
    out["fasting_glucose"] = num(d["HE_glu"]).where(lambda s: s > 0)
    out["triglycerides"] = num(d["HE_TG"]).where(lambda s: s > 0)
    out["hba1c"] = num(d["HE_HbA1c"]).where(lambda s: s > 0)
    out["total_cholesterol"] = num(d["HE_chol"]).where(lambda s: s > 0)
    out["hdl"] = num(d["HE_HDL_st2"]).where(lambda s: s > 0)
    out["ast"] = num(d["HE_ast"]).where(lambda s: s > 0)
    out["alt"] = num(d["HE_alt"]).where(lambda s: s > 0)
    alt_etc = d["HE_alt_etc"].astype(str).str.strip()
    out["alt_below_5_reported"] = (alt_etc.str.startswith("<5") & out["alt"].isna()).astype(int)
    out["creatinine"] = num(d["HE_crea"]).where(lambda s: s > 0)
    out["bun"] = num(d["HE_BUN"]).where(lambda s: s > 0)
    out["exam_weight"] = num(d["wt_itvex"])
    out["strata"] = "KN" + d["kstrata"].astype(str)
    out["psu"] = "KN" + d["psu"].astype(str)
    out["race_ethnicity"] = np.nan
    for k in ["N_EN", "N_PROT", "N_FE", "N_VITC"]:
        out["diet_" + k[2:].lower()] = num(d[k])
    w = out["exam_weight"]
    out["fasting_eligible"] = (out["fasting_hours"] >= 8) & (out["fasting_hours"] < 24) & (w > 0)
    out["fasting_weight"] = w.where(out["fasting_eligible"])
    return out


# --------------------------------------------------------------------------- NHANES
def xpt_zero_fix(d):
    """pandas read_sas(xport)는 SAS XPT의 0을 5.4e-79로 읽는다(IBM 부동소수 변환). 0으로 되돌린다.
    이 값을 0으로 되돌리지 않으면 '== 0' 비교가 모두 실패해 음주(지난 1년 비음주)·출산력(분만 0회)·
    공복 가중치 0이 잘못 처리된다."""
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d.loc[d[c].abs() < 1e-30, c] = 0.0
    return d


def xpt(name):
    path = NH_DIR / f"{name}.xpt"
    d = pd.read_sas(path, format="xport", encoding="latin1")
    d = xpt_zero_fix(d)
    d["SEQN"] = d["SEQN"].astype(int)
    if d["SEQN"].duplicated().any():
        raise ValueError(f"{name}: SEQN 중복")
    return d.set_index("SEQN"), path


def us_income_cuts():
    demo, path = xpt("DEMO_F")
    ref = demo[(demo["RIDAGEYR"] >= 20) & demo["INDFMPIR"].notna() & (demo["WTINT2YR"] > 0)]
    order = ref.sort_values("INDFMPIR")
    cw = order["WTINT2YR"].cumsum() / order["WTINT2YR"].sum()
    cuts = [round(float(order.loc[cw >= q, "INDFMPIR"].iloc[0]), 2) for q in (0.25, 0.5, 0.75)]
    return cuts, len(ref), sha256(path)


def harmonize_nhanes(s, files):
    cyc = NH_CYCLES[s]
    demo, p = xpt(f"DEMO_{s}"); files.append(p)
    tabs = {}
    for name in ["CBC", "BMX", "BPQ", "DIQ", "KIQ_U", "SMQ", "ALQ", "SLQ", "RHQ", "UCPREG", "GLU", "TRIGLY",
                 "GHB", "TCHOL", "HDL", "BIOPRO"] + (["BPXO"] if s == "L" else ["BPX"]) + (
                     ["FASTQX"] if s in ("I", "J", "L") else []):
        tabs[name], p = xpt(f"{name}_{s}"); files.append(p)
    d = demo.copy()
    for name, t in tabs.items():
        t = t.add_prefix(name + ":")
        d = d.join(t, how="left")
    g = lambda col: d[col] if col in d else pd.Series(np.nan, index=d.index)
    out = pd.DataFrame(index=d.index)
    out["country"] = "NHANES"
    out["period"] = cyc
    out["year"] = np.nan
    out["pid"] = "NH" + d.index.astype(str)
    out["age"] = num(d["RIDAGEYR"])
    out["sex"] = valid(d["RIAGENDR"], [1, 2])
    out["mec_examined"] = num(d["RIDSTATR"]) == 2
    out["hb"] = num(g("CBC:LBXHGB")).where(lambda v: v > 0)
    out["mcv"] = num(g("CBC:LBXMCVSI")).where(lambda v: v > 0)
    ridexprg = num(d["RIDEXPRG"])
    urx = num(g("UCPREG:URXPREG"))
    rhd143 = num(g("RHQ:RHD143"))
    reason = num(g("RHQ:RHD042")) if s == "G" else num(g("RHQ:RHD043"))
    # 현재 임신 양성 근거: 검진 시 임신(RIDEXPRG=1), 소변검사 양성, 현재 임신 자기보고.
    # 45세 이상(RIDEXPRG 비공개)은 무월경 사유 '임신' 응답도 양성 근거로 본다.
    positive = (ridexprg == 1) | (urx == 1) | (rhd143 == 1) | ((reason == 1) & (num(d["RIDAGEYR"]) >= 45))
    out["pregnant_positive"] = positive & (out["sex"] == 2)
    out["ridexprg"] = ridexprg
    edu = num(d["DMDEDUC2"]).map({1: 0, 2: 0, 3: 1, 4: 2, 5: 3})
    out["education"] = edu
    pir = num(d["INDFMPIR"])
    c1, c2, c3 = US_INCOME_CUTS
    inc = pd.Series(np.nan, index=d.index)
    inc[pir <= c1] = 1
    inc[(pir > c1) & (pir <= c2)] = 2
    inc[(pir > c2) & (pir < c3)] = 3
    inc[pir >= c3] = 4
    out["income"] = inc
    if s == "L":
        out["marital"] = num(d["DMDMARTZ"]).map({1: 0, 2: 1, 3: 2})
    else:
        out["marital"] = num(d["DMDMARTL"]).map({1: 0, 6: 0, 2: 1, 3: 1, 4: 1, 5: 2})
    out["height"] = num(g("BMX:BMXHT"))
    out["weight"] = num(g("BMX:BMXWT"))
    out["bmi"] = num(g("BMX:BMXBMI"))
    out["waist"] = num(g("BMX:BMXWAIST"))
    if s == "L":
        sy = [g(f"BPXO:BPXOSY{i}") for i in (1, 2, 3)]
        di = [g(f"BPXO:BPXODI{i}") for i in (1, 2, 3)]
    else:
        sy = [g(f"BPX:BPXSY{i}") for i in (1, 2, 3, 4)]
        di = [g(f"BPX:BPXDI{i}") for i in (1, 2, 3, 4)]
    out["sbp"] = mean_valid(pd.concat(sy, axis=1).apply(pd.to_numeric, errors="coerce"))
    # KNHANES와 같은 규칙으로 이완기 0 측정값은 평균에서 제외
    dia = pd.concat(di, axis=1).apply(pd.to_numeric, errors="coerce")
    out["dbp"] = mean_valid(dia.where(dia > 0))
    smq020, smq040 = num(g("SMQ:SMQ020")), num(g("SMQ:SMQ040"))
    smk = pd.Series(np.nan, index=d.index)
    smk[smq020 == 2] = 0
    smk[(smq020 == 1) & (smq040 == 3)] = 1
    smk[(smq020 == 1) & smq040.isin([1, 2])] = 2
    out["smoking"] = smk
    alc = pd.Series(np.nan, index=d.index)
    if s in ("G", "H", "I"):
        q, u = num(g("ALQ:ALQ120Q"), (777, 999)), num(g("ALQ:ALQ120U"), (7, 9))
        days = q * u.map({1: 52, 2: 12, 3: 1})
        days[q == 0] = 0
        alc[days == 0] = 0
        alc[(days > 0) & (days < 12)] = 1
        alc[days >= 12] = 2
        # 평생 12잔 미만(ALQ101=2, ALQ110=2)은 ALQ120Q를 건너뛰므로 '지난 1년 비음주'로 둔다
        a101, a110 = num(g("ALQ:ALQ101")), num(g("ALQ:ALQ110"))
        alc[(a101 == 2) & (a110 == 2) & alc.isna()] = 0
    else:
        a121, a111 = num(g("ALQ:ALQ121"), (77, 99)), num(g("ALQ:ALQ111"))
        alc[a121 == 0] = 0
        alc[a121.isin([8, 9, 10])] = 1
        alc[a121.isin([1, 2, 3, 4, 5, 6, 7])] = 2
        alc[(a111 == 2) & a121.isna()] = 0
    out["alcohol"] = alc
    if s in ("G", "H"):
        out["sleep"] = num(g("SLQ:SLD010H"), (77, 99))
    else:
        out["sleep"] = num(g("SLQ:SLD012"))
    out["hypertension_history"] = num(g("BPQ:BPQ020")).map({1: 1, 2: 0})
    out["diabetes_history"] = num(g("DIQ:DIQ010")).map({1: 1, 2: 0, 3: 0})
    out["dyslipidemia_history"] = num(g("BPQ:BPQ080")).map({1: 1, 2: 0})
    out["kidney_history"] = num(g("KIQ_U:KIQ022")).map({1: 1, 2: 0})
    # 폐경: 최근 12개월 월경 있음 0, 월경 없음 + 사유 폐경(7) + 자궁절제 없음 + 양측 난소절제 아님 1
    r031 = num(g("RHQ:RHQ031"))
    hyst, ovary = num(g("RHQ:RHD280")), num(g("RHQ:RHQ305"))
    meno = pd.Series(np.nan, index=d.index)
    meno[r031 == 1] = 0
    meno[(r031 == 2) & (reason == 7) & (hyst == 2) & (ovary != 1)] = 1
    out["menopause"] = meno
    # 출산 경험: 분만 횟수 양수 1, 0회 또는 임신 경험 없음 0
    r131 = num(g("RHQ:RHQ131"))
    par = pd.Series(np.nan, index=d.index)
    if s == "L":
        n = num(g("RHQ:RHD167"), (77, 99))
        par[n == 0] = 0
        par[n > 0] = 1
    else:
        v, c = num(g("RHQ:RHQ166"), (77, 99)), num(g("RHQ:RHQ169"), (77, 99))
        par[(v == 0) & (c == 0)] = 0
        par[(v > 0) | (c > 0)] = 1
    par[(r131 == 2) & par.isna()] = 0
    out["parity"] = par
    # 공복: GLU·TRIGLY 동일 양의 WTSAF2YR, 공복시간 기준
    wg, wt = num(g("GLU:WTSAF2YR")), num(g("TRIGLY:WTSAF2YR"))
    if s in ("G", "H"):
        hr, mn = num(g("GLU:PHAFSTHR")), num(g("GLU:PHAFSTMN"))
    else:
        hr, mn = num(g("FASTQX:PHAFSTHR")), num(g("FASTQX:PHAFSTMN"))
    fmin = hr * 60 + mn
    lower = 8 * 60 + 30 if s in ("G", "H", "I") else 8 * 60
    out["fasting_hours"] = fmin / 60
    out["fasting_eligible"] = (wg > 0) & (wg == wt) & (fmin >= lower) & (fmin < 24 * 60)
    out["fasting_weight"] = wg.where(out["fasting_eligible"])
    out["fasting_glucose"] = num(g("GLU:LBXGLU"))
    out["triglycerides"] = num(g("TRIGLY:LBXTLG" if s == "L" else "TRIGLY:LBXTR"))
    out["hba1c"] = num(g("GHB:LBXGH"))
    out["total_cholesterol"] = num(g("TCHOL:LBXTC"))
    out["hdl"] = num(g("HDL:LBDHDD"))
    out["ast"] = num(g("BIOPRO:LBXSASSI"))
    out["alt"] = num(g("BIOPRO:LBXSATSI"))
    out["alt_below_5_reported"] = 0
    out["creatinine"] = num(g("BIOPRO:LBXSCR"))
    out["bun"] = num(g("BIOPRO:LBXSBU"))
    out["exam_weight"] = num(g("CBC:WTPH2YR")) if s == "L" else num(d["WTMEC2YR"])
    out["strata"] = f"NH{s}" + num(d["SDMVSTRA"]).astype("Int64").astype(str)
    out["psu"] = out["strata"] + "_" + num(d["SDMVPSU"]).astype("Int64").astype(str)
    out["race_ethnicity"] = num(d["RIDRETH3"])
    for k in ["en", "prot", "fe", "vitc"]:
        out["diet_" + k] = np.nan  # NHANES 24시간 회상 자료는 민감도 분석용(미보유)
    out["kn_dbp_zero_dropped"] = 0
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- 공통 처리
def applicability(df):
    women = df["sex"] == 2
    df["menopause_applicable"] = women.astype(int)
    df["parity_applicable"] = (women & df["age"].between(20, 59)).astype(int)
    df.loc[~women, "menopause"] = np.nan
    df.loc[df["parity_applicable"] == 0, "parity"] = np.nan
    return df


def missing_share(df, cols):
    appl = pd.DataFrame(1, index=df.index, columns=cols)
    if "menopause" in cols:
        appl["menopause"] = df["menopause_applicable"]
    if "parity" in cols:
        appl["parity"] = df["parity_applicable"]
    miss = df[cols].isna() & (appl == 1)
    return miss.sum(axis=1) / appl.sum(axis=1), appl.sum(axis=1)


def outcome(df):
    thr = np.where(df["sex"] == 1, 13.0, 12.0)
    df["anemia"] = (df["hb"] < thr).astype(int)
    df["hb_lt11"] = (df["hb"] < 11.0).astype(int)
    df["microcytic_anemia"] = np.where(df["mcv"].isna(), np.nan, ((df["anemia"] == 1) & (df["mcv"] < 80)).astype(float))
    return df


def assign_folds(df):
    df["outer_fold"] = -1
    df["inner_fold"] = -1
    dev = df.index[df["split"] == "development"]
    y = df.loc[dev, "anemia"].to_numpy()
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(outer.split(np.zeros(len(dev)), y), 1):
        df.loc[dev[te], "outer_fold"] = k
    # inner fold는 외측 폴드별로 다르므로 열을 외측별로 저장
    for k in range(1, 6):
        col = f"inner_fold_o{k}"
        df[col] = -1
        tr = dev[df.loc[dev, "outer_fold"].to_numpy() != k]
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED + k)
        for j, (_, te) in enumerate(inner.split(np.zeros(len(tr)), df.loc[tr, "anemia"]), 1):
            df.loc[tr[te], col] = j
    full = StratifiedKFold(5, shuffle=True, random_state=SEED + 100)
    df["inner_fold_final"] = -1
    for j, (_, te) in enumerate(full.split(np.zeros(len(dev)), y), 1):
        df.loc[dev[te], "inner_fold_final"] = j
    return df.drop(columns="inner_fold")


def main():
    global US_INCOME_CUTS
    OUT.mkdir(exist_ok=True)
    files = []
    cuts, n_ref, demo_f_sha = us_income_cuts()
    US_INCOME_CUTS = cuts
    kn_parts = []
    for y in range(13, 24):
        d, p = load_knhanes_year(y)
        files.append(p)
        kn_parts.append(harmonize_knhanes(d))
    kn = pd.concat(kn_parts, ignore_index=True)
    nh = pd.concat([harmonize_nhanes(s, files) for s in NH_CYCLES], ignore_index=True)
    kn["mec_examined"] = True
    kn["ridexprg"] = np.nan

    flow = []
    def step(df, label, mask):
        for (c, per), g in df.groupby(["country", "period"]):
            flow.append({"country": c, "period": per, "step": label, "n_before": len(g),
                         "n_after": int(mask.loc[g.index].sum())})
        return df[mask]

    frames = []
    for df, min_age in [(kn, 19), (nh, 20)]:
        df = step(df, f"age>={min_age}", df["age"] >= min_age)
        df = step(df, "health examination/MEC", df["mec_examined"].astype(bool))
        df = step(df, "valid Hb and sex", df["hb"].notna() & df["sex"].notna())
        df = step(df, "pregnancy exclusion", ~df["pregnant_positive"].astype(bool))
        if df["country"].iloc[0] == "NHANES":
            # S4: 20-44세 여성은 공개 비임신 확인(RIDEXPRG=2) 필요, 45세 이상은 양성 근거 없음
            ok = (df["sex"] == 1) | (df["age"] >= 45) | (df["ridexprg"] == 2)
            df = step(df, "S4 20-44 women RIDEXPRG=2", ok)
        frames.append(df.copy())
    allp = pd.concat(frames, ignore_index=True)
    allp["pregnancy_status"] = np.select(
        [allp["sex"] == 1, (allp["country"] == "NHANES") & allp["age"].between(45, 59),
         (allp["country"] == "NHANES") & (allp["age"] >= 60)], [0, 2, 3], 1)
    allp = applicability(allp)
    allp["egfr"] = ckd_epi_2021(allp["creatinine"], allp["age"], allp["sex"])
    allp = outcome(allp)
    allp["split"] = np.where(allp["country"] == "NHANES", "external",
                             np.where(allp["year"] <= 2020, "development", "temporal"))
    share_a, den_a = missing_share(allp, TIER_A)
    share_b, den_b = missing_share(allp, TIER_A + TIER_B_ADD)
    allp["missing_share_a"], allp["denominator_a"] = share_a, den_a
    allp["missing_share_b"], allp["denominator_b"] = share_b, den_b
    pre = allp.copy()
    for (c, per), g in allp.groupby(["country", "period"]):
        flow.append({"country": c, "period": per, "step": "Tier A missing<=50%", "n_before": len(g),
                     "n_after": int((g["missing_share_a"] <= 0.5).sum())})
        fa = g["fasting_eligible"].astype(bool) & (g["missing_share_a"] <= 0.5)
        flow.append({"country": c, "period": per, "step": "paired: fasting eligible", "n_before": int((g["missing_share_a"] <= 0.5).sum()),
                     "n_after": int(fa.sum())})
        flow.append({"country": c, "period": per, "step": "paired: Tier B missing<=50%", "n_before": int(fa.sum()),
                     "n_after": int((fa & (g["missing_share_b"] <= 0.5)).sum())})
    tier_a = allp[allp["missing_share_a"] <= 0.5].copy()
    paired = tier_a[tier_a["fasting_eligible"].astype(bool) & (tier_a["missing_share_b"] <= 0.5)].copy()
    if tier_a["pid"].duplicated().any():
        raise ValueError("pid 중복")

    keep_meta = ["pid", "country", "period", "year", "split", "anemia", "hb", "mcv", "hb_lt11", "microcytic_anemia",
                 "pregnancy_status", "menopause_applicable", "parity_applicable", "exam_weight", "fasting_weight",
                 "strata", "psu", "race_ethnicity", "alt_below_5_reported", "fasting_hours", "creatinine",
                 "diet_en", "diet_prot", "diet_fe", "diet_vitc"]
    outputs = {}
    for name, frame, cols in [("tier_a_full", tier_a, TIER_A), ("paired_ab", paired, TIER_A + TIER_B_ADD)]:
        frame = frame[keep_meta + cols].reset_index(drop=True)
        frame = assign_folds(frame)
        path = OUT / f"{name}.csv.gz"
        frame.to_csv(path, index=False, encoding="utf-8")
        outputs[name] = {"rows": len(frame), "sha256": sha256(path)}

    # 집계
    rows = []
    for name, frame in [("tier_a_full", tier_a), ("paired_ab", paired)]:
        for keys, g in [(("survey",), frame.groupby("country"))]:
            pass
        for (c, sp), g in frame.groupby(["country", "split"]):
            rows.append({"sample": name, "country": c, "split": sp, "period": "all", "n": len(g),
                         "anemia_n": int(g["anemia"].sum()), "anemia_pct": 100 * g["anemia"].mean(),
                         "hb_lt11_n": int(g["hb_lt11"].sum()), "microcytic_anemia_n": int(g["microcytic_anemia"].sum())})
        for (c, sp, per), g in frame.groupby(["country", "split", "period"]):
            rows.append({"sample": name, "country": c, "split": sp, "period": per, "n": len(g),
                         "anemia_n": int(g["anemia"].sum()), "anemia_pct": 100 * g["anemia"].mean(),
                         "hb_lt11_n": int(g["hb_lt11"].sum()), "microcytic_anemia_n": int(g["microcytic_anemia"].sum())})
    pd.DataFrame(rows).to_csv(HERE / "cohort_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(flow).to_csv(HERE / "cohort_flow.csv", index=False, encoding="utf-8-sig")
    mrows = []
    for name, frame, cols in [("tier_a_full", tier_a, TIER_A), ("paired_ab", paired, TIER_A + TIER_B_ADD)]:
        for (c, sp, per), g in frame.groupby(["country", "split", "period"]):
            for v in cols:
                appl = g[v + "_applicable"] == 1 if v in ("menopause", "parity") else pd.Series(True, index=g.index)
                mrows.append({"sample": name, "country": c, "split": sp, "period": per, "variable": v,
                              "applicable": int(appl.sum()), "not_applicable": int((~appl).sum()),
                              "missing": int((g[v].isna() & appl).sum()),
                              "missing_pct": 100 * (g[v].isna() & appl).sum() / max(appl.sum(), 1)})
    pd.DataFrame(mrows).to_csv(HERE / "missingness_by_variable.csv", index=False, encoding="utf-8-sig")
    manifest = {"seed": SEED, "us_income_cuts": cuts, "us_income_reference_n": n_ref,
                "us_income_reference": "NHANES 2009-2010 DEMO_F, age>=20, valid INDFMPIR, WTINT2YR>0, weighted quartiles",
                "outputs": outputs, "tier_a": TIER_A, "tier_b_add": TIER_B_ADD, "categorical": CATEGORICAL,
                "raw_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(files))} | {
                    "data/nhanes/DEMO_F.xpt": demo_f_sha},
                "python": sys.version, "pandas": pd.__version__, "numpy": np.__version__}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).query("period == 'all'").to_string(index=False))
    print("US income cuts", cuts, n_ref)


if __name__ == "__main__":
    main()
