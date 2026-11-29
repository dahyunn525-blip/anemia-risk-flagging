"""빈혈 중증도별 검출과 검사 효율 비교의 95% CI (사후 분석).

동결 모델 예측(selected), 기준선 모델 예측(baseline), 측정 헤모글로빈(hb)을 그대로 쓴다. 모델은 다시 적합하지 않는다.
1) 중증도: WHO 비임신 성인 기준. 경증 = 빈혈이면서 Hb ≥11.0 g/dL, 중등도 = 8.0-10.9, 중증 = <8.0.
   개발 자료에서 정한 80% 민감도 임계값에서 중증도별 민감도(Wilson 95% CI), 미검출자의 Hb 분포,
   저위험군(임계값 미만)에 남은 중등도 이상 빈혈 수, 성별·연령별 중등도 이상 미검출 비율,
   외부검증은 10겹 교차검증 로지스틱 재보정 후도 함께.
2) 검사 효율: 같은 검사 비율에서 검출 수 차이, 검증 자료에서 80% 민감도를 얻는 데 필요한 검사 수 차이.
   참여자 단위 짝지은 부트스트랩 1000회(재표본마다 임계값을 다시 정함).

실행: python -c "import review7_severity as r; r.main()"
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.proportion import proportion_confint

import evaluate as ev
import review4_posthoc as r4
import manuscript_outputs2 as mo2

OUT = ev.RES / "review7"
ARMS = {"full_a": "Tier A", "paired_b": "Tier B"}
B = 1000


def severity(df):
    hb = df["hb"].to_numpy(float)
    y = df["anemia"].to_numpy(int)
    s = np.full(len(y), "None", dtype=object)
    s[(y == 1) & (hb >= 11.0)] = "Mild"
    s[(y == 1) & (hb >= 8.0) & (hb < 11.0)] = "Moderate"
    s[(y == 1) & (hb < 8.0)] = "Severe"
    return s


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = proportion_confint(k, n, method="wilson")
    return k / n, lo, hi


def severity_rows(arm, split, df, p, t, label):
    sev = severity(df)
    hb = df["hb"].to_numpy(float)
    flag = p >= t
    n = len(df)
    rows = []
    for g in ("Mild", "Moderate", "Severe", "Moderate or severe", "All anemia"):
        m = {"Moderate or severe": np.isin(sev, ["Moderate", "Severe"]), "All anemia": sev != "None"}.get(g, sev == g)
        k = int((m & flag).sum())
        est, lo, hi = wilson(k, int(m.sum()))
        fn = m & ~flag
        rows.append({"arm": arm, "split": split, "predictions": label, "severity": g, "n_cases": int(m.sum()),
                     "detected": k, "sensitivity": est, "sensitivity_ci_low": lo, "sensitivity_ci_high": hi,
                     "missed": int(fn.sum()), "missed_per_1000": 1000 * fn.sum() / n,
                     "missed_hb_median": float(np.median(hb[fn])) if fn.any() else np.nan,
                     "missed_hb_q1": float(np.quantile(hb[fn], 0.25)) if fn.any() else np.nan,
                     "missed_hb_q3": float(np.quantile(hb[fn], 0.75)) if fn.any() else np.nan,
                     "flagged_pct": 100 * flag.mean()})
    return rows


def group_rows(arm, split, df, p, t, label):
    """성별·연령별 중등도 이상 빈혈의 미검출 비율."""
    sev = severity(df)
    ms = np.isin(sev, ["Moderate", "Severe"])
    flag = p >= t
    age, sex = df["age"].to_numpy(float), df["sex"].to_numpy()
    meno = df["menopause"].to_numpy(float)
    groups = {"Men": sex == 1, "Premenopausal women": (sex == 2) & (meno == 0),
              "Postmenopausal women": (sex == 2) & (meno == 1), "Age <40 years": age < 40,
              "Age 40-64 years": (age >= 40) & (age < 65), "Age ≥65 years": age >= 65}
    rows = []
    for g, m in groups.items():
        cases = ms & m
        k = int((cases & ~flag).sum())
        est, lo, hi = wilson(k, int(cases.sum()))
        rows.append({"arm": arm, "split": split, "predictions": label, "group": g, "n": int(m.sum()),
                     "moderate_severe_cases": int(cases.sum()), "moderate_severe_missed": k,
                     "missed_pct": est, "missed_pct_ci_low": lo, "missed_pct_ci_high": hi,
                     "flagged_pct": 100 * flag[m].mean()})
    return rows


# ----------------------------------------------------------------------------- 검사 효율
def _eff(y, p, ref_frac):
    """같은 검사 비율에서 검출 수(1000명당), 80% 민감도에 필요한 검사 수(1000명당)."""
    n = len(y)
    tq = np.quantile(p, 1 - ref_frac)
    det = 1000 * np.sum((p >= tq) & (y == 1)) / n
    ps = np.sort(p[y == 1])[::-1]
    t80 = ps[int(np.ceil(0.8 * len(ps))) - 1]
    tests = 1000 * np.mean(p >= t80)
    return det, tests


def _eff_stat(y, pm, pb, t_model, i):
    y, pm, pb = y[i], pm[i], pb[i]
    frac = np.mean(pm >= t_model)
    dm, tm = _eff(y, pm, frac)
    db, tb = _eff(y, pb, frac)
    return {"tested_per_1000": 1000 * frac, "detected_model": dm, "detected_ref": db, "detected_gain": dm - db,
            "tests80_model": tm, "tests80_ref": tb, "tests80_saved": tb - tm}


def _eff_chunk(y, pm, pb, t, seeds):
    out = []
    for s in seeds:
        i = np.random.default_rng(s).integers(0, len(y), len(y))
        out.append(_eff_stat(y, pm, pb, t, i))
    return out


def efficiency_ci():
    rows = []
    k = 0
    for split in ("temporal", "external"):
        _, a, ta, _ = r4.load_split("full_a", split)
        _, b, tb, _ = r4.load_split("paired_b", split)
        pa, ia = ev.load("paired_a", split)
        pa = pa.set_index("pid").loc[b["pid"]]
        sets = [("Tier A sample", "Tier A", "Baseline", a["anemia"].to_numpy(int), a["selected"].to_numpy(float),
                 a["baseline"].to_numpy(float), ta["sensitivity_80"]),
                ("Tier B (fasting) sample", "Tier B", "Baseline", b["anemia"].to_numpy(int),
                 b["selected"].to_numpy(float), b["baseline"].to_numpy(float), tb["sensitivity_80"]),
                ("Tier B (fasting) sample", "Tier B", "Tier A", b["anemia"].to_numpy(int),
                 b["selected"].to_numpy(float), pa["selected"].to_numpy(float), tb["sensitivity_80"])]
        for sample, model, ref, y, pm, pb, t in sets:
            k += 1
            est = _eff_stat(y, pm, pb, t, np.arange(len(y)))
            seeds = [(ev.SEED + 9700 + k) * 100003 + j for j in range(B)]
            res = Parallel(n_jobs=r4.JOBS, backend="loky")(
                delayed(_eff_chunk)(y, pm, pb, t, list(c)) for c in np.array_split(seeds, r4.JOBS))
            sm = r4.summarize_reps(est, [x for c in res for x in c])
            rows.append({"split": split, "sample": sample, "model": model, "reference": ref, "n": len(y),
                         "events": int(y.sum()), **sm})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "efficiency_ci.csv", index=False, encoding="utf-8-sig")
    return t


def treated_nhanes():
    """NHANES MCQ053(최근 3개월 빈혈 치료 여부)로 이미 치료 중인 참여자를 뺀 성능. KNHANES에는 해당 문항이 없다."""
    import glob
    from sklearn.metrics import roc_auc_score
    mcq = []
    for f in sorted(glob.glob(str(ev.ROOT / "data" / "nhanes" / "MCQ_*.xpt"))):
        d = pd.read_sas(f, format="xport")
        mcq.append(pd.DataFrame({"pid": "NH" + d["SEQN"].round().astype(int).astype(str),
                                 "treated": d["MCQ053"].round()}))
    mcq = pd.concat(mcq).drop_duplicates("pid").set_index("pid")["treated"]
    rows = []
    for arm in ARMS:
        _, df, thr, _ = r4.load_split(arm, "external")
        t = thr["sensitivity_80"]
        tr = mcq.reindex(df["pid"]).to_numpy()
        y, p = df["anemia"].to_numpy(int), df["selected"].to_numpy(float)
        recal = mo2.updating_predictions(df)[1]["logistic"]
        sev = severity(df)
        for lab, m in (("All participants", np.ones(len(y), bool)),
                       ("Excluding anemia treatment in past 3 months", tr != 1)):
            yy, pp, rr = y[m], p[m], recal[m]
            k = int(((pp >= t) & (yy == 1)).sum())
            se, lo, hi = wilson(k, int(yy.sum()))
            ms = np.isin(sev[m], ["Moderate", "Severe"])
            km = int(((pp >= t) & ms).sum())
            sm_, slo, shi = wilson(km, int(ms.sum()))
            rows.append({"arm": arm, "population": lab, "n": int(m.sum()), "events": int(yy.sum()),
                         "treated_n": int(np.sum(tr == 1)), "treated_among_anemia": int(np.sum((tr == 1) & (y == 1))),
                         "treated_unknown": int(np.sum(~np.isin(tr, [1, 2]))),
                         "auroc": roc_auc_score(yy, pp), "oe_ratio": yy.mean() / pp.mean(),
                         "flagged_pct": 100 * np.mean(pp >= t), "sensitivity": se, "sensitivity_ci_low": lo,
                         "sensitivity_ci_high": hi, "sensitivity_moderate_severe": sm_,
                         "sensitivity_moderate_severe_ci_low": slo, "sensitivity_moderate_severe_ci_high": shi,
                         "recalibrated_sensitivity": np.mean(rr[yy == 1] >= t)})
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "treated_nhanes.csv", index=False, encoding="utf-8-sig")
    print(o.round(3).to_string())
    return o


def main():
    OUT.mkdir(exist_ok=True)
    treated_nhanes()
    sev, grp = [], []
    for arm in ARMS:
        for split in ("temporal", "external"):
            _, df, thr, _ = r4.load_split(arm, split)
            t = thr["sensitivity_80"]
            preds = {"Original": df["selected"].to_numpy(float)}
            if split == "external":
                preds["Recalibrated"] = mo2.updating_predictions(df)[1]["logistic"]
            for lab, p in preds.items():
                sev += severity_rows(arm, split, df, p, t, lab)
                grp += group_rows(arm, split, df, p, t, lab)
    s, g = pd.DataFrame(sev), pd.DataFrame(grp)
    s.to_csv(OUT / "severity_sensitivity.csv", index=False, encoding="utf-8-sig")
    g.to_csv(OUT / "severity_missed_by_group.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(s[["arm", "split", "predictions", "severity", "n_cases", "sensitivity", "sensitivity_ci_low",
             "sensitivity_ci_high", "missed", "missed_per_1000", "missed_hb_median", "missed_hb_q1",
             "missed_hb_q3"]].round(3).to_string())
    print(g[["arm", "split", "predictions", "group", "moderate_severe_cases", "moderate_severe_missed",
             "missed_pct", "flagged_pct"]].round(3).to_string())
    e = efficiency_ci()
    cols = [c for c in e.columns if c.split("_ci")[0] in ("tested_per_1000", "detected_model", "detected_ref",
                                                          "detected_gain", "tests80_model", "tests80_ref",
                                                          "tests80_saved")]
    print(e[["split", "sample", "model", "reference"] + cols].round(1).to_string())


if __name__ == "__main__":
    main()


def mice_stability():
    """체인별 예측 안정성과 반복 횟수 민감도(10회 대 20회). 새 대상자 대치는 결과값을 입력받지 않는다."""
    import joblib
    from sklearn.metrics import roc_auc_score
    import pipeline as pl
    import mice_engine as me
    import sensitivity as se
    rows = []
    for name in ARMS:
        arm = pl.Arm(name)
        mods = joblib.load(arm.run / "models_selected.joblib")
        mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
        for split in ("temporal", "external"):
            df = se.holdout(arm, split)
            y = df["anemia"].to_numpy(int)
            xs = np.load(r4.wdir(arm) / f"imputed_{split}.npy")
            per = np.array([r4.predict_all([mods[c]], xs[c:c + 1]) for c in range(len(mods))])
            avg = per.mean(axis=0)
            au = [roc_auc_score(y, p) for p in per]
            oe = [y.mean() / p.mean() for p in per]
            x, appl = arm.matrix(df)
            mice.sweeps = 20
            xs20 = np.asarray(mice.transform(x, me.pid_keys(df["pid"]), appl), float)
            mice.sweeps = 10
            p20 = r4.predict_all(mods, xs20)
            rows.append({"arm": name, "split": split, "n": len(y), "chains": len(mods),
                         "auroc_averaged": roc_auc_score(y, avg), "auroc_chain_min": min(au), "auroc_chain_max": max(au),
                         "oe_chain_min": min(oe), "oe_chain_max": max(oe),
                         "between_chain_sd_median": float(np.median(per.std(axis=0))),
                         "between_chain_sd_p95": float(np.quantile(per.std(axis=0), 0.95)),
                         "auroc_20_iterations": roc_auc_score(y, p20),
                         "max_abs_diff_20_vs_10": float(np.abs(p20 - avg).max()),
                         "median_abs_diff_20_vs_10": float(np.median(np.abs(p20 - avg)))})
            print(rows[-1], flush=True)
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "mice_stability.csv", index=False, encoding="utf-8-sig")
    return o


def mice_reclassification():
    """반복 20회 대치 시 개인 예측 변화와 선별 판정·위험군 재분류 비율(개발 임계값 기준)."""
    import joblib
    import pipeline as pl
    import mice_engine as me
    import sensitivity as se
    import review5_posthoc as r5
    rows = []
    for name in ARMS:
        arm = pl.Arm(name)
        mods = joblib.load(arm.run / "models_selected.joblib")
        mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
        lo, hi = r5.risk_cuts(name)
        for split in ("temporal", "external"):
            _, df, thr, _ = r4.load_split(name, split)
            t = thr["sensitivity_80"]
            p10 = df["selected"].to_numpy(float)
            hd = se.holdout(arm, split)
            assert (hd["pid"].to_numpy() == df["pid"].to_numpy()).all()
            x, appl = arm.matrix(hd)
            anymiss = np.isnan(x).any(axis=1)
            mice.sweeps = 20
            xs20 = np.asarray(mice.transform(x, me.pid_keys(hd["pid"]), appl), float)
            mice.sweeps = 10
            p20 = r4.predict_all(mods, xs20)
            d = np.abs(p20 - p10)
            rows.append({"arm": name, "split": split, "n": len(d), "pct_any_missing": 100 * anymiss.mean(),
                         "abs_change_median_missing": float(np.median(d[anymiss])),
                         "abs_change_p95_missing": float(np.quantile(d[anymiss], 0.95)),
                         "abs_change_max": float(d.max()), "pct_change_gt_0.05": 100 * np.mean(d > 0.05),
                         "pct_screen_status_changed": 100 * np.mean((p10 >= t) != (p20 >= t)),
                         "pct_risk_category_changed": 100 * np.mean(np.digitize(p10, [lo, hi]) != np.digitize(p20, [lo, hi]))})
            print(rows[-1], flush=True)
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "mice_reclassification.csv", index=False, encoding="utf-8-sig")
    return o


def own_baseline_check():
    """기준선 모델을 자기 변수(나이·성별·폐경)만으로 대치한 버전으로 DCA·검사 효율 비교를 다시 계산."""
    import joblib
    import pipeline as pl
    import mice_engine as me
    import review5_posthoc as r5
    rows = []
    k = 0
    for name in ARMS:
        arm = pl.Arm(name)
        folder = r4.wdir(arm) / f"r9_baseline_{name}_mice"
        train = np.load(folder / "train.npy", mmap_mode="r")
        mods = r4.fit_all(r4.lr_maker(r4.BASE_FEATURES), train, arm.y)
        mice = joblib.load(folder / "mice.joblib")
        for split in ("temporal", "external"):
            _, df, thr, _ = r4.load_split(name, split)
            x, appl = r5.sub_matrix(df, r4.BASE_FEATURES)
            pb_own = r4.predict_all(mods, mice.transform(x, me.pid_keys(df["pid"]), appl))
            y, pm = df["anemia"].to_numpy(int), df["selected"].to_numpy(float)
            t = thr["sensitivity_80"]
            for lab, pb in (("Baseline, full-set imputation", df["baseline"].to_numpy(float)),
                            ("Baseline, own imputation", pb_own)):
                k += 1
                ps = {"model": pm, "baseline": pb}
                est = r4._dca_stat(y, ps, [0.05, 0.10], np.arange(len(y)))
                est |= {f"eff_{a}": b for a, b in _eff_stat(y, pm, pb, t, np.arange(len(y))).items()}
                seeds = [(ev.SEED + 9900 + k) * 100003 + j for j in range(B)]

                def chunk(sd):
                    out = []
                    for s in sd:
                        i = np.random.default_rng(s).integers(0, len(y), len(y))
                        r = r4._dca_stat(y, ps, [0.05, 0.10], i)
                        r |= {f"eff_{a}": b for a, b in _eff_stat(y, pm, pb, t, i).items()}
                        out.append(r)
                    return out
                res = Parallel(n_jobs=r4.JOBS, backend="loky")(delayed(chunk)(list(c)) for c in np.array_split(seeds, r4.JOBS))
                sm = r4.summarize_reps(est, [x_ for c in res for x_ in c])
                row = {"arm": name, "split": split, "baseline": lab}
                for key in ("model_diff_base_0.05", "model_diff_base_0.1", "eff_detected_gain", "eff_tests80_saved"):
                    row[key], row[key + "_ci_low"], row[key + "_ci_high"] = sm[key], sm[key + "_ci_low"], sm[key + "_ci_high"]
                rows.append(row)
                print(row, flush=True)
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "own_baseline_check.csv", index=False, encoding="utf-8-sig")
    return o
