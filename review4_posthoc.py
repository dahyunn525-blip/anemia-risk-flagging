"""사후(post hoc) 추가분석.

원칙: 모두 사후 분석. 동결 모델이 주 결과. 재적합 모델·변수·임계값은 개발 자료에서만 정한다. 실행한 분석은 모두 보고.

동결 모델 평가(재적합 없음)
  prep  동결 MICE로 대치한 검증 자료 저장, 기준선 모형(나이 RCS+성별+폐경) 적합, 개발 OOF 임계값
  e1    개발 분포 범위(1·99, 5·95 백분위, 최소·최대) 밖 비율, 범위 안/밖·BMI·허리둘레 층별 성능, 1-99 절단 후 기울기
  e2    하위군 임계값 성능(동결·기준선 모형)
  e3    설계 가중 성능(KNHANES 2021-2023, NHANES 2011-2018, NHANES 2021-2023 분리, Rao-Wu 설계 bootstrap),
        가중 재보정(PSU 단위 교차검증)
  e5    결정곡선 1-30%: 모두 검사·기준선 모형과 순이득 차이 CI, 1,000명당 검사·발견·놓침·줄인 검사 수
  e7    표 2 지표 CI(ICI 포함), 회차 메타분석 tau2·예측구간, 사후 표본크기 계산(Riley 기준)
재적합 민감도 분석(개발 자료에서 적합, 임계값은 개발 5겹 OOF)
  s1    성별 상호작용(성별 x 나이·SBP·DBP·BMI·허리둘레 RCS, Tier B는 검사변수 포함), 보조: 성별 층화 모형
  s2    HbA1c 제외 Tier B(보조: HbA1c와 공복혈당 제외)
  s3    흡연 보정 빈혈(WHO 2024: 현재 흡연자 하루 개비 <10 또는 미상 0.3, 10-19 0.5, 20 이상 0.6 g/dL 차감)
  s4    폐경 코딩: (a) 수술적 무월경을 폐경 후로 입력해 동결 모델 평가, (b) 두 조사 공통 '월경 없음(자연·수술)'로 재적합
결과: results/review4/ (집계표만). 개인 단위 중간 산출물은 runs/<arm>/review4/ (외부 반출 금지).
"""
import argparse
import copy
import json

import joblib
import numpy as np
import pandas as pd
import pyreadstat
from joblib import Parallel, delayed
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import evaluate as ev
import mice_engine as me
import models as md
import pipeline as pl
import sensitivity as se

OUT = ev.RES / "review4"
B = 1000
JOBS = 12
BASE_FEATURES = ["age", "sex", "menopause"]
DCA_T = np.round(np.arange(0.01, 0.301, 0.01), 2)
ROOT = ev.ROOT
CONT = lambda arm: [v for v in arm.features if v not in pl.MAN["categorical"]]


def wdir(arm):
    d = arm.run / "review4"
    d.mkdir(exist_ok=True)
    return d


# ============================================================================ 빠른 지표
def _logit_fit(X, y, w, offset=None, beta=None):
    beta = np.zeros(X.shape[1]) if beta is None else np.array(beta, float)
    off = 0.0 if offset is None else offset

    def ll(b):
        eta = X @ b + off
        return np.sum(w * (y * eta - np.logaddexp(0, eta)))
    cur = ll(beta)
    for _ in range(200):
        mu = expit(X @ beta + off)
        g = X.T @ (w * (y - mu))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        for _ in range(40):  # 단계 반감(우도 감소 방지)
            new = ll(beta + step)
            if new >= cur - 1e-12:
                break
            step = step / 2
        beta = beta + step
        cur = new
        if np.abs(step).max() < 1e-10:
            break
    return beta


def calib(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    lp = logit(np.clip(p, 1e-7, 1 - 1e-7))
    one = np.ones((len(y), 1))
    citl = _logit_fit(one, y, w, lp)[0]
    a, b = _logit_fit(np.column_stack([one, lp]), y, w, beta=[0.0, 1.0])
    return citl, b, a


def ici(y, p, w=None):
    from statsmodels.nonparametric.smoothers_lowess import lowess
    w = np.ones(len(y)) if w is None else w
    fit = lowess(y, p, frac=0.75, it=0, delta=0.005 * (p.max() - p.min()), return_sorted=False)
    return float(np.sum(np.abs(np.clip(fit, 0, 1) - p) * w) / w.sum())


def ici_weighted(y, p, w):
    """설계 가중 ICI: 가중 로지스틱 보정곡선(logit 예측확률의 4절점 RCS)과 예측의 절대차를 가중 평균.
    (lowess는 가중치를 받지 않아 비가중 곡선이 되므로 가중 분석에는 쓰지 않는다.)"""
    lp = logit(np.clip(p, 1e-7, 1 - 1e-7))
    knots = np.quantile(lp, [0.05, 0.35, 0.65, 0.95])
    X = np.column_stack([np.ones(len(y))] + md.rcs_basis(lp, knots))
    b = _logit_fit(X, y, w / w.mean(), beta=np.r_[0.0, 1.0, np.zeros(X.shape[1] - 2)])
    return float(np.sum(w * np.abs(expit(X @ b) - p)) / w.sum())


def cls(y, p, t, w=None):
    w = np.ones(len(y)) if w is None else w
    f = p >= t
    W = w.sum()
    tp, fp = np.sum(w * (f & (y == 1))), np.sum(w * (f & (y == 0)))
    fn, tn = np.sum(w * (~f & (y == 1))), np.sum(w * (~f & (y == 0)))
    return {"flagged_pct": 100 * (tp + fp) / W, "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan, "ppv": tp / (tp + fp) if tp + fp else np.nan,
            "npv": tn / (tn + fn) if tn + fn else np.nan, "missed_per_1000": 1000 * fn / W,
            "detected_per_1000": 1000 * tp / W}


def perf(y, p, w=None, thr=None, with_ici=True):
    w1 = np.ones(len(y)) if w is None else w
    prev = np.sum(w1 * y) / w1.sum()
    brier = np.sum(w1 * (y - p) ** 2) / w1.sum()
    out = {"auroc": roc_auc_score(y, p, sample_weight=w), "observed_prevalence": prev,
           "mean_predicted": np.sum(w1 * p) / w1.sum(), "brier": brier,
           "scaled_brier": 1 - brier / (prev * (1 - prev))}
    out["oe_ratio"] = prev / out["mean_predicted"]
    out["calibration_intercept"], out["calibration_slope"], _ = calib(y, p, w1)
    if with_ici:
        out["ici"] = ici(y, p) if w is None else ici_weighted(y, p, w1)
    if thr is not None:
        out |= cls(y, p, thr, w1)
    return out


def summarize_reps(est, reps):
    row = {}
    for k, v in est.items():
        r = np.array([x.get(k, np.nan) for x in reps], float)
        r = r[np.isfinite(r)]
        row[k] = v
        row[k + "_ci_low"], row[k + "_ci_high"] = (np.percentile(r, [2.5, 97.5]) if len(r) else (np.nan, np.nan))
    return row


def _boot_chunk(fn, n, seeds):
    out = []
    for s in seeds:
        i = np.random.default_rng(s).integers(0, n, n)
        try:
            out.append(fn(i))
        except Exception:
            continue
    return out


def boot(fn, n, seed, b=B, jobs=1):
    seeds = [seed * 100003 + k for k in range(b)]
    if jobs == 1:
        return _boot_chunk(fn, n, seeds)
    parts = np.array_split(seeds, jobs)
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(_boot_chunk)(fn, n, list(p)) for p in parts)
    return [r for part in res for r in part]


def egfr(df):
    female = df["sex"].to_numpy() == 2
    kappa, alpha = np.where(female, 0.7, 0.9), np.where(female, -0.241, -0.302)
    r = df["creatinine"].to_numpy(float) / kappa
    return 142 * np.minimum(r, 1) ** alpha * np.maximum(r, 1) ** -1.2 * 0.9938 ** df["age"].to_numpy(float) \
        * np.where(female, 1.012, 1)


def model_info(arm):
    return json.loads((arm.run / "model.json").read_text(encoding="utf-8"))


# ============================================================================ prep
def oof_predict(make, train, y, fold, cols=None, idx=None, jobs=JOBS):
    """같은 개발 대치자료에서 outer_fold 5겹 OOF(대치는 개발 전체에서 한 번 한 것이므로 근사)."""
    n_imp = train.shape[0]
    sel = np.arange(len(y)) if idx is None else idx
    yy, ff = y[sel], fold[sel]
    take = (lambda a: a) if cols is None else (lambda a: a[:, cols])

    tasks, keys = [], []
    for m in range(n_imp):
        x = take(np.asarray(train[m])[sel])
        for f in range(1, 6):
            tr, te = ff != f, ff == f
            tasks.append(delayed(_fit_predict)(make, x[tr], yy[tr], x[te]))
            keys.append(f)
    res = Parallel(n_jobs=jobs, backend="loky")(tasks)
    oof = np.zeros(len(yy))
    for f in range(1, 6):
        oof[ff == f] = np.mean([p for g, p in zip(keys, res) if g == f], axis=0)
    return oof


def _fit_predict(make, xtr, ytr, xte):
    return make(xtr, ytr).predict(xte)


def fit_all(make, train, y, cols=None, idx=None, jobs=JOBS):
    sel = np.arange(len(y)) if idx is None else idx
    take = (lambda a: a) if cols is None else (lambda a: a[:, cols])
    return Parallel(n_jobs=jobs, backend="loky")(
        delayed(make)(take(np.asarray(train[m])[sel]), y[sel]) for m in range(train.shape[0]))


def predict_all(mods, xs, cols=None):
    take = (lambda a: a) if cols is None else (lambda a: a[:, cols])
    return np.mean([mod.predict(take(x)) for mod, x in zip(mods, xs)], axis=0)


def lr_maker(features):
    def make(x, y):
        return se.fit_lr(features, x, y)
    return make


def prep():
    rows = []
    for name in ("full_a", "paired_b"):
        arm = pl.Arm(name)
        d = wdir(arm)
        mods = joblib.load(arm.run / "models_selected.joblib")
        mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
        train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
        cols = [arm.features.index(v) for v in BASE_FEATURES]
        fold = arm.dev["outer_fold"].to_numpy()
        bmods = fit_all(lr_maker(BASE_FEATURES), train, arm.y, cols)
        boof = oof_predict(lr_maker(BASE_FEATURES), train, arm.y, fold, cols)
        bthr = pl.fixed_thresholds(arm.y, boof)
        joblib.dump(bmods, d / "baseline_models.joblib", compress=3)
        (d / "baseline_thresholds.json").write_text(json.dumps(bthr, indent=1), encoding="utf-8")
        for split in ("temporal", "external"):
            df = se.holdout(arm, split)
            x, appl = arm.matrix(df)
            xs = np.asarray(mice.transform(x, me.pid_keys(df["pid"]), appl), float)
            np.save(d / f"imputed_{split}.npy", xs)
            p = predict_all(mods, xs)
            diff = float(np.abs(p - df["selected"].to_numpy(float)).max())
            pb = predict_all(bmods, xs, cols)
            pd.DataFrame({"pid": df["pid"], "baseline": pb}).to_csv(d / f"baseline_{split}.csv", index=False)
            rows.append({"arm": name, "split": split, "n": len(df), "frozen_reproduction_max_abs_diff": diff,
                         **{f"baseline_threshold_{k}": v for k, v in bthr.items()}})
        pl.log(arm.run, "review4 prep: holdout imputations and baseline model saved")
    pd.DataFrame(rows).to_csv(OUT / "prep_check.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string())


def load_split(name, split):
    """동결 예측(selected), 기준선 예측(baseline), 원자료 메타를 합친 검증 자료."""
    arm = pl.Arm(name)
    df, info = ev.load(name, split)
    b = pd.read_csv(wdir(arm) / f"baseline_{split}.csv")
    assert (b["pid"].to_numpy() == df["pid"].to_numpy()).all()
    df["baseline"] = b["baseline"].to_numpy()
    bthr = json.loads((wdir(arm) / "baseline_thresholds.json").read_text(encoding="utf-8"))
    return arm, df, info["thresholds"], bthr


# ============================================================================ E1
def e1():
    sup_rows, perf_rows, win_rows = [], [], []
    for name in ("full_a", "paired_b"):
        arm = pl.Arm(name)
        cont = CONT(arm)
        dev = arm.dev
        q = {v: dev[v].dropna().quantile([0.01, 0.05, 0.95, 0.99]).to_numpy() for v in cont}
        rng_ = {v: (dev[v].min(), dev[v].max()) for v in cont}
        mods = joblib.load(arm.run / "models_selected.joblib")
        for s, split in enumerate(("temporal", "external")):
            _, df, thr, _ = load_split(name, split)
            y = df["anemia"].to_numpy(int)
            outside = np.zeros(len(df), bool)
            for v in cont:
                x = df[v].to_numpy(float)
                obs = ~np.isnan(x)
                p1, p5, p95, p99 = q[v]
                o1 = obs & ((x < p1) | (x > p99))
                outside |= o1
                sup_rows.append({"arm": name, "split": split, "variable": v, "dev_n_observed": int(dev[v].notna().sum()),
                                 "dev_p1": p1, "dev_p5": p5, "dev_p95": p95, "dev_p99": p99,
                                 "dev_min": rng_[v][0], "dev_max": rng_[v][1], "n_observed": int(obs.sum()),
                                 "pct_below_p1": 100 * np.mean(x[obs] < p1), "pct_above_p99": 100 * np.mean(x[obs] > p99),
                                 "pct_outside_p1_p99": 100 * o1.sum() / obs.sum(),
                                 "pct_outside_p5_p95": 100 * np.mean((x[obs] < p5) | (x[obs] > p95)),
                                 "pct_outside_min_max": 100 * np.mean((x[obs] < rng_[v][0]) | (x[obs] > rng_[v][1])),
                                 "validation_median": np.nanmedian(x), "dev_median": dev[v].median()})
            sup_rows.append({"arm": name, "split": split, "variable": "any continuous predictor",
                             "pct_outside_p1_p99": 100 * outside.mean(), "n_observed": len(df)})
            # 층별 성능
            bmi = df["bmi"].to_numpy(float)
            groups = {"All": np.ones(len(df), bool), "All continuous predictors within development P1-P99": ~outside,
                      ">=1 continuous predictor outside development P1-P99": outside,
                      "BMI <18.5": bmi < 18.5, "BMI 18.5-24.9": (bmi >= 18.5) & (bmi < 25),
                      "BMI 25.0-29.9": (bmi >= 25) & (bmi < 30), "BMI >=30": bmi >= 30}
            for sex, lab in ((1, "men"), (2, "women")):
                cut = dev.loc[dev["sex"] == sex, "waist"].dropna().quantile([0.25, 0.5, 0.75]).to_numpy()
                w_ = df["waist"].to_numpy(float)
                m = df["sex"].to_numpy() == sex
                edges = [-np.inf, *cut, np.inf]
                for k in range(4):
                    groups[f"Waist Q{k + 1} ({lab}, development quartiles)"] = m & (w_ >= edges[k]) & (w_ < edges[k + 1])
            p = df["selected"].to_numpy(float)
            for g, msk in groups.items():
                yy, pp = y[msk], p[msk]
                row = {"arm": name, "split": split, "group": g, "n": int(msk.sum()), "events": int(yy.sum())}
                if yy.sum() >= 10 and (1 - yy).sum() >= 10:
                    est = perf(yy, pp, thr=thr["sensitivity_80"])
                    reps = boot(lambda i: perf(yy[i], pp[i], thr=thr["sensitivity_80"], with_ici=False), len(yy),
                                ev.SEED + 4100 + s, jobs=JOBS)
                    row |= summarize_reps(est, reps)
                row["imprecise"] = bool(yy.sum() < 100 or (1 - yy).sum() < 100)
                perf_rows.append(row)
            # 개발 1-99 백분위 절단
            xs = np.load(wdir(arm) / f"imputed_{split}.npy")
            xw = xs.copy()
            changed = np.zeros(len(df), bool)
            for v in cont:
                j = arm.features.index(v)
                p1, _, _, p99 = q[v]
                changed |= ((xs[:, :, j] < p1) | (xs[:, :, j] > p99)).any(axis=0)
                xw[:, :, j] = np.clip(xs[:, :, j], p1, p99)
            p0 = predict_all(mods, xs)
            pw = predict_all(mods, xw)
            assert np.abs(p0 - p).max() < 1e-8

            def pair(i):
                a, b = perf(y[i], p0[i], with_ici=False), perf(y[i], pw[i], with_ici=False)
                return {"slope_diff": b["calibration_slope"] - a["calibration_slope"], "auroc_diff": b["auroc"] - a["auroc"],
                        "oe_diff": b["oe_ratio"] - a["oe_ratio"]}
            reps = boot(pair, len(y), ev.SEED + 4200 + s, jobs=JOBS)
            a, b = perf(y, p0), perf(y, pw)
            row = {"arm": name, "split": split, "n": len(y), "pct_inputs_changed": 100 * changed.mean()}
            for k in ("auroc", "oe_ratio", "calibration_intercept", "calibration_slope", "ici", "brier"):
                row[f"original_{k}"], row[f"winsorized_{k}"] = a[k], b[k]
            row |= summarize_reps({"slope_diff": b["calibration_slope"] - a["calibration_slope"],
                                   "auroc_diff": b["auroc"] - a["auroc"], "oe_diff": b["oe_ratio"] - a["oe_ratio"]}, reps)
            row["slope_increase_ge_0.10"] = bool(row["slope_diff"] >= 0.10)
            win_rows.append(row)
        pl.log(arm.run, "review4 E1 support and winsorization done")
    pd.DataFrame(sup_rows).to_csv(OUT / "e1_support.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(perf_rows).to_csv(OUT / "e1_range_strata_performance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(win_rows).to_csv(OUT / "e1_winsorization.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(win_rows).T.to_string())


# ============================================================================ E2
RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black",
        6: "Non-Hispanic Asian", 7: "Other or multiracial"}


def subgroup_masks(df):
    sex, age = df["sex"].to_numpy(), df["age"].to_numpy(float)
    meno = df["menopause"].to_numpy(float)
    ag = {"19/20-39 y": age < 40, "40-64 y": (age >= 40) & (age < 65), ">=65 y": age >= 65}
    g = {("Overall", "All"): np.ones(len(df), bool), ("Sex", "Men"): sex == 1, ("Sex", "Women"): sex == 2,
         ("Menopausal status (observed)", "Premenopausal women"): (sex == 2) & (meno == 0),
         ("Menopausal status (observed)", "Postmenopausal women"): (sex == 2) & (meno == 1),
         ("Menopausal status (observed)", "Women, status missing"): (sex == 2) & np.isnan(meno)}
    for k, m in ag.items():
        g[("Age", k)] = m
    for s, lab in ((1, "Men"), (2, "Women")):
        for k, m in ag.items():
            g[("Sex by age", f"{lab}, {k}")] = (sex == s) & m
    e = egfr(df)
    g[("eGFR", "<60")] = e < 60
    g[("eGFR", ">=60")] = e >= 60
    dm = df["diabetes_history"].to_numpy(float)
    g[("Diagnosed diabetes", "Yes")] = dm == 1
    g[("Diagnosed diabetes", "No")] = dm == 0
    if df["country"].iloc[0] == "NHANES":
        r = df["race_ethnicity"].to_numpy(float)
        for code, lab in RACE.items():
            g[("Race and ethnicity", lab)] = r == code
    return g


def _e2_task(key, y, p, pb, t, tb, seed):
    out = {"subgroup": key[0], "level": key[1], "n": len(y), "events": int(y.sum()), "nonevents": int((1 - y).sum())}
    out["imprecise"] = bool(y.sum() < 100 or (1 - y).sum() < 100)
    if y.sum() < 10 or (1 - y).sum() < 10:
        return out
    pick = ("auroc", "oe_ratio", "calibration_intercept", "calibration_slope", "flagged_pct", "sensitivity",
            "specificity", "ppv", "npv", "missed_per_1000", "detected_per_1000")

    def stat(i):
        a = perf(y[i], p[i], thr=t, with_ici=False)
        b = perf(y[i], pb[i], thr=tb, with_ici=False)
        r = {f"frozen_{k}": a[k] for k in pick} | {f"baseline_{k}": b[k] for k in pick}
        r["auroc_gain_vs_baseline"] = a["auroc"] - b["auroc"]
        return r
    est = stat(np.arange(len(y)))
    reps = boot(stat, len(y), seed)
    return out | summarize_reps(est, reps)


def e2():
    rows = []
    for name in ("full_a", "paired_b"):
        for s, split in enumerate(("temporal", "external")):
            arm, df, thr, bthr = load_split(name, split)
            y = df["anemia"].to_numpy(int)
            p, pb = df["selected"].to_numpy(float), df["baseline"].to_numpy(float)
            g = subgroup_masks(df)
            res = Parallel(n_jobs=JOBS, backend="loky")(
                delayed(_e2_task)(k, y[m], p[m], pb[m], thr["sensitivity_80"], bthr["sensitivity_80"],
                                  ev.SEED + 5000 + 100 * s + i) for i, (k, m) in enumerate(g.items()))
            for r in res:
                rows.append({"arm": name, "split": split, "frozen_threshold": thr["sensitivity_80"],
                             "baseline_threshold": bthr["sensitivity_80"], **r})
            pl.log(arm.run, f"review4 E2 subgroups {split} done")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "e2_subgroup_threshold_performance.csv", index=False, encoding="utf-8-sig")
    print(t[["arm", "split", "subgroup", "level", "n", "events", "frozen_auroc", "baseline_auroc", "frozen_sensitivity",
             "frozen_specificity", "frozen_missed_per_1000"]].round(3).to_string())


# ============================================================================ E3
def design_reps(design, psu, fn, jobs=JOBS, chunk=50):
    """Rao-Wu 복제 가중치 배수를 만들어 fn(factor)를 병렬 계산."""
    facs = list(design.replicate_factors(psu))
    parts = [facs[i:i + chunk] for i in range(0, len(facs), chunk)]
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(lambda ps: [fn(f) for f in ps])(p) for p in parts)
    return [r for part in res for r in part]


def weighted_scopes(name, struct):
    out = []
    for split in ("temporal", "external"):
        arm, df, thr, bthr = load_split(name, split)
        if split == "temporal":
            out.append(("KNHANES 2021-2023", df.reset_index(drop=True), ev.weight_column(name, df),
                        struct["KN_temporal"], thr, bthr))
        else:
            pre = (df["period"] != "2021-2023").to_numpy()
            out.append(("NHANES 2011-2018", df[pre].reset_index(drop=True), ev.weight_column(name, df)[pre],
                        struct["NH_2011-2018"], thr, bthr))
            col = "fasting_weight" if name.startswith("paired") else "exam_weight"
            out.append(("NHANES 2021-2023", df[~pre].reset_index(drop=True), df.loc[~pre, col].to_numpy(float),
                        struct["NH_2021-2023"], thr, bthr))
    return out


def recal_cv(y, p, w, groups, weighted, k=10):
    lp = logit(np.clip(p, 1e-7, 1 - 1e-7))
    X = np.column_stack([np.ones(len(y)), lp])
    out = np.zeros(len(y))
    for tr, te in GroupKFold(min(k, len(np.unique(groups)))).split(X, y, groups):
        ww = w[tr] / w[tr].mean() if weighted else np.ones(len(tr))
        b = _logit_fit(X[tr], y[tr], ww, beta=[0.0, 1.0])
        out[te] = expit(X[te] @ b)
    full_w = w / w.mean() if weighted else np.ones(len(y))
    return out, _logit_fit(X, y, full_w, beta=[0.0, 1.0])


def e3():
    ev.B = B
    struct = ev.design_structure()
    rows, dca_rows, risk_rows, recal_rows = [], [], [], []
    risk_cut = json.loads((ev.RES / "risk_levels" / "thresholds.json").read_text(encoding="utf-8"))
    for name in ("full_a", "paired_b"):
        hi = risk_cut[f"{name}/selected"]["intermediate_high_specificity_90"]
        for k, (scope, df, w, st, thr, bthr) in enumerate(weighted_scopes(name, struct)):
            y = df["anemia"].to_numpy(int)
            p, pb = df["selected"].to_numpy(float), df["baseline"].to_numpy(float)
            psu = df["psu"].to_numpy()
            design = ev.Design(st, ev.SEED + 6000 + k)
            t80 = thr["sensitivity_80"]

            def stat(f):
                ww = w * f
                if ww[y == 1].sum() == 0:
                    return {}
                a = perf(y, p, ww, thr=t80)
                b = perf(y, pb, ww, thr=bthr["sensitivity_80"], with_ici=False)
                r = {f"frozen_{m}": v for m, v in a.items()} | {f"baseline_{m}": v for m, v in b.items()}
                for m, v in cls(y, p, hi, ww).items():
                    r[f"frozen_spec90thr_{m}"] = v
                lev = np.digitize(p, [t80, hi])
                for L, lab in enumerate(("low", "intermediate", "high")):
                    m_ = lev == L
                    r[f"risk_{lab}_pct_population"] = 100 * ww[m_].sum() / ww.sum()
                    r[f"risk_{lab}_observed_risk"] = 100 * np.sum(ww[m_] * y[m_]) / ww[m_].sum()
                W = ww.sum()
                prev = np.sum(ww * y) / W
                for t in DCA_T:
                    nb = ev.net_benefit(y, p, t, ww)
                    nbb = ev.net_benefit(y, pb, t, ww)
                    nba = prev - (1 - prev) * t / (1 - t)
                    r[f"nb_{t}"], r[f"nbdiff_all_{t}"], r[f"nbdiff_base_{t}"] = nb, nb - nba, nb - nbb
                    r[f"nb_base_{t}"], r[f"nb_all_{t}"] = nbb, nba
                return r
            est = stat(np.ones(len(y)))
            reps = design_reps(design, psu, stat)
            sm = summarize_reps(est, reps)
            base = {"arm": name, "scope": scope, "n": len(y), "events": int(y.sum()), "design_replicates": len(reps)}
            rows.append(base | {m: v for m, v in sm.items() if m.startswith(("frozen_", "baseline_"))})
            risk_rows.append(base | {m: v for m, v in sm.items() if m.startswith("risk_")})
            for t in DCA_T:
                dca_rows.append(base | {"threshold": t} | {
                    f"{lab}{suf}": sm[f"{key}_{t}{suf}"] for lab, key in
                    (("nb_model", "nb"), ("nb_baseline", "nb_base"), ("nb_test_all", "nb_all"),
                     ("nb_diff_vs_test_all", "nbdiff_all"), ("nb_diff_vs_baseline", "nbdiff_base"))
                    for suf in ("", "_ci_low", "_ci_high")})
            # 가중 재보정(PSU 단위 10겹 교차검증), NHANES만
            if scope.startswith("NHANES"):
                p_unw, coef_unw = recal_cv(y, p, w, psu, weighted=False)
                p_w, coef_w = recal_cv(y, p, w, psu, weighted=True)
                for lab, pp, coef in (("As is", p, (np.nan, np.nan)), ("Unweighted logistic recalibration", p_unw, coef_unw),
                                      ("Weighted logistic recalibration", p_w, coef_w)):
                    def st2(f, pp=pp):
                        return perf(y, pp, w * f)
                    e = st2(np.ones(len(y)))
                    rr = design_reps(ev.Design(st, ev.SEED + 6100 + k), psu, st2)
                    recal_rows.append(base | {"method": lab, "full_sample_intercept": coef[0],
                                              "full_sample_slope": coef[1]} | summarize_reps(e, rr))
            pl.log(pl.RUNS / name, f"review4 E3 weighted {scope} done")
    pd.DataFrame(rows).to_csv(OUT / "e3_weighted_performance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(risk_rows).to_csv(OUT / "e3_weighted_risk_levels.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dca_rows).to_csv(OUT / "e3_weighted_dca.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(recal_rows).to_csv(OUT / "e3_weighted_recalibration.csv", index=False, encoding="utf-8-sig")
    t = pd.DataFrame(rows)
    print(t[["arm", "scope", "n", "frozen_auroc", "frozen_oe_ratio", "frozen_oe_ratio_ci_low", "frozen_oe_ratio_ci_high",
             "frozen_calibration_slope", "frozen_ici", "frozen_sensitivity", "frozen_specificity"]].round(3).to_string())
    print(pd.DataFrame(recal_rows)[["arm", "scope", "method", "oe_ratio", "calibration_slope", "ici",
                                    "full_sample_intercept", "full_sample_slope"]].round(3).to_string())


# ============================================================================ E5
def _dca_stat(y, ps, t_list, i):
    y = y[i]
    n = len(y)
    prev = y.mean()
    r = {}
    for t in t_list:
        nba = prev - (1 - prev) * t / (1 - t)
        r[f"all_{t}"] = nba
        for lab, p in ps.items():
            pp = p[i]
            f = pp >= t
            tp, fp = np.sum(f & (y == 1)), np.sum(f & (y == 0))
            nb = tp / n - fp / n * t / (1 - t)
            r[f"{lab}_nb_{t}"] = nb
            r[f"{lab}_tested_{t}"] = 1000 * f.mean()
            r[f"{lab}_detected_{t}"] = 1000 * tp / n
            r[f"{lab}_missed_{t}"] = 1000 * (y.sum() - tp) / n
            r[f"{lab}_tests_avoided_{t}"] = 1000 - 1000 * f.mean()
            r[f"{lab}_net_tests_avoided_{t}"] = 1000 * (nb - nba) * (1 - t) / t
            r[f"{lab}_diff_all_{t}"] = nb - nba
        for lab in ps:
            if lab != "baseline":
                r[f"{lab}_diff_base_{t}"] = r[f"{lab}_nb_{t}"] - r[f"baseline_nb_{t}"]
        if "tier_b" in ps and "tier_a" in ps:
            r[f"b_minus_a_{t}"] = r[f"tier_b_nb_{t}"] - r[f"tier_a_nb_{t}"]
    return r


def _dca_chunk(y, ps, seeds):
    out = []
    for s in seeds:
        i = np.random.default_rng(s).integers(0, len(y), len(y))
        out.append(_dca_stat(y, ps, DCA_T, i))
    return out


def e5():
    import manuscript_outputs2 as mo2
    rows = []
    sets = []
    for split in ("temporal", "external"):
        _, a, _, _ = load_split("full_a", split)
        sets.append(("Tier A, full sample", split, a["anemia"].to_numpy(int),
                     {"tier_a": a["selected"].to_numpy(float), "baseline": a["baseline"].to_numpy(float)}))
        _, pb, _, _ = load_split("paired_b", split)
        pa, _ = ev.load("paired_a", split)
        pa = pa.set_index("pid").loc[pb["pid"]]
        ps = {"tier_a": pa["selected"].to_numpy(float), "tier_b": pb["selected"].to_numpy(float),
              "baseline": pb["baseline"].to_numpy(float)}
        sets.append(("Tier A and Tier B, fasting sample", split, pb["anemia"].to_numpy(int), ps))
        if split == "external":
            for lab, d in (("Tier A, full sample, after logistic recalibration", a),):
                yy, up = mo2.updating_predictions(d)
                ub = mo2.updating_predictions(d.assign(selected=d["baseline"]))[1]
                sets.append((lab, split, yy, {"tier_a": up["logistic"], "baseline": ub["logistic"]}))
            yy, upb = mo2.updating_predictions(pb)
            upa = mo2.updating_predictions(pb.assign(selected=pa["selected"].to_numpy(float)))[1]
            ubb = mo2.updating_predictions(pb.assign(selected=pb["baseline"]))[1]
            sets.append(("Tier A and Tier B, fasting sample, after logistic recalibration", split, yy,
                         {"tier_a": upa["logistic"], "tier_b": upb["logistic"], "baseline": ubb["logistic"]}))
    for k, (sample, split, y, ps) in enumerate(sets):
        est = _dca_stat(y, ps, DCA_T, np.arange(len(y)))
        seeds = [(ev.SEED + 7000 + k) * 100003 + j for j in range(B)]
        res = Parallel(n_jobs=JOBS, backend="loky")(delayed(_dca_chunk)(y, ps, list(c)) for c in np.array_split(seeds, JOBS))
        reps = [r for c in res for r in c]
        sm = summarize_reps(est, reps)
        for t in DCA_T:
            for lab in ps:
                row = {"sample": sample, "split": split, "n": len(y), "prevalence": y.mean(), "model": lab, "threshold": t}
                for key in ("nb", "tested", "detected", "missed", "tests_avoided", "net_tests_avoided", "diff_all", "diff_base"):
                    nm = f"{lab}_{key}_{t}"
                    if nm in sm:
                        row[key] = sm[nm]
                        row[key + "_ci_low"], row[key + "_ci_high"] = sm[nm + "_ci_low"], sm[nm + "_ci_high"]
                row["nb_test_all"] = sm[f"all_{t}"]
                if lab == "tier_b" and f"b_minus_a_{t}" in sm:
                    row["b_minus_a"], row["b_minus_a_ci_low"], row["b_minus_a_ci_high"] = (
                        sm[f"b_minus_a_{t}"], sm[f"b_minus_a_{t}_ci_low"], sm[f"b_minus_a_{t}_ci_high"])
                if lab != "baseline":
                    row["benefit_vs_both"] = bool(row["diff_all_ci_low"] > 0 and row["diff_base_ci_low"] > 0)
                rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "e5_dca.csv", index=False, encoding="utf-8-sig")
    summ = []
    for (sample, split, model), g in t[t["model"] != "baseline"].groupby(["sample", "split", "model"], sort=False):
        ok = g.loc[g["benefit_vs_both"], "threshold"]
        ok_all = g.loc[g["diff_all_ci_low"] > 0, "threshold"]
        summ.append({"sample": sample, "split": split, "model": model,
                     "thresholds_benefit_vs_both": f"{ok.min():.2f}-{ok.max():.2f} ({len(ok)} of {len(g)})" if len(ok) else "none",
                     "thresholds_benefit_vs_test_all": f"{ok_all.min():.2f}-{ok_all.max():.2f} ({len(ok_all)})" if len(ok_all) else "none"})
    pd.DataFrame(summ).to_csv(OUT / "e5_dca_summary.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summ).to_string())


# ============================================================================ E7
def riley_development(y, p, n_param, shrink=0.9, delta=0.05, margin=0.05):
    n, phi = len(y), y.mean()
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll0 = n * (phi * np.log(phi) + (1 - phi) * np.log(1 - phi))
    r2cs = 1 - np.exp(-2 * (ll - ll0) / n)
    max_r2 = 1 - np.exp(2 * ll0 / n)
    c1 = n_param / ((shrink - 1) * np.log(1 - r2cs / shrink))
    s2 = r2cs / (r2cs + delta * max_r2)
    c2 = n_param / ((s2 - 1) * np.log(1 - r2cs - delta * max_r2))
    c3 = (1.96 / margin) ** 2 * phi * (1 - phi)
    req = max(c1, c2, c3)
    return {"n": n, "events": int(y.sum()), "prevalence": phi, "parameters": n_param, "r2_cox_snell_oof": r2cs,
            "max_r2_cox_snell": max_r2, "criterion1_shrinkage_0.9": c1, "criterion2_optimism_0.05": c2,
            "criterion3_intercept_margin_0.05": c3, "required_n": req, "required_events": req * phi,
            "events_per_parameter_available": y.sum() / n_param, "events_per_parameter_required": req * phi / n_param}


def riley_validation(y, p, oe_width=0.2, slope_width=0.2, c_width=0.1):
    n, phi = len(y), y.mean()
    z = stats.norm.ppf(0.975)
    se_oe = (np.log(1 + oe_width / 2) - np.log(1 - oe_width / 2)) / (2 * z)
    n_oe = (1 - phi) / (phi * se_oe ** 2)
    lp = logit(np.clip(p, 1e-7, 1 - 1e-7))
    mu = expit(lp)
    X = np.column_stack([np.ones(n), lp])
    info = (X * (mu * (1 - mu))[:, None]).T @ X / n
    v_slope = np.linalg.inv(info)[1, 1]
    n_slope = v_slope / (slope_width / (2 * z)) ** 2
    c = roc_auc_score(y, p)

    def se_c(N):
        return np.sqrt(c * (1 - c) * (1 + (N / 2 - 1) * (1 - c) / (2 - c) + (N / 2 - 1) * c / (1 + c)) / (N ** 2 * phi * (1 - phi)))
    N = 100.0
    while se_c(N) > c_width / (2 * z):
        N *= 1.01
    return {"n": n, "events": int(y.sum()), "prevalence": phi, "auroc": c, "required_n_oe_ci_width_0.2": n_oe,
            "required_n_slope_ci_width_0.2": n_slope, "required_n_c_ci_width_0.1": N,
            "achieved_se_ln_oe": np.sqrt((1 - phi) / (n * phi)), "achieved_se_slope_model_based": np.sqrt(v_slope / n),
            "achieved_se_c_newcombe": se_c(n)}


def e7():
    rows, meta_rows, dev_rows, val_rows = [], [], [], []
    for name in ("full_a", "paired_b"):
        arm = pl.Arm(name)
        for s, split in enumerate(("temporal", "external")):
            _, df, thr, _ = load_split(name, split)
            y, p = df["anemia"].to_numpy(int), df["selected"].to_numpy(float)
            t80 = thr["sensitivity_80"]
            est = perf(y, p, thr=t80)
            reps = boot(lambda i: perf(y[i], p[i], thr=t80), len(y), ev.SEED + 8000 + s, jobs=JOBS)
            rows.append({"arm": name, "split": split, "n": len(y), "events": int(y.sum())} | summarize_reps(est, reps))
            val_rows.append({"arm": name, "split": split} | riley_validation(y, p))
        js = json.loads((ev.RES / f"validation_{name}.json").read_text(encoding="utf-8"))["external/random_effects_meta"]
        for k, v in js.items():
            meta_rows.append({"arm": name, "measure": k, **{kk: (vv if not isinstance(vv, list) else None) for kk, vv in v.items()},
                              "ci_low": v["ci95"][0], "ci_high": v["ci95"][1],
                              "pi_low": v["prediction_interval"][0], "pi_high": v["prediction_interval"][1]})
        oof = pd.read_csv(arm.run / "development_oof_selected.csv")
        yy = arm.dev.set_index("pid").loc[oof["pid"], "anemia"].to_numpy(int)
        mods = joblib.load(arm.run / "models_selected.joblib")
        n_param = mods[0]._matrix(np.asarray(np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")[0][:50])).shape[1] - 1  # 성별·폐경 3범주 재모수화 후 선형독립 모수 수(본문 44·71)
        dev_rows.append({"arm": name} | riley_development(yy, np.clip(oof["oof_selected"].to_numpy(float), 1e-7, 1 - 1e-7),
                                                          n_param))
    pd.DataFrame(rows).to_csv(OUT / "e7_performance_ci.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(meta_rows).to_csv(OUT / "e7_cycle_meta.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dev_rows).to_csv(OUT / "e7_sample_size_development.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(val_rows).to_csv(OUT / "e7_sample_size_validation.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows)[["arm", "split", "brier", "brier_ci_low", "brier_ci_high", "ici", "ici_ci_low", "ici_ci_high",
                              "calibration_intercept", "ppv", "ppv_ci_low", "npv"]].round(4).to_string())
    print(pd.DataFrame(meta_rows).round(4).to_string())
    print(pd.DataFrame(dev_rows).T.to_string())
    print(pd.DataFrame(val_rows).T.to_string())


# ============================================================================ 재적합 공통
class InteractionModel(md.Model):
    """주 모형 규격 + 여성 지시변수 x 지정 연속변수의 RCS 기저(같은 절점)."""

    def __init__(self, features, inter):
        super().__init__("lr", {}, features, pl.MAN["categorical"], pl.STRUCT, 0)
        self.inter = [features.index(v) for v in inter]
        self.j_sex = features.index("sex")

    def _matrix(self, x):
        base = super()._matrix(x)
        female = (np.round(x[:, self.j_sex]) == 2).astype(float)
        extra = [female * b for j in self.inter for b in md.rcs_basis(x[:, j], self.knots[j])]
        return np.column_stack([base] + extra)


def inter_maker(features, inter):
    def make(x, y):
        m = InteractionModel(features, inter)
        m.est = None
        m.fit(x, y)
        assert m.converged, "interaction model not converged"
        return m
    return make


class SexStratified:
    def __init__(self, features):
        self.features = features
        self.j_sex = features.index("sex")
        self.cols = {1: [j for j, v in enumerate(features) if v not in ("sex", "menopause", "parity")],
                     2: [j for j, v in enumerate(features) if v != "sex"]}
        self.feat = {s: [features[j] for j in c] for s, c in self.cols.items()}

    def fit(self, x, y):
        sex = np.round(x[:, self.j_sex])
        self.mods = {s: se.fit_lr(self.feat[s], x[sex == s][:, c], y[sex == s]) for s, c in self.cols.items()}
        return self

    def predict(self, x):
        sex = np.round(x[:, self.j_sex])
        out = np.zeros(len(x))
        for s, c in self.cols.items():
            m = sex == s
            if m.any():
                out[m] = self.mods[s].predict(x[m][:, c])
        return out


def strat_maker(features):
    return lambda x, y: SexStratified(features).fit(x, y)


def compare(y, p_new, p_ref, t_new, t_ref, seed):
    """재적합 모형 vs 동결 모형(같은 대상자): 지표, 짝지은 bootstrap ΔAUROC CI, DeLong."""
    r = se.summarize(y, p_new, p_ref, None, seed)
    cn, cr = cls(y, p_new, t_new), cls(y, p_ref, t_ref)
    r |= {f"sens_{k}_at_own_threshold": v for k, v in cn.items()} | {f"main_{k}_at_own_threshold": v for k, v in cr.items()}
    r["sens_threshold"], r["main_threshold"] = t_new, t_ref
    return r


def subgroup_compare(analysis, name, split, df, y, p_new, p_ref, t_new, t_ref, seed, groups):
    rows = []
    for i, (lab, m) in enumerate(groups.items()):
        if y[m].sum() < 10 or (1 - y[m]).sum() < 10:
            continue
        rows.append({"analysis": analysis, "arm": name, "split": split, "group": lab,
                     **compare(y[m], p_new[m], p_ref[m], t_new, t_ref, seed + i),
                     "imprecise": bool(y[m].sum() < 100 or (1 - y[m]).sum() < 100)})
    return rows


def key_groups(df):
    g = subgroup_masks(df)
    keep = {"All": g[("Overall", "All")], "Men": g[("Sex", "Men")], "Women": g[("Sex", "Women")],
            "Premenopausal women": g[("Menopausal status (observed)", "Premenopausal women")],
            "Postmenopausal women": g[("Menopausal status (observed)", "Postmenopausal women")],
            "eGFR <60": g[("eGFR", "<60")], "Diagnosed diabetes": g[("Diagnosed diabetes", "Yes")]}
    for (a, b), m in g.items():
        if a == "Race and ethnicity":
            keep[b] = m
    return keep


# ============================================================================ S1, S2
def refit_eval(analysis, name, make, cols=None, seed=0):
    arm = pl.Arm(name)
    train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
    mods = fit_all(make, train, arm.y, cols)
    oof = oof_predict(make, train, arm.y, arm.dev["outer_fold"].to_numpy(), cols)
    t_new = pl.fixed_thresholds(arm.y, oof)["sensitivity_80"]
    dev_auc = roc_auc_score(arm.y, oof)
    joblib.dump(mods, wdir(arm) / f"{analysis.split()[0].lower()}_models.joblib", compress=3)
    rows = []
    for s, split in enumerate(("temporal", "external")):
        _, df, thr, _ = load_split(name, split)
        xs = np.load(wdir(arm) / f"imputed_{split}.npy")
        p_new = predict_all(mods, xs, cols)
        y = df["anemia"].to_numpy(int)
        p_ref = df["selected"].to_numpy(float)
        rr = subgroup_compare(analysis, name, split, df, y, p_new, p_ref, t_new, thr["sensitivity_80"],
                              ev.SEED + seed + 100 * s, key_groups(df))
        for r in rr:
            r["development_oof_auroc"] = dev_auc
        rows += rr
    pl.log(arm.run, f"review4 {analysis} done")
    return rows


def s1():
    rows = []
    for name in ("full_a", "paired_b"):
        arm = pl.Arm(name)
        inter = ["age", "sbp", "dbp", "bmi", "waist"] + (pl.MAN["tier_b_add"] if name == "paired_b" else [])
        rows += refit_eval("S1 sex interaction", name, inter_maker(arm.features, inter), seed=9000)
        rows += refit_eval("S1b sex-stratified", name, strat_maker(arm.features), seed=9100)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "s1_sex_interaction.csv", index=False, encoding="utf-8-sig")
    print(t[["analysis", "arm", "split", "group", "n", "events", "sens_auroc", "main_auroc", "auroc_diff",
             "auroc_diff_ci_low", "auroc_diff_ci_high", "sens_oe_ratio", "main_oe_ratio", "sens_calibration_slope",
             "main_calibration_slope"]].round(3).to_string())


def s2():
    rows = []
    arm = pl.Arm("paired_b")
    for drop, lab in ((["hba1c"], "S2 without HbA1c"), (["hba1c", "fasting_glucose"], "S2b without HbA1c and glucose")):
        feats = [v for v in arm.features if v not in drop]
        cols = [arm.features.index(v) for v in feats]
        rows += refit_eval(lab, "paired_b", lr_maker(feats), cols, seed=9200 + 50 * len(drop))
    # 비교 참고: 같은 공복 표본의 동결 Tier A
    for s, split in enumerate(("temporal", "external")):
        _, df, thr, _ = load_split("paired_b", split)
        pa, ia = ev.load("paired_a", split)
        pa = pa.set_index("pid").loc[df["pid"]]
        y = df["anemia"].to_numpy(int)
        rows += subgroup_compare("Reference: frozen Tier A vs frozen Tier B", "paired_b", split, df, y,
                                 pa["selected"].to_numpy(float), df["selected"].to_numpy(float),
                                 ia["thresholds"]["sensitivity_80"], thr["sensitivity_80"], ev.SEED + 9300 + s,
                                 key_groups(df))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "s2_tier_b_without_hba1c.csv", index=False, encoding="utf-8-sig")
    print(t[["analysis", "split", "group", "n", "events", "sens_auroc", "main_auroc", "auroc_diff", "auroc_diff_ci_low",
             "auroc_diff_ci_high", "sens_oe_ratio", "main_oe_ratio"]].round(3).to_string())


# ============================================================================ 원자료 추가 변수(S3·S4)
def raw_extra():
    path = pl.RUNS / "full_a" / "review4" / "raw_extra.csv"
    path.parent.mkdir(exist_ok=True)
    if path.is_file():
        return pd.read_csv(path)
    parts = []
    for y in range(13, 24):
        f = ROOT / "data" / "knhanes" / f"HN{y:02d}_ALL(SAS)" / f"hn{y:02d}_all.sas7bdat"
        _, meta = pyreadstat.read_sas7bdat(f, metadataonly=True)
        low = {c.lower(): c for c in meta.column_names}
        want = [c for c in ("id", "BS3_1", "BS3_2", "LW_ms", "LW_mp") if c.lower() in low]
        d, _ = pyreadstat.read_sas7bdat(f, usecols=[low[c.lower()] for c in want])
        d.columns = [next(c for c in want if c.lower() == x.lower()) for x in d.columns]
        if "LW_mp" not in d:
            d["LW_mp"] = np.nan
        parts.append(pd.DataFrame({"pid": "KN" + d["id"].astype(str), "year": 2000 + y,
                                   "cpd": pd.to_numeric(d["BS3_2"], errors="coerce").where(lambda v: v < 888),
                                   "lw_ms": pd.to_numeric(d["LW_ms"], errors="coerce"),
                                   "lw_mp": pd.to_numeric(d["LW_mp"], errors="coerce")}))
    for s in "GHIJL":
        smq = pd.read_sas(ROOT / "data" / "nhanes" / f"SMQ_{s}.xpt", format="xport", encoding="latin1")
        rhq = pd.read_sas(ROOT / "data" / "nhanes" / f"RHQ_{s}.xpt", format="xport", encoding="latin1")
        demo = pd.read_sas(ROOT / "data" / "nhanes" / f"DEMO_{s}.xpt", format="xport", encoding="latin1")[["SEQN"]]
        d = demo.merge(smq[["SEQN", "SMD650"]], on="SEQN", how="left")
        rc = "RHD042" if s == "G" else "RHD043"
        d = d.merge(rhq[["SEQN", "RHQ031", rc, "RHD280", "RHQ305"]].rename(columns={rc: "reason"}), on="SEQN", how="left")
        parts.append(pd.DataFrame({"pid": "NH" + d["SEQN"].astype(int).astype(str),
                                   "cpd": d["SMD650"].where(lambda v: v < 777),
                                   "rhq031": d["RHQ031"], "reason": d["reason"], "hyst": d["RHD280"],
                                   "ovary": d["RHQ305"]}))
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(path, index=False)
    return out


def smoking_adjustment(df, raw):
    """WHO 2024: 현재 흡연자만 차감. 개비 수 미상·<10 0.3, 10-19 0.5, >=20 0.6 g/dL(정확히 20개비는 0.6)."""
    cpd = raw.set_index("pid").reindex(df["pid"])["cpd"].to_numpy(float)
    cur = df["smoking"].to_numpy(float) == 2
    adj = np.where(cur, np.select([np.isnan(cpd), cpd < 10, cpd < 20], [0.3, 0.3, 0.5], 0.6), 0.0)
    thr = np.where(df["sex"].to_numpy() == 1, 13.0, 12.0)
    anemia_adj = ((df["hb"].to_numpy(float) - adj) < thr).astype(int)
    return anemia_adj, adj, ~np.isnan(df["smoking"].to_numpy(float)), cur & np.isnan(cpd)


def menopause_recode(df, raw, mode):
    """mode 'a': 기존 정의 유지 + 수술적 무월경(자궁절제·양측 난소절제·사유 자궁절제, 인공폐경)을 폐경 후(1)로.
    mode 'b': 두 조사 공통 '월경 없음(자연·수술)'. 임신·수유·기타·모름은 결측."""
    r = raw.set_index("pid").reindex(df["pid"])
    women = df["sex"].to_numpy() == 2
    cur = df["menopause"].to_numpy(float).copy()
    kn = df["country"].to_numpy() == "KNHANES"
    lw_ms, lw_mp = r["lw_ms"].to_numpy(float), r["lw_mp"].to_numpy(float)
    yr = df["year"].to_numpy(float)
    y13 = yr == 2013
    kn_surg = kn & (((~y13) & (lw_ms == 6)) | (y13 & (lw_ms == 3) & (lw_mp == 4)))
    kn_nat = kn & (((~y13) & (lw_ms == 5)) | (y13 & (lw_ms == 3) & (lw_mp == 3)))
    kn_mens = kn & (lw_ms == 2)
    r031, reason = r["rhq031"].to_numpy(float), r["reason"].to_numpy(float)
    hyst, ovary = r["hyst"].to_numpy(float), r["ovary"].to_numpy(float)
    nh = ~kn
    nh_amen = nh & (r031 == 2) & ~np.isin(reason, [1, 2])
    nh_surg = nh_amen & ((reason == 3) | (hyst == 1) | (ovary == 1))
    nh_nat = nh_amen & (reason == 7)
    nh_mens = nh & (r031 == 1)
    if mode == "a":
        new = cur.copy()
        new[women & np.isnan(cur) & (kn_surg | nh_surg)] = 1
    else:
        new = np.full(len(df), np.nan)
        new[women & (kn_mens | nh_mens)] = 0
        new[women & (kn_nat | kn_surg | nh_nat | nh_surg)] = 1
    new[~women] = np.nan
    return new


def with_menopause(df, values):
    d = df.copy()
    d["menopause"] = values
    return d


# ============================================================================ S3
def s3():
    raw = raw_extra()
    rows = []
    for name in ("full_a", "paired_b"):
        arm = pl.Arm(name)
        dev_adj, dev_d, dev_known, dev_unk = smoking_adjustment(arm.dev, raw)
        # (a) 동결 모델 평가: 흡연 상태 결측 제외
        refs = {}
        for s, split in enumerate(("temporal", "external")):
            _, df, thr, _ = load_split(name, split)
            ya, d_, known, unk = smoking_adjustment(df, raw)
            y0 = df["anemia"].to_numpy(int)
            p = df["selected"].to_numpy(float)
            k = known
            r = {"analysis": "S3a frozen model, smoking-adjusted outcome", "arm": name, "split": split,
                 "n": int(k.sum()), "excluded_missing_smoking": int((~k).sum()),
                 "current_smokers_unknown_cpd": int(unk[k].sum()), "adjusted_pct": 100 * np.mean(d_[k] > 0),
                 "prevalence_original": y0[k].mean(), "prevalence_adjusted": ya[k].mean(),
                 "reclassified_to_anemia": int(((ya == 1) & (y0 == 0))[k].sum())}
            for lab, yy in (("original", y0[k]), ("adjusted", ya[k])):
                est = perf(yy, p[k], thr=thr["sensitivity_80"])
                reps = boot(lambda i, yy=yy: perf(yy[i], p[k][i], thr=thr["sensitivity_80"], with_ici=False),
                            int(k.sum()), ev.SEED + 9400 + s, jobs=JOBS)
                r |= {f"{lab}_{m}": v for m, v in summarize_reps(est, reps).items()}
            rows.append(r)
            refs[split] = (df, ya, known, thr)
        # (b) 재적합: 흡연 상태 결측 제외, 보정 빈혈로 MICE·LR 재적합
        idx = np.flatnonzero(dev_known)
        a2 = copy.copy(arm)
        a2.y = dev_adj.astype(int)
        folder = wdir(arm) / "s3_mice"
        pl.build_cache(a2, folder, idx, {}, pl.seed_for(name, "review4", "s3", "mice"), JOBS, keep_mice=True)
        train = np.load(folder / "train.npy")
        y_tr = a2.y[idx]
        make = lr_maker(arm.features)
        mods = fit_all(make, train, y_tr)
        oof = oof_predict(make, train, y_tr, arm.dev["outer_fold"].to_numpy()[idx])
        t_new = pl.fixed_thresholds(y_tr, oof)["sensitivity_80"]
        mice = joblib.load(folder / "mice.joblib")
        for s, split in enumerate(("temporal", "external")):
            df, ya, known, thr = refs[split]
            sub = df[known].reset_index(drop=True)
            x, appl = arm.matrix(sub)
            xs = mice.transform(x, me.pid_keys(sub["pid"]), appl)
            p_new = predict_all(mods, xs)
            r = compare(ya[known], p_new, sub["selected"].to_numpy(float), t_new, thr["sensitivity_80"],
                        ev.SEED + 9450 + s)
            rows.append({"analysis": "S3b refit on smoking-adjusted outcome (vs frozen, adjusted outcome)", "arm": name,
                         "split": split, "development_n": len(idx), "development_events": int(y_tr.sum()),
                         "development_oof_auroc": roc_auc_score(y_tr, oof), **r})
        pl.log(arm.run, "review4 S3 smoking adjustment done")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "s3_smoking_adjustment.csv", index=False, encoding="utf-8-sig")
    print(t.T.to_string())


# ============================================================================ S4
def s4():
    raw = raw_extra()
    rows = []
    for name in ("full_a", "paired_b"):
        arm = pl.Arm(name)
        mods = joblib.load(arm.run / "models_selected.joblib")
        mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
        # (a) 동결 모델: 수술적 무월경을 폐경 후로 입력
        for s, split in enumerate(("temporal", "external")):
            _, df, thr, _ = load_split(name, split)
            new = menopause_recode(df, raw, "a")
            changed = (np.nan_to_num(new, nan=-1) != np.nan_to_num(df["menopause"].to_numpy(float), nan=-1))
            d2 = with_menopause(df, new)
            x, appl = arm.matrix(d2)
            p_new = predict_all(mods, mice.transform(x, me.pid_keys(d2["pid"]), appl))
            y = df["anemia"].to_numpy(int)
            p = df["selected"].to_numpy(float)
            groups = {"All": np.ones(len(df), bool), "Women": df["sex"].to_numpy() == 2, "Recoded women": changed}
            for i, (lab, m) in enumerate(groups.items()):
                if m.sum() == 0 or y[m].sum() < 10:
                    rows.append({"analysis": "S4a frozen model, surgical amenorrhea as postmenopausal", "arm": name,
                                 "split": split, "group": lab, "n": int(m.sum())})
                    continue
                rows.append({"analysis": "S4a frozen model, surgical amenorrhea as postmenopausal", "arm": name,
                             "split": split, "group": lab, "recoded_n": int(changed.sum()),
                             **compare(y[m], p_new[m], p[m], thr["sensitivity_80"], thr["sensitivity_80"],
                                       ev.SEED + 9500 + 10 * s + i)})
        # (b) 공통 정의로 재적합(MICE부터)
        dev_new = menopause_recode(arm.dev, raw, "b")
        a2 = copy.copy(arm)
        d2 = with_menopause(arm.dev, dev_new)
        a2.x, a2.appl = arm.matrix(d2)
        folder = wdir(arm) / "s4_mice"
        pl.build_cache(a2, folder, np.arange(len(arm.y)), {}, pl.seed_for(name, "review4", "s4", "mice"), JOBS,
                       keep_mice=True)
        train = np.load(folder / "train.npy", mmap_mode="r")
        make = lr_maker(arm.features)
        mods_b = fit_all(make, train, arm.y)
        oof = oof_predict(make, train, arm.y, arm.dev["outer_fold"].to_numpy())
        t_new = pl.fixed_thresholds(arm.y, oof)["sensitivity_80"]
        mice_b = joblib.load(folder / "mice.joblib")
        dev_dist = pd.Series(dev_new[arm.dev["sex"] == 2]).value_counts(dropna=False).to_dict()
        old_dist = arm.dev.loc[arm.dev["sex"] == 2, "menopause"].value_counts(dropna=False).to_dict()
        for s, split in enumerate(("temporal", "external")):
            _, df, thr, _ = load_split(name, split)
            new = menopause_recode(df, raw, "b")
            d3 = with_menopause(df, new)
            x, appl = arm.matrix(d3)
            p_new = predict_all(mods_b, mice_b.transform(x, me.pid_keys(d3["pid"]), appl))
            y = df["anemia"].to_numpy(int)
            groups = {"All": np.ones(len(df), bool), "Women": df["sex"].to_numpy() == 2,
                      "Women, no menstruation (natural or surgical)": (df["sex"].to_numpy() == 2) & (new == 1),
                      "Women, menstruating": (df["sex"].to_numpy() == 2) & (new == 0)}
            for i, (lab, m) in enumerate(groups.items()):
                rows.append({"analysis": "S4b refit with common definition", "arm": name, "split": split, "group": lab,
                             "development_oof_auroc": roc_auc_score(arm.y, oof),
                             "development_women_old_coding": str(old_dist), "development_women_new_coding": str(dev_dist),
                             "validation_women_new_coding": str(pd.Series(new[df["sex"] == 2]).value_counts(dropna=False).to_dict()),
                             **compare(y[m], p_new[m], df["selected"].to_numpy(float)[m], t_new, thr["sensitivity_80"],
                                       ev.SEED + 9600 + 10 * s + i)})
        pl.log(arm.run, "review4 S4 menopause coding done")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "s4_menopause_coding.csv", index=False, encoding="utf-8-sig")
    print(t[["analysis", "arm", "split", "group", "n", "sens_auroc", "main_auroc", "auroc_diff", "auroc_diff_ci_low",
             "auroc_diff_ci_high", "sens_oe_ratio", "main_oe_ratio", "sens_calibration_slope"]].round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for s in a.steps:
        globals()[s]()


if __name__ == "__main__":
    main()
