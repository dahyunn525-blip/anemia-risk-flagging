"""동결 모델의 시간·외부검증 평가 (프로토콜 §12-§13, §15).

예측확률은 pipeline.py predict 단계에서 정답 없이 생성·저장됐다. 이 단계에서 처음으로 정답과 결합한다.
- 판별: AUROC, AUPRC / 보정: O/E, CITL, 기울기, loess 보정곡선, ICI, E50, E90 / 전체: Brier, scaled Brier
- 분류: 개발 자료에서 고정한 임계값의 민감도·특이도·PPV·NPV·F1·NNT
- 임상효용: 결정곡선(2-30%) / 재분류: 범주형 NRI(B vs A)
- 95% CI: 개인 단위 bootstrap 2,000회. 설계 가중 성능: 층 내 PSU Rao-Wu 재표본 2,000회
- 미국 회차별 성능과 DerSimonian-Laird 랜덤효과 메타분석(logit C, log O/E)
- 하위집단·공정성, 국가 membership 모형, 미국 자료 모델 업데이트(10-fold CV)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat
import statsmodels.api as sm
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = HERE / "runs"
RES = HERE / "results"
MAN = json.loads((HERE / "data" / "manifest.json").read_text(encoding="utf-8"))
SEED = MAN["seed"]
B = 2000
ARMS = {"full_a": "tier_a_full", "paired_a": "paired_ab", "paired_b": "paired_ab"}
DCA_T = np.round(np.arange(0.02, 0.301, 0.01), 2)


# ----------------------------------------------------------------------------- 지표
def _wmean(x, w):
    return np.sum(x * w) / np.sum(w)


def calib_glm(y, p, w=None):
    lp = logit(np.clip(p, 1e-7, 1 - 1e-7))
    w = np.ones_like(p) if w is None else w
    fam = sm.families.Binomial()
    citl = sm.GLM(y, np.ones((len(y), 1)), family=fam, offset=lp, freq_weights=w).fit().params[0]
    slope = sm.GLM(y, sm.add_constant(lp), family=fam, freq_weights=w).fit().params[1]
    return citl, slope


def loess_calibration(y, p, w=None, frac=0.75):
    """유연 보정곡선(lowess)과 ICI/E50/E90. 가중치가 있으면 가중 분위수로 요약."""
    from statsmodels.nonparametric.smoothers_lowess import lowess
    fit = lowess(y, p, frac=frac, it=0, return_sorted=False)
    diff = np.abs(np.clip(fit, 0, 1) - p)
    w = np.ones_like(p) if w is None else w
    o = np.argsort(diff)
    cw = np.cumsum(w[o]) / w.sum()
    q = lambda a: diff[o][np.searchsorted(cw, a)]
    return {"ici": _wmean(diff, w), "e50": q(0.5), "e90": q(0.9)}


def metrics(y, p, w=None, full=True):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    w = np.ones_like(p) if w is None else np.asarray(w, float)
    prev = _wmean(y, w)
    brier = _wmean((y - p) ** 2, w)
    out = {"auroc": roc_auc_score(y, p, sample_weight=w), "auprc": average_precision_score(y, p, sample_weight=w),
           "brier": brier, "scaled_brier": 1 - brier / (prev * (1 - prev)), "observed_prevalence": prev,
           "mean_predicted": _wmean(p, w), "oe_ratio": prev / _wmean(p, w)}
    if full:
        out["calibration_intercept"], out["calibration_slope"] = calib_glm(y, p, w)
        out |= loess_calibration(y, p, w)
    return out


def classification(y, p, t, w=None):
    w = np.ones_like(p) if w is None else w
    f = p >= t
    tp, fp = np.sum(w * (f & (y == 1))), np.sum(w * (f & (y == 0)))
    fn, tn = np.sum(w * (~f & (y == 1))), np.sum(w * (~f & (y == 0)))
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    ppv = tp / (tp + fp) if tp + fp > 0 else np.nan
    npv = tn / (tn + fn) if tn + fn > 0 else np.nan
    return {"threshold": t, "flagged_pct": 100 * (tp + fp) / w.sum(), "sensitivity": sens, "specificity": spec,
            "ppv": ppv, "npv": npv, "f1": 2 * tp / (2 * tp + fp + fn), "number_needed_to_test": 1 / ppv if ppv else np.nan}


def net_benefit(y, p, t, w=None):
    w = np.ones_like(p) if w is None else w
    n = w.sum()
    f = p >= t
    tp, fp = np.sum(w * (f & (y == 1))) / n, np.sum(w * (f & (y == 0))) / n
    return tp - fp * t / (1 - t)


def delong(y, p1, p2):
    """DeLong 짝지은 AUROC 비교(비가중)."""
    def comps(p):
        pos, neg = p[y == 1], p[y == 0]
        allv = np.concatenate([pos, neg])
        r = stats.rankdata(allv)
        rp, rn = stats.rankdata(pos), stats.rankdata(neg)
        m, n = len(pos), len(neg)
        v10 = (r[:m] - rp) / n
        v01 = 1 - (r[m:] - rn) / m
        return v10, v01, v10.mean()
    a10, a01, a = comps(p1)
    b10, b01, b = comps(p2)
    s10 = np.cov(np.vstack([a10, b10]))
    s01 = np.cov(np.vstack([a01, b01]))
    m, n = len(a10), len(a01)
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (a - b) / np.sqrt(var)
    return {"auroc_1": a, "auroc_2": b, "difference": a - b, "z": z, "p_value": 2 * stats.norm.sf(abs(z))}


def nri_categorical(y, p_old, p_new, cuts):
    c_old, c_new = np.digitize(p_old, cuts), np.digitize(p_new, cuts)
    up, down = c_new > c_old, c_new < c_old
    ev, ne = y == 1, y == 0
    nri_e = up[ev].mean() - down[ev].mean()
    nri_ne = down[ne].mean() - up[ne].mean()
    return {"nri_events": nri_e, "nri_nonevents": nri_ne, "nri": nri_e + nri_ne}


# ----------------------------------------------------------------------------- 신뢰구간
def ci(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def iid_boot(fn, n, seed, strat=None):
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(B):
        if strat is None:
            idx = rng.integers(0, n, n)
        else:
            idx = np.concatenate([rng.choice(np.where(strat == s)[0], (strat == s).sum()) for s in np.unique(strat)])
        try:
            reps.append(fn(idx))
        except Exception:
            continue
    return reps


class Design:
    """원자료의 양의 가중치 전체 설계(층·PSU)를 이용한 Rao-Wu 재표본 복제 가중치."""

    def __init__(self, psu_by_stratum, seed):
        self.psu_by_stratum = psu_by_stratum
        self.rng = np.random.default_rng(seed)

    def replicate_factors(self, psu_of_unit):
        """단위별 가중치 배수 B개를 생성."""
        units_psu = pd.Series(psu_of_unit)
        for _ in range(B):
            factor = {}
            for h, psus in self.psu_by_stratum.items():
                nh = len(psus)
                if nh < 2:
                    for q in psus:
                        factor[q] = 1.0
                    continue
                draw = self.rng.choice(psus, nh - 1, replace=True)
                cnt = pd.Series(draw).value_counts()
                for q in psus:
                    factor[q] = nh / (nh - 1) * cnt.get(q, 0)
            yield units_psu.map(factor).to_numpy(float)


def design_structure():
    """KNHANES·NHANES 원자료에서 양의 가중치 응답자 전체의 층별 PSU 목록(결과변수 미사용)."""
    struct = {}
    kn = []
    for y in range(13, 24):
        path = ROOT / "data" / "knhanes" / f"HN{y:02d}_ALL(SAS)" / f"hn{y:02d}_all.sas7bdat"
        d, _ = pyreadstat.read_sas7bdat(path, usecols=["kstrata", "psu", "wt_itvex"])
        d["year"] = 2000 + y
        kn.append(d[d["wt_itvex"] > 0])
    kn = pd.concat(kn)
    for scope, years in {"KN_development": range(2013, 2021), "KN_temporal": range(2021, 2024)}.items():
        g = kn[kn["year"].isin(years)]
        struct[scope] = {("KN" + str(h)): sorted(set("KN" + g.loc[g["kstrata"] == h, "psu"].astype(str)))
                         for h in g["kstrata"].unique()}
    nh_cycles = {"G": "2011-2012", "H": "2013-2014", "I": "2015-2016", "J": "2017-2018", "L": "2021-2023"}
    for s, cyc in nh_cycles.items():
        d = pd.read_sas(ROOT / "data" / "nhanes" / f"DEMO_{s}.xpt", format="xport", encoding="latin1")
        d = d[d["WTMEC2YR"] > 1e-30]  # read_sas(xport)는 0을 5.4e-79로 읽음
        stra = f"NH{s}" + d["SDMVSTRA"].astype(int).astype(str)
        psu = stra + "_" + d["SDMVPSU"].astype(int).astype(str)
        struct[f"NH_{cyc}"] = {h: sorted(set(psu[stra == h])) for h in stra.unique()}
    pre = {}
    for cyc in ["2011-2012", "2013-2014", "2015-2016", "2017-2018"]:
        pre |= struct[f"NH_{cyc}"]
    struct["NH_2011-2018"] = pre
    return struct


# ----------------------------------------------------------------------------- 평가
def load(arm, split):
    run = RUNS / arm
    pred = pd.read_csv(run / f"{split}_predictions.csv")
    meta = pd.read_csv(HERE / "data" / f"{ARMS[arm]}.csv.gz", low_memory=False)
    meta = meta[meta["split"] == split]
    df = pred.merge(meta, on="pid", how="left", validate="one_to_one")
    assert len(df) == len(pred) and df["anemia"].notna().all()
    return df, json.loads((run / "model.json").read_text(encoding="utf-8"))


def weight_column(arm, df):
    """KNHANES 통합가중치(개발 /8, 시간검증 /3), NHANES 2011-2018 /4, 2021-2023 원 가중치."""
    col = "fasting_weight" if arm.startswith("paired") else "exam_weight"
    w = df[col].to_numpy(float).copy()
    kn = df["country"] == "KNHANES"
    w[kn & (df["split"] == "development")] /= 8
    w[kn & (df["split"] == "temporal")] /= 3
    pre = (df["country"] == "NHANES") & (df["period"] != "2021-2023")
    w[pre] /= 4
    return w


def evaluate_scope(df, prob, thresholds, seed, design=None, weights=None, label=""):
    y = df["anemia"].to_numpy(int)
    p = df[prob].to_numpy(float)
    res = {"n": int(len(y)), "events": int(y.sum())}
    est = metrics(y, p)
    reps = iid_boot(lambda i: metrics(y[i], p[i], full=False) | dict(zip(("calibration_intercept", "calibration_slope"),
                                                                        calib_glm(y[i], p[i]))), len(y), seed)
    res["unweighted"] = {k: {"estimate": v, "ci95": ci([r[k] for r in reps if k in r])} for k, v in est.items()}
    res["classification"] = {}
    for tn, t in thresholds.items():
        c = classification(y, p, t)
        creps = iid_boot(lambda i: classification(y[i], p[i], t), len(y), seed + 1)
        res["classification"][tn] = {k: {"estimate": v, "ci95": ci([r[k] for r in creps])} for k, v in c.items()}
    res["decision_curve"] = {str(t): {"model": net_benefit(y, p, t), "test_all": y.mean() - (1 - y.mean()) * t / (1 - t),
                                      "test_none": 0.0} for t in DCA_T}
    if design is not None:
        w = weights
        west = metrics(y, p, w)
        wreps = []
        for f in design.replicate_factors(df["psu"].to_numpy()):
            wr = w * f
            if wr[y == 1].sum() == 0:
                continue
            wreps.append(metrics(y, p, wr, full=False) | dict(zip(("calibration_intercept", "calibration_slope"),
                                                                  calib_glm(y, p, wr))))
        res["weighted"] = {k: {"estimate": v, "ci95": ci([r[k] for r in wreps if k in r])} for k, v in west.items()}
        res["weighted_decision_curve"] = {str(t): {"model": net_benefit(y, p, t, w),
                                                   "test_all": _wmean(y, w) - (1 - _wmean(y, w)) * t / (1 - t)} for t in DCA_T}
    return res


def random_effects(est, var):
    est, var = np.asarray(est), np.asarray(var)
    wi = 1 / var
    fixed = np.sum(wi * est) / wi.sum()
    q = np.sum(wi * (est - fixed) ** 2)
    k = len(est)
    tau2 = max(0.0, (q - (k - 1)) / (wi.sum() - np.sum(wi ** 2) / wi.sum()))
    ws = 1 / (var + tau2)
    mu = np.sum(ws * est) / ws.sum()
    se = np.sqrt(1 / ws.sum())
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    t = stats.t.ppf(0.975, k - 2) if k > 2 else np.nan
    pi = [mu - t * np.sqrt(tau2 + se ** 2), mu + t * np.sqrt(tau2 + se ** 2)]
    return {"pooled": mu, "ci95": [mu - 1.96 * se, mu + 1.96 * se], "tau2": tau2, "i2": i2, "prediction_interval": pi}


def cycle_meta(df, prob):
    rows = []
    for cyc, g in df.groupby("period"):
        y, p = g["anemia"].to_numpy(int), g[prob].to_numpy(float)
        auc = roc_auc_score(y, p)
        reps = iid_boot(lambda i: logit(roc_auc_score(y[i], p[i])), len(y), SEED + 7)
        oe = y.mean() / p.mean()
        var_log_oe = (1 - y.mean()) / y.sum()  # Debray et al. 2017 근사
        rows.append({"cycle": cyc, "n": len(y), "events": int(y.sum()), "auroc": auc, "logit_auroc": logit(auc),
                     "var_logit_auroc": np.var(reps, ddof=1), "oe": oe, "log_oe": np.log(oe), "var_log_oe": var_log_oe})
    t = pd.DataFrame(rows)
    c = random_effects(t["logit_auroc"], t["var_logit_auroc"])
    o = random_effects(t["log_oe"], t["var_log_oe"])
    meta = {"c_statistic": {"pooled": expit(c["pooled"]), "ci95": list(expit(c["ci95"])),
                            "prediction_interval": list(expit(c["prediction_interval"])), "i2": c["i2"], "tau2_logit": c["tau2"]},
            "oe_ratio": {"pooled": np.exp(o["pooled"]), "ci95": list(np.exp(o["ci95"])),
                         "prediction_interval": list(np.exp(o["prediction_interval"])), "i2": o["i2"], "tau2_log": o["tau2"]}}
    return t, meta


def subgroups(df, prob, thresholds):
    df = df.copy()
    df["age_group"] = pd.cut(df["age"], [0, 39, 64, 200], labels=["19/20-39", "40-64", ">=65"])
    sex = df["sex"].to_numpy()
    female = sex == 2
    kappa, alpha = np.where(female, 0.7, 0.9), np.where(female, -0.241, -0.302)
    r = df["creatinine"].to_numpy(float) / kappa
    df["egfr_subgroup"] = 142 * np.minimum(r, 1) ** alpha * np.maximum(r, 1) ** -1.2 * 0.9938 ** df["age"] * np.where(female, 1.012, 1)
    df["ckd"] = np.where(df["egfr_subgroup"].isna(), np.nan, (df["egfr_subgroup"] < 60).astype(float))
    groups = {"sex": df["sex"].map({1: "male", 2: "female"}), "age_group": df["age_group"].astype(str),
              "income_quartile": df["income"], "education": df["education"], "ckd_egfr_lt60": df["ckd"],
              "diabetes_history": df["diabetes_history"],
              "menopause_women": df["menopause"].where(df["sex"] == 2)}
    if df["country"].iloc[0] == "NHANES":
        groups["race_ethnicity"] = df["race_ethnicity"].map({1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
                                                             4: "Non-Hispanic Black", 6: "Non-Hispanic Asian", 7: "Other/Multiracial"})
    t_main = thresholds["sensitivity_80"]
    rows = []
    for gname, g in groups.items():
        for level in sorted(pd.Series(g).dropna().unique(), key=str):
            m = (g == level).to_numpy()
            y, p = df.loc[m, "anemia"].to_numpy(int), df.loc[m, prob].to_numpy(float)
            row = {"subgroup": gname, "level": str(level), "n": int(m.sum()), "events": int(y.sum())}
            if y.sum() >= 5 and (1 - y).sum() >= 5:
                mm = metrics(y, p)
                reps = iid_boot(lambda i: roc_auc_score(y[i], p[i]), len(y), SEED + 11)
                row |= {"auroc": mm["auroc"], "auroc_ci95_low": ci(reps)[0], "auroc_ci95_high": ci(reps)[1],
                        "oe_ratio": mm["oe_ratio"], "calibration_slope": mm["calibration_slope"],
                        "calibration_intercept": mm["calibration_intercept"]}
                row |= {f"sens80thr_{k}": v for k, v in classification(y, p, t_main).items() if k != "threshold"}
            rows.append(row)
    return pd.DataFrame(rows)


def model_updating(df, prob, seed):
    """§12.3 미국 자료 업데이트를 10-fold CV로 평가: 절편, 로지스틱 재보정, 인종·민족 추가(재보정+인종)."""
    y = df["anemia"].to_numpy(int)
    lp = logit(np.clip(df[prob].to_numpy(float), 1e-7, 1 - 1e-7))
    race = pd.get_dummies(df["race_ethnicity"].astype("Int64").astype(str), prefix="race", drop_first=True).to_numpy(float)
    out = {k: np.zeros(len(y)) for k in ("as_is", "recalibration_in_the_large", "logistic_recalibration", "revision_race")}
    out["as_is"] = expit(lp)
    skf = StratifiedKFold(10, shuffle=True, random_state=seed)
    fam = sm.families.Binomial()
    for tr, te in skf.split(lp, y):
        a = sm.GLM(y[tr], np.ones((len(tr), 1)), family=fam, offset=lp[tr]).fit().params[0]
        out["recalibration_in_the_large"][te] = expit(lp[te] + a)
        b = sm.GLM(y[tr], sm.add_constant(lp[tr]), family=fam).fit().params
        out["logistic_recalibration"][te] = expit(b[0] + b[1] * lp[te])
        X = np.column_stack([np.ones(len(y)), lp, race])
        c = sm.GLM(y[tr], X[tr], family=fam).fit().params
        out["revision_race"][te] = expit(X[te] @ c)
    rows = {}
    for k, p in out.items():
        est = metrics(y, p)
        reps = iid_boot(lambda i: metrics(y[i], p[i], full=False), len(y), seed + 3)
        rows[k] = {m: {"estimate": v, "ci95": ci([r[m] for r in reps if m in r])} for m, v in est.items()}
    full_fit = {"recalibration_in_the_large_intercept": sm.GLM(y, np.ones((len(y), 1)), family=fam, offset=lp).fit().params[0],
                "logistic_recalibration": list(sm.GLM(y, sm.add_constant(lp), family=fam).fit().params)}
    return rows, full_fit, pd.DataFrame(out | {"pid": df["pid"].to_numpy(), "anemia": y})


def membership(arm):
    """§12.2 case-mix: KNHANES 개발 vs NHANES 예측변수로 소속 예측(5-fold CV AUROC)과 linear predictor 분포."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict
    frame = pd.read_csv(HERE / "data" / f"{ARMS[arm]}.csv.gz", low_memory=False)
    feats = MAN["tier_a"] + (MAN["tier_b_add"] if arm == "paired_b" else [])
    frame = frame[frame["split"].isin(["development", "external"])]
    X = frame[feats].to_numpy(float)
    z = (frame["split"] == "external").to_numpy(int)
    p = cross_val_predict(HistGradientBoostingClassifier(random_state=SEED), X, z, cv=5, method="predict_proba")[:, 1]
    return {"membership_auroc": roc_auc_score(z, p)}


def plots(arm, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve
    from statsmodels.nonparametric.smoothers_lowess import lowess
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
    for label, (y, p) in data.items():
        f, t, _ = roc_curve(y, p)
        ax[0].plot(f, t, label=f"{label} (AUROC {roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        ax[1].plot(rc, pr, label=f"{label} (AP {average_precision_score(y, p):.3f})")
        o = np.argsort(p)
        ax[2].plot(p[o], np.clip(lowess(y, p, frac=0.75, it=0, return_sorted=False)[o], 0, 1), label=label)
        ax[3].plot(DCA_T, [net_benefit(y, p, t) for t in DCA_T], label=label)
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8); ax[0].set(xlabel="1 - Specificity", ylabel="Sensitivity", title="ROC")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
    lim = max(max(p.max() for _, p in data.values()), 0.3)
    ax[2].plot([0, lim], [0, lim], "k:", lw=0.8); ax[2].set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted risk",
                                                           ylabel="Observed (loess)", title="Calibration")
    y0 = list(data.values())[-1][0]
    ax[3].plot(DCA_T, [y0.mean() - (1 - y0.mean()) * t / (1 - t) for t in DCA_T], "k--", lw=0.8, label="Test all")
    ax[3].axhline(0, color="k", lw=0.8); ax[3].set(xlabel="Threshold probability", ylabel="Net benefit",
                                                  title="Decision curve", ylim=(-0.02, None))
    for a in ax:
        a.legend(fontsize=7)
    fig.suptitle(arm)
    fig.tight_layout()
    fig.savefig(RES / f"figure_{arm}_roc_pr_calibration_dca.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="full_a,paired_a,paired_b")
    ap.add_argument("--models", default="", help="부분 재평가: 지정한 모형 키만 다시 계산하고 기존 결과에 병합")
    a = ap.parse_args()
    only = [m for m in a.models.split(",") if m]
    RES.mkdir(exist_ok=True)
    struct = design_structure()
    summary = []
    for arm in a.arms.split(","):
        out = {}
        if only and (RES / f"validation_{arm}.json").is_file():
            out = json.loads((RES / f"validation_{arm}.json").read_text(encoding="utf-8"))
        figs = {}
        for split in ("temporal", "external"):
            df, info = load(arm, split)
            thr = {k: v for k, v in info["thresholds"].items()}
            w = weight_column(arm, df)
            scopes = {"overall": df.index}
            if split == "external":
                for cyc in sorted(df["period"].unique()):
                    scopes[cyc] = df.index[df["period"] == cyc]
                scopes["2011-2018"] = df.index[df["period"] != "2021-2023"]
            for scope, idx in scopes.items():
                design = None
                if split == "temporal" and scope == "overall":
                    design = Design(struct["KN_temporal"], SEED + 5)
                elif split == "external" and scope != "overall":
                    key = "NH_2011-2018" if scope == "2011-2018" else f"NH_{scope}"
                    design = Design(struct[key], SEED + 5)
                sub = df.loc[idx].reset_index(drop=True)
                ww = w[idx] if design is not None else None
                if design is not None and scope != "2011-2018" and split == "external":
                    ww = sub[("fasting_weight" if arm.startswith("paired") else "exam_weight")].to_numpy(float)  # 단일 회차 원가중치
                for key in info["fitted"]:
                    if only and key not in only:
                        continue
                    r = evaluate_scope(sub, key, thr, SEED + 1, design if key == "selected" else None, ww,
                                       f"{arm}/{split}/{scope}/{key}")
                    out[f"{split}/{scope}/{key}"] = r
                    row = {"arm": arm, "split": split, "scope": scope, "model": key,
                           "algorithm": info["fitted"][key]["algorithm"], "n": r["n"], "events": r["events"]}
                    for m, v in r["unweighted"].items():
                        row[m], row[m + "_ci_low"], row[m + "_ci_high"] = v["estimate"], *v["ci95"]
                    if "weighted" in r:
                        for m in ("auroc", "auprc", "brier", "oe_ratio", "calibration_slope", "calibration_intercept", "ici"):
                            v = r["weighted"][m]
                            row["weighted_" + m], row["weighted_" + m + "_ci_low"], row["weighted_" + m + "_ci_high"] = v["estimate"], *v["ci95"]
                    summary.append(row)
            figs[split] = (df["anemia"].to_numpy(int), df["selected"].to_numpy(float))
            subgroups(df, "selected", thr).to_csv(RES / f"subgroups_{arm}_{split}.csv", index=False, encoding="utf-8-sig")
            if split == "external":
                cyc_table, meta = cycle_meta(df, "selected")
                cyc_table.to_csv(RES / f"external_cycles_{arm}.csv", index=False, encoding="utf-8-sig")
                out["external/random_effects_meta"] = meta
                upd, full_fit, upd_pred = model_updating(df, "selected", SEED + 9)
                out["external/model_updating_10fold"] = upd
                out["external/model_updating_full_fit"] = full_fit
            # 선택 모형 vs 기준 LR (DeLong)
            y = df["anemia"].to_numpy(int)
            out[f"{split}/delong_selected_vs_lr"] = delong(y, df["selected"].to_numpy(), df["lr"].to_numpy())
        out["membership"] = membership(arm)
        (RES / f"validation_{arm}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        plots(arm, {f"KNHANES temporal": figs["temporal"], f"NHANES external": figs["external"]})
    # 동일 공복 표본 Tier B vs A: DeLong, NRI
    if {"paired_a", "paired_b"} <= set(a.arms.split(",")):
        comp = {}
        for split in ("temporal", "external"):
            da, ia = load("paired_a", split)
            db, ib = load("paired_b", split)
            m = da[["pid", "anemia", "selected"]].merge(db[["pid", "selected"]], on="pid", suffixes=("_a", "_b"))
            y = m["anemia"].to_numpy(int)
            cuts = sorted([ia["thresholds"]["sensitivity_80"], ia["thresholds"]["development_prevalence"]])
            reps = iid_boot(lambda i: roc_auc_score(y[i], m["selected_b"].to_numpy()[i]) - roc_auc_score(y[i], m["selected_a"].to_numpy()[i]),
                            len(y), SEED + 13)
            comp[split] = {"delong_b_vs_a": delong(y, m["selected_b"].to_numpy(), m["selected_a"].to_numpy()),
                           "auroc_difference_bootstrap_ci95": ci(reps),
                           "categorical_nri_b_vs_a": nri_categorical(y, m["selected_a"].to_numpy(), m["selected_b"].to_numpy(), cuts),
                           "nri_cutpoints": cuts}
        (RES / "paired_tier_b_vs_a.json").write_text(json.dumps(comp, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    new = pd.DataFrame(summary)
    if only and (RES / "performance_summary.csv").is_file():
        old = pd.read_csv(RES / "performance_summary.csv")
        drop = old["arm"].isin(a.arms.split(",")) & old["model"].isin(only)
        new = pd.concat([old[~drop], new], ignore_index=True)
        order = {m: i for i, m in enumerate(["selected", "lr", "elastic", "rf", "xgb", "lgbm", "mlp"])}
        new = new.sort_values(["arm", "split", "scope", "model"], key=lambda c: c.map(order) if c.name == "model" else c,
                              kind="stable")
    new.to_csv(RES / "performance_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
