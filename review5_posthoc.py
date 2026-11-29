"""추가 사후 분석. 모두 사후 분석이며 동결 모델이 주 결과다.

r4   같은 조건에서의 검사 효율: 기준선·간결·최종(Tier A/B) 모형의 개발 임계값, 검증 80% 민감도, 같은 검사 비율에서
     1000명당 검사·발견·놓침
r5   시간 분리 재보정: NHANES 2011-2018에서 재보정(비가중·가중)을 적합해 2021-2023에 적용
r6   조사 설계(PSU)를 반영한 AUROC 차이 CI(최종-기준선, Tier B-Tier A): 비가중 군집 bootstrap과 가중
r7   재보정 전후 하위군 성능(NHANES, 10겹 CV 로지스틱 재보정 예측)
r9   간결·기준선 모형을 해당 변수만으로 다시 대치해 적합(전체 변수 대치와 비교)
r13  체격 변수 재적합 시 개인 예측 변화 분포, 선별 양성 여부·위험범주 재분류 비율
r15  NHANES 회차 메타분석의 Hartung-Knapp 보정 CI
결과: results/review5/
"""
import copy
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

import evaluate as ev
import mice_engine as me
import pipeline as pl
import review4_posthoc as r4
import sensitivity as se

OUT = ev.RES / "review5"
JOBS = 12
SPLIT = ("temporal", "external")


def risk_cuts(name):
    j = json.loads((ev.RES / "risk_levels" / "thresholds.json").read_text(encoding="utf-8"))[f"{name}/selected"]
    return j["low_intermediate_sensitivity_80"], j["intermediate_high_specificity_90"]


def pars(name, split):
    run = pl.RUNS / name / "parsimony"
    p = pd.read_csv(run / f"{split}_predictions.csv").set_index("pid")["parsimonious"]
    oof = pd.read_csv(run / "development_oof_parsimonious.csv")
    arm = pl.Arm(name)
    y = arm.dev.set_index("pid").loc[oof["pid"], "anemia"].to_numpy(int)
    return p, pl.fixed_thresholds(y, oof["oof_parsimonious"].to_numpy(float))["sensitivity_80"]


def efficiency(y, p, t):
    f = p >= t
    n = len(y)
    return {"tested_per_1000": 1000 * f.mean(), "detected_per_1000": 1000 * np.sum(f & (y == 1)) / n,
            "missed_per_1000": 1000 * np.sum(~f & (y == 1)) / n, "sensitivity": np.sum(f & (y == 1)) / y.sum(),
            "ppv": np.sum(f & (y == 1)) / max(f.sum(), 1)}


# ----------------------------------------------------------------------------- r4
def r4_efficiency():
    rows = []
    for split in SPLIT:
        _, a, ta, ba = r4.load_split("full_a", split)
        pa, tpa = pars("full_a", split)
        _, b, tb, bb = r4.load_split("paired_b", split)
        pb, tpb = pars("paired_b", split)
        aa, ia = ev.load("paired_a", split)
        aa = aa.set_index("pid").loc[b["pid"]]
        sets = [("Tier A sample", a["anemia"].to_numpy(int),
                 {"Baseline": (a["baseline"].to_numpy(float), ba["sensitivity_80"]),
                  "Parsimonious Tier A": (pa.loc[a["pid"]].to_numpy(float), tpa),
                  "Tier A": (a["selected"].to_numpy(float), ta["sensitivity_80"])}),
                ("Tier B (fasting) sample", b["anemia"].to_numpy(int),
                 {"Baseline": (b["baseline"].to_numpy(float), bb["sensitivity_80"]),
                  "Tier A": (aa["selected"].to_numpy(float), ia["thresholds"]["sensitivity_80"]),
                  "Parsimonious Tier B": (pb.loc[b["pid"]].to_numpy(float), tpb),
                  "Tier B": (b["selected"].to_numpy(float), tb["sensitivity_80"])})]
        for sample, y, models in sets:
            ref_tested = None
            for lab, (p, t) in models.items():
                if lab in ("Tier A",):
                    ref_tested = (p >= t).mean()
            for lab, (p, t) in models.items():
                row = {"sample": sample, "split": split, "model": lab, "n": len(y), "events": int(y.sum()),
                       "dev_threshold": t, "auroc": roc_auc_score(y, p)}
                row |= {f"devthr_{k}": v for k, v in efficiency(y, p, t).items()}
                # 검증 자료에서 80% 민감도를 얻는 데 필요한 검사 비율(비교용, 임계값을 검증 자료에서 정함)
                ps = np.sort(p[y == 1])[::-1]
                t80 = ps[int(np.ceil(0.8 * len(ps))) - 1]
                row |= {f"sens80_{k}": v for k, v in efficiency(y, p, t80).items()}
                # Tier A와 같은 검사 비율에서
                tq = np.quantile(p, 1 - ref_tested)
                row |= {f"sametested_{k}": v for k, v in efficiency(y, p, tq).items()}
                rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "r4_efficiency.csv", index=False, encoding="utf-8-sig")
    print(t[["sample", "split", "model", "auroc", "devthr_tested_per_1000", "devthr_detected_per_1000",
             "devthr_missed_per_1000", "sens80_tested_per_1000", "sametested_detected_per_1000",
             "sametested_missed_per_1000"]].round(1).to_string())


# ----------------------------------------------------------------------------- r5
def r5_temporal_recal():
    rows = []
    for name in ("full_a", "paired_b"):
        _, df, thr, _ = r4.load_split(name, "external")
        pre = (df["period"] != "2021-2023").to_numpy()
        y = df["anemia"].to_numpy(int)
        p = df["selected"].to_numpy(float)
        lp = logit(np.clip(p, 1e-7, 1 - 1e-7))
        w_all = ev.weight_column(name, df)
        col = "fasting_weight" if name.startswith("paired") else "exam_weight"
        w_post = df.loc[~pre, col].to_numpy(float)
        X = np.column_stack([np.ones(len(y)), lp])
        fits = {"As is": None,
                "Recalibration-in-the-large (unweighted)": ("int", np.ones(pre.sum())),
                "Logistic recalibration (unweighted)": ("log", np.ones(pre.sum())),
                "Logistic recalibration (weighted)": ("log", w_all[pre] / w_all[pre].mean())}
        lo, hi = risk_cuts(name)
        for lab, spec in fits.items():
            if spec is None:
                pp, coef = p[~pre], (np.nan, np.nan)
            elif spec[0] == "int":
                a = r4._logit_fit(np.ones((pre.sum(), 1)), y[pre], spec[1], lp[pre])[0]
                pp, coef = expit(lp[~pre] + a), (a, 1.0)
            else:
                b = r4._logit_fit(X[pre], y[pre], spec[1], beta=[0.0, 1.0])
                pp, coef = expit(X[~pre] @ b), tuple(b)
            yy = y[~pre]
            u = r4.perf(yy, pp, thr=thr["sensitivity_80"])
            wt = r4.perf(yy, pp, w_post, thr=thr["sensitivity_80"])
            lev = np.digitize(pp, [lo, hi])
            row = {"arm": name, "method": lab, "fit_on": "NHANES 2011-2018", "applied_to": "NHANES 2021-2023",
                   "n": int((~pre).sum()), "events": int(yy.sum()), "intercept": coef[0], "slope_coef": coef[1]}
            row |= {f"unw_{k}": v for k, v in u.items()} | {f"w_{k}": v for k, v in wt.items()}
            for L, nm in enumerate(("low", "intermediate", "high")):
                m = lev == L
                row[f"risk_{nm}_pct"] = 100 * m.mean()
                row[f"risk_{nm}_observed"] = 100 * yy[m].mean() if m.any() else np.nan
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "r5_temporal_recalibration.csv", index=False, encoding="utf-8-sig")
    print(t[["arm", "method", "unw_oe_ratio", "unw_calibration_slope", "unw_ici", "unw_sensitivity", "unw_flagged_pct",
             "w_oe_ratio", "w_calibration_slope", "w_sensitivity", "risk_high_observed"]].round(3).to_string())


# ----------------------------------------------------------------------------- r6
def r6_design_auc():
    ev.B = 1000
    struct = ev.design_structure()
    rows = []
    for name in ("full_a", "paired_b"):
        for k, (scope, df, w, st, thr, bthr) in enumerate(r4.weighted_scopes(name, struct)):
            y = df["anemia"].to_numpy(int)
            comps = {"Final minus baseline": (df["selected"].to_numpy(float), df["baseline"].to_numpy(float))}
            if name == "paired_b":
                split = "temporal" if scope.startswith("KNHANES") else "external"
                aa, _ = ev.load("paired_a", split)
                aa = aa.set_index("pid").loc[df["pid"]]
                comps["Tier B minus Tier A"] = (df["selected"].to_numpy(float), aa["selected"].to_numpy(float))
            psu = df["psu"].to_numpy()
            for lab, (p1, p0) in comps.items():
                def stat(f, p1=p1, p0=p0):
                    if f[y == 1].sum() == 0:
                        return {}
                    return {"unw_diff": roc_auc_score(y, p1, sample_weight=f) - roc_auc_score(y, p0, sample_weight=f),
                            "w_diff": roc_auc_score(y, p1, sample_weight=w * f) - roc_auc_score(y, p0, sample_weight=w * f)}
                est = stat(np.ones(len(y)))
                reps = r4.design_reps(ev.Design(st, ev.SEED + 7100 + k), psu, stat)
                pb = r4.boot(lambda i: {"iid_diff": roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p0[i])}, len(y),
                             ev.SEED + 7200 + k, jobs=JOBS)
                rows.append({"arm": name, "scope": scope, "comparison": lab, "n": len(y), "events": int(y.sum())}
                            | r4.summarize_reps(est, reps) | r4.summarize_reps(
                                {"iid_diff": est["unw_diff"]}, pb) | {"delong_p": ev.delong(y, p1, p0)["p_value"]})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "r6_design_auc_differences.csv", index=False, encoding="utf-8-sig")
    print(t[["arm", "scope", "comparison", "unw_diff", "iid_diff_ci_low", "iid_diff_ci_high", "unw_diff_ci_low",
             "unw_diff_ci_high", "w_diff", "w_diff_ci_low", "w_diff_ci_high"]].round(3).to_string())


# ----------------------------------------------------------------------------- r7
def r7_recal_subgroups():
    import manuscript_outputs2 as mo2
    rows = []
    for name in ("full_a", "paired_b"):
        _, df, thr, _ = r4.load_split(name, "external")
        yy, up = mo2.updating_predictions(df)
        assert (yy == df["anemia"].to_numpy(int)).all()
        g = r4.subgroup_masks(df)
        keep = {k: m for k, m in g.items() if k[0] in ("Overall", "Sex", "Menopausal status (observed)",
                                                        "Race and ethnicity", "Age")}
        t = thr["sensitivity_80"]
        for (sg, lv), m in keep.items():
            y = yy[m]
            if y.sum() < 10:
                continue
            row = {"arm": name, "subgroup": sg, "level": lv, "n": int(m.sum()), "events": int(y.sum())}
            for lab, p in (("as_is", df["selected"].to_numpy(float)[m]), ("recalibrated", up["logistic"][m])):
                pr = r4.perf(y, p, thr=t)
                row |= {f"{lab}_{k}": pr[k] for k in ("auroc", "oe_ratio", "calibration_slope", "ici", "flagged_pct",
                                                      "sensitivity", "specificity", "missed_per_1000")}
            rows.append(row)
    tt = pd.DataFrame(rows)
    tt.to_csv(OUT / "r7_recalibrated_subgroups.csv", index=False, encoding="utf-8-sig")
    print(tt[["arm", "level", "n", "as_is_oe_ratio", "recalibrated_oe_ratio", "as_is_calibration_slope",
              "recalibrated_calibration_slope", "as_is_sensitivity", "recalibrated_sensitivity", "as_is_missed_per_1000",
              "recalibrated_missed_per_1000"]].round(3).to_string())


# ----------------------------------------------------------------------------- r9
def sub_matrix(frame, feats):
    x = frame[feats].copy()
    appl = {}
    for v, a in pl.STRUCT.items():
        if v in feats:
            x.loc[frame[a] == 0, v] = me.STRUCTURAL
        appl[v] = frame[a].to_numpy() == 1
    return x.to_numpy(float), appl


def refit_own_imputation(name, feats, label, ref_pred):
    arm = pl.Arm(name)
    a2 = copy.copy(arm)
    a2.features = list(feats)
    a2.spec = me.Spec(feats, pl.MAN["categorical"], pl.STRUCT)
    a2.x, a2.appl = sub_matrix(arm.dev, feats)
    folder = r4.wdir(arm) / f"r9_{label}_mice"
    pl.build_cache(a2, folder, np.arange(len(arm.y)), {}, pl.seed_for(name, "review5", label, "mice"), JOBS,
                   keep_mice=True)
    train = np.load(folder / "train.npy", mmap_mode="r")
    make = r4.lr_maker(feats)
    mods = r4.fit_all(make, train, arm.y)
    oof = r4.oof_predict(make, train, arm.y, arm.dev["outer_fold"].to_numpy())
    t_new = pl.fixed_thresholds(arm.y, oof)["sensitivity_80"]
    mice = joblib.load(folder / "mice.joblib")
    rows = []
    for s, split in enumerate(SPLIT):
        _, df, thr, bthr = r4.load_split(name, split)
        x, appl = sub_matrix(df, feats)
        p_new = r4.predict_all(mods, mice.transform(x, me.pid_keys(df["pid"]), appl))
        y = df["anemia"].to_numpy(int)
        p_ref, t_ref = ref_pred(df, split, thr, bthr)
        r = r4.compare(y, p_new, p_ref, t_new, t_ref, ev.SEED + 7300 + s)
        rows.append({"model": label, "arm": name, "split": split, "predictors": len(feats),
                     "development_oof_auroc": roc_auc_score(arm.y, oof), **r,
                     "max_abs_diff": float(np.abs(p_new - p_ref).max())})
    pl.log(arm.run, f"review5 r9 {label} own-imputation refit done")
    return rows


def r9_own_imputation():
    rows = []
    for name, lab in (("full_a", "parsimonious_a"), ("paired_b", "parsimonious_b")):
        feats = json.loads((pl.RUNS / name / "parsimony" / "model.json").read_text(encoding="utf-8"))["features"]

        def ref(df, split, thr, bthr, name=name):
            p, t = pars(name, split)
            return p.loc[df["pid"]].to_numpy(float), t
        rows += refit_own_imputation(name, feats, lab, ref)
    for name in ("full_a", "paired_b"):
        def refb(df, split, thr, bthr):
            return df["baseline"].to_numpy(float), bthr["sensitivity_80"]
        rows += refit_own_imputation(name, r4.BASE_FEATURES, f"baseline_{name}", refb)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "r9_own_imputation.csv", index=False, encoding="utf-8-sig")
    print(t[["model", "arm", "split", "sens_auroc", "main_auroc", "auroc_diff", "auroc_diff_ci_low", "auroc_diff_ci_high",
             "sens_oe_ratio", "main_oe_ratio", "sens_calibration_slope", "main_calibration_slope", "max_abs_diff"]]
          .round(3).to_string())


# ----------------------------------------------------------------------------- r13
def r13_bodysize():
    rows = []
    for name in ("full_a", "paired_b"):
        arm = pl.Arm(name)
        train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
        lo, hi = risk_cuts(name)
        for variant, dropped in (("Without BMI", ["bmi"]), ("Without weight and height", ["weight", "height"])):
            cols = [j for j, v in enumerate(arm.features) if v not in dropped]
            feats = [arm.features[j] for j in cols]
            mods = r4.fit_all(r4.lr_maker(feats), train, arm.y, cols)
            for split in SPLIT:
                _, df, thr, _ = r4.load_split(name, split)
                xs = np.load(r4.wdir(arm) / f"imputed_{split}.npy")
                p_new = r4.predict_all(mods, xs, cols)
                p = df["selected"].to_numpy(float)
                d = np.abs(p_new - p)
                t = thr["sensitivity_80"]
                c0, c1 = np.digitize(p, [lo, hi]), np.digitize(p_new, [lo, hi])
                rows.append({"arm": name, "variant": variant, "split": split, "n": len(p),
                             "abs_change_median": np.median(d), "abs_change_p90": np.percentile(d, 90),
                             "abs_change_p95": np.percentile(d, 95), "abs_change_p99": np.percentile(d, 99),
                             "abs_change_max": d.max(), "pct_change_gt_0.05": 100 * np.mean(d > 0.05),
                             "pct_change_gt_0.10": 100 * np.mean(d > 0.10),
                             "pct_screen_status_changed": 100 * np.mean((p >= t) != (p_new >= t)),
                             "pct_risk_category_changed": 100 * np.mean(c0 != c1),
                             "auroc_main": roc_auc_score(df["anemia"], p), "auroc_refit": roc_auc_score(df["anemia"], p_new)})
        pl.log(arm.run, "review5 r13 body size reclassification done")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "r13_bodysize_reclassification.csv", index=False, encoding="utf-8-sig")
    print(t.round(4).to_string())


# ----------------------------------------------------------------------------- r15
def hartung_knapp(est, var):
    est, var = np.asarray(est), np.asarray(var)
    dl = ev.random_effects(est, var)
    w = 1 / (var + dl["tau2"])
    mu = np.sum(w * est) / w.sum()
    k = len(est)
    q = np.sum(w * (est - mu) ** 2) / (k - 1)
    se_hk = np.sqrt(q / w.sum())
    tq = stats.t.ppf(0.975, k - 1)
    return mu, mu - tq * se_hk, mu + tq * se_hk, dl


def r15_hk():
    rows = []
    for name in ("full_a", "paired_b"):
        c = pd.read_csv(ev.RES / f"external_cycles_{name}.csv")
        for meas, e, v, back in (("AUROC", "logit_auroc", "var_logit_auroc", expit), ("O/E", "log_oe", "var_log_oe", np.exp)):
            mu, lo, hi, dl = hartung_knapp(c[e], c[v])
            rows.append({"arm": name, "measure": meas, "pooled": back(mu), "dl_ci_low": back(dl["ci95"][0]),
                         "dl_ci_high": back(dl["ci95"][1]), "hk_ci_low": back(lo), "hk_ci_high": back(hi),
                         "tau2": dl["tau2"], "i2": dl["i2"]})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "r15_hartung_knapp.csv", index=False, encoding="utf-8-sig")
    print(t.round(4).to_string())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for s in sys.argv[1:]:
        globals()[s]()
