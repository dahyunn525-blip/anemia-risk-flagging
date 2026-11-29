"""원고 검토 의견에 따른 추가 분석 4개. 모형을 다시 학습하지 않고(4번 공선성만 최종 LR 규격 재적합) 저장된 결과를 쓴다.

R1 임신 상태 민감도: NHANES 외부검증에서 공개자료로 비임신을 확인할 수 없는 45-59세 여성을 빼고 저장된 예측을 다시 평가.
R2 모형 선택 근거: 외측 5개 폴드와 최종 모형의 내측 CV log-loss·AUROC(LR 수렴 수정 후 기록, runs/<arm>/lrfix/*.json).
R3 체격 변수 공선성: 최종 LR 규격에서 BMI를 빼거나(체중·키 유지) 체중·키를 빼고(BMI 유지) 같은 개발 대치자료로 재적합.
    비교 기준은 sensitivity.py와 같은 완전 수렴 주 모형. 설계행렬 조건수와 개인 예측 변화도 보고.
R4 국가 구분(membership) 모형: 변수별 단변수 AUROC·표준화 평균차, 전체 모형의 permutation importance, NHANES 회차별 AUROC.
결과: results/review/
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split

import evaluate as ev
import mice_engine as me
import pipeline as pl
import sensitivity as se

OUT = ev.RES / "review"
ARMS = ("full_a", "paired_b")


def thresholds(arm):
    v = json.load(open(ev.RES / f"validation_{arm}.json"))
    return v["external/overall/selected"]["classification"]["sensitivity_80"]["threshold"]["estimate"]


def perf(y, p, t, seed):
    m = ev.metrics(y, p)
    c = ev.classification(y, p, t)
    reps = ev.iid_boot(lambda i: ev.metrics(y[i], p[i], full=False)["auroc"], len(y), seed)
    lo, hi = ev.ci(reps)
    return {"n": len(y), "events": int(y.sum()), "auroc": m["auroc"], "auroc_ci_low": lo, "auroc_ci_high": hi,
            "oe_ratio": m["oe_ratio"], "calibration_slope": m["calibration_slope"], "ici": m["ici"],
            "sensitivity": c["sensitivity"], "specificity": c["specificity"], "npv": c["npv"]}


# ----------------------------------------------------------------------------- R1
def r1_pregnancy():
    rows = []
    for k, arm in enumerate(ARMS):
        df, _ = ev.load(arm, "external")
        y, p, t = df["anemia"].to_numpy(int), df["selected"].to_numpy(float), thresholds(arm)
        drop = ((df["sex"] == 2) & df["age"].between(45, 59)).to_numpy()
        for label, keep in (("All NHANES participants (main analysis)", np.ones(len(df), bool)),
                            ("Excluding women aged 45-59 years", ~drop)):
            rows.append({"arm": arm, "sample": label, "excluded": int((~keep).sum()),
                         **perf(y[keep], p[keep], t, ev.SEED + 800 + k)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- R2
def r2_selection():
    rows = []
    for arm in ("full_a", "paired_a", "paired_b"):
        for label in ["outer1", "outer2", "outer3", "outer4", "outer5", "final"]:
            s = json.load(open(pl.RUNS / arm / "lrfix" / f"{label}.json"))["selection"]
            comp = s["comparison"]
            low = s["lowest_log_loss_model"]
            for model, v in comp.items():
                rows.append({"arm": arm, "fold": label, "model": model, "inner_cv_log_loss": v["log_loss"],
                             "inner_cv_auroc": v["auroc"], "lowest_log_loss": model == low,
                             "auroc_gap_to_lowest_log_loss": comp[low]["auroc"] - v["auroc"],
                             "selected": model == s["new_selected"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- R3
def cond_number(mod, x):
    m = mod._matrix(x)
    m = (m - mod.center) / mod.scale
    return float(np.linalg.cond(m))


def r3_collinearity():
    rows, conds = [], []
    for k, name in enumerate(ARMS):
        arm = pl.Arm(name)
        mods_ref, mice, ref = se.reference(arm)
        train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
        conds.append({"arm": name, "variant": "Main (weight, height, BMI)",
                      "condition_number": cond_number(mods_ref[0], np.asarray(train[0]))})
        for variant, dropped in (("Without BMI (weight and height kept)", ["bmi"]),
                                 ("Without weight and height (BMI kept)", ["weight", "height"])):
            keep_cols = [j for j, v in enumerate(arm.features) if v not in dropped]
            feats = [arm.features[j] for j in keep_cols]
            mods = [se.fit_lr(feats, np.asarray(train[m])[:, keep_cols], arm.y) for m in range(train.shape[0])]
            conds.append({"arm": name, "variant": variant,
                          "condition_number": cond_number(mods[0], np.asarray(train[0])[:, keep_cols])})
            for s, split in enumerate(("temporal", "external")):
                df = se.holdout(arm, split)
                x, appl = arm.matrix(df)
                xs = mice.transform(x, me.pid_keys(df["pid"]), appl)
                p_s = np.mean([mod.predict(xi[:, keep_cols]) for mod, xi in zip(mods, xs)], axis=0)
                p_m = ref[split].loc[df["pid"]].to_numpy()
                y = df["anemia"].to_numpy(int)
                d = np.abs(p_s - p_m)
                rows.append({"arm": name, "variant": variant, "split": split,
                             "abs_diff_median": float(np.median(d)), "abs_diff_p95": float(np.percentile(d, 95)),
                             "abs_diff_max": float(d.max()),
                             **se.summarize(y, p_s, p_m, None, ev.SEED + 850 + 10 * k + s)})
            pl.log(arm.run, f"review R3 collinearity {variant} done")
    return pd.DataFrame(rows), pd.DataFrame(conds)


# ----------------------------------------------------------------------------- R4
def smd(a, b):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (b.mean() - a.mean()) / s if s > 0 else np.nan


def r4_membership():
    drivers, cycles = [], []
    for k, arm in enumerate(ARMS):
        frame = pd.read_csv(ev.HERE / "data" / f"{ev.ARMS[arm]}.csv.gz", low_memory=False)
        feats = ev.MAN["tier_a"] + (ev.MAN["tier_b_add"] if arm == "paired_b" else [])
        frame = frame[frame["split"].isin(["development", "external"])].reset_index(drop=True)
        X = frame[feats].to_numpy(float)
        z = (frame["split"] == "external").to_numpy(int)
        xtr, xte, ztr, zte = train_test_split(X, z, test_size=0.3, stratify=z, random_state=ev.SEED)
        hgb = HistGradientBoostingClassifier(random_state=ev.SEED).fit(xtr, ztr)
        auc_te = roc_auc_score(zte, hgb.predict_proba(xte)[:, 1])
        pi = permutation_importance(hgb, xte, zte, scoring="roc_auc", n_repeats=5, random_state=ev.SEED, n_jobs=4)
        for j, v in enumerate(feats):
            ok = ~np.isnan(X[:, j])
            u = roc_auc_score(z[ok], X[ok, j]) if ok.sum() and len(np.unique(X[ok, j])) > 1 else np.nan
            drivers.append({"arm": arm, "variable": v, "univariable_auroc": max(u, 1 - u),
                            "smd_nhanes_minus_knhanes": smd(X[z == 0, j], X[z == 1, j]),
                            "missing_pct_knhanes": 100 * np.isnan(X[z == 0, j]).mean(),
                            "missing_pct_nhanes": 100 * np.isnan(X[z == 1, j]).mean(),
                            "permutation_auroc_drop": pi.importances_mean[j],
                            "membership_auroc_holdout": auc_te})
        dev = frame["split"] == "development"
        for c in sorted(frame.loc[~dev, "period"].astype(str).unique()):
            sub = frame[dev | (frame["period"].astype(str) == c)]
            zz = (sub["split"] == "external").to_numpy(int)
            pp = cross_val_predict(HistGradientBoostingClassifier(random_state=ev.SEED), sub[feats].to_numpy(float),
                                   zz, cv=5, method="predict_proba")[:, 1]
            cycles.append({"arm": arm, "nhanes_cycle": c, "n_nhanes": int(zz.sum()),
                           "membership_auroc": roc_auc_score(zz, pp)})
    return pd.DataFrame(drivers), pd.DataFrame(cycles)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r1_pregnancy().to_csv(OUT / "r1_pregnancy_sensitivity.csv", index=False, encoding="utf-8-sig")
    print("R1 done", flush=True)
    r2_selection().to_csv(OUT / "r2_model_selection.csv", index=False, encoding="utf-8-sig")
    print("R2 done", flush=True)
    d, c = r4_membership()
    d.to_csv(OUT / "r4_membership_drivers.csv", index=False, encoding="utf-8-sig")
    c.to_csv(OUT / "r4_membership_by_cycle.csv", index=False, encoding="utf-8-sig")
    print("R4 done", flush=True)
    r, _ = r3_collinearity()
    r.to_csv(OUT / "r3_collinearity.csv", index=False, encoding="utf-8-sig")
    r3_conditions().to_csv(OUT / "r3_condition_numbers.csv", index=False, encoding="utf-8-sig")
    print("R3 done", flush=True)


def r3_conditions():
    """설계행렬 조건수: 어떤 변수가 거의 특이한 행렬을 만드는지 확인(대치 1번째 자료).
    폐경의 '해당 없음' 범주는 남성과 같아 성별과 정확히 공선이다."""
    rows = []
    for name in ARMS:
        arm = pl.Arm(name)
        x0 = np.asarray(np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")[0])
        for label, drop in (("Main model", []), ("Without menopausal status", ["menopause"]),
                            ("Without BMI", ["bmi"]), ("Without weight and height", ["weight", "height"]),
                            ("Without menopausal status and BMI", ["menopause", "bmi"])):
            keep = [j for j, v in enumerate(arm.features) if v not in drop]
            mod = se.fit_lr([arm.features[j] for j in keep], x0[:, keep], arm.y)
            rows.append({"arm": name, "design": label, "columns": len(mod.center),
                         "condition_number": cond_number(mod, x0[:, keep])})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
