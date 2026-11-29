"""추가 분석. 저장된 최종 모형·대치 자료를 쓰고, R5 기준선 모형만 새로 적합한다.

R5 기준선 모형: 나이(4절점 RCS)+성별+폐경만 넣은 로지스틱 회귀. 최종 모형과 같은 개발 대치자료(final_mice/train.npy,
   대치 10개)에서 적합하고, 검증 자료는 동결 MICE로 대치한 뒤 적용해 확률을 평균한다. 같은 대상자에서 최종 모형과 비교.
   개발 성능은 같은 대치자료에서 외측 폴드(outer_fold) 5겹 CV(대치는 개발 전체로 한 번 한 것이므로 참고값).
R6 2022년 임상검사기관 변경: KNHANES 2022-2023의 HbA1c·AST·ALT는 이용지침서(제9기) 연구자용 전환식(2022년 이후 자료 →
   이전 척도), 중성지방은 2005-2021 자료용 전환식(y=0.99x+11.94)의 역변환으로 이전 척도로 바꾼 뒤 Tier B 시간검증 재예측.
R7 성별+폐경 합산 SHAP: 폐경 '해당 없음'이 남성과 같아 두 변수의 SHAP 배분은 유일하지 않지만 합은 유일하다.
R8 TRIPOD+AI 22 공개용 계수표: 대치별 10개 최종 LR의 원척도 계수·절편·RCS 절점. 공개 계수로 계산한 확률이 저장 모형의
   예측과 같은지 검증한다.
결과: results/review2/
"""
import json

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

import evaluate as ev
import manuscript_outputs as mo
import mice_engine as me
import models as md
import pipeline as pl
import sensitivity as se

OUT = ev.RES / "review2"
BASE_FEATURES = ["age", "sex", "menopause"]
# 제9기(2022-2024) 원시자료 이용지침서 혈액검사 변수 주 1): 2022년 이후 자료 적용 전환식(연구자용)
CONVERT_2022 = {"hba1c": (1.034, -0.0448), "ast": (1.057, 1.8490), "alt": (1.091, -0.6364)}
TG_OLD_TO_NEW = (0.99, 11.94)  # 2005-2021 자료 적용 전환식(이전 → 2022 척도). 역변환해 2022-2023 값을 이전 척도로.


def holdout_imputed(arm, df, mice):
    x, appl = arm.matrix(df)
    return mice.transform(x, me.pid_keys(df["pid"]), appl)


# ----------------------------------------------------------------------------- R5
def r5_baseline():
    rows, dev_rows = [], []
    cols_of = lambda arm: [arm.features.index(v) for v in BASE_FEATURES]
    for k, name in enumerate(("full_a", "paired_b")):
        arm = pl.Arm(name)
        cols = cols_of(arm)
        train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
        mods = [se.fit_lr(BASE_FEATURES, np.asarray(train[m])[:, cols], arm.y) for m in range(train.shape[0])]
        # 개발: 같은 대치자료의 외측 폴드 5겹 CV
        fold = arm.dev["outer_fold"].to_numpy()
        oof = np.zeros(len(arm.dev))
        for f in range(1, 6):
            tr, te = fold != f, fold == f
            ps = []
            for m in range(train.shape[0]):
                xm = np.asarray(train[m])[:, cols]
                ps.append(se.fit_lr(BASE_FEATURES, xm[tr], arm.y[tr]).predict(xm[te]))
            oof[te] = np.mean(ps, axis=0)
        dm = ev.metrics(arm.y, oof)
        dev_rows.append({"arm": name, "n": len(arm.y), "events": int(arm.y.sum()), "cv_auroc": dm["auroc"],
                         "cv_scaled_brier": dm["scaled_brier"]})
        mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
        comparators = ("full_a",) if name == "full_a" else ("paired_a", "paired_b")
        for s, split in enumerate(("temporal", "external")):
            df = se.holdout(arm, split)
            xs = holdout_imputed(arm, df, mice)
            p_base = np.mean([mod.predict(xi[:, cols]) for mod, xi in zip(mods, xs)], axis=0)
            y = df["anemia"].to_numpy(int)
            for c in comparators:
                dc, _ = ev.load(c, split)
                p_final = dc.set_index("pid").loc[df["pid"], "selected"].to_numpy(float)
                r = se.summarize(y, p_final, p_base, None, ev.SEED + 900 + 10 * k + s)
                bm, fm = ev.metrics(y, p_base), ev.metrics(y, p_final)
                rows.append({"sample": name, "comparator": c, "split": split, "n": r["n"], "events": r["events"],
                             "baseline_auroc": r["main_auroc"], "baseline_auroc_ci_low": r["main_auroc_ci_low"],
                             "baseline_auroc_ci_high": r["main_auroc_ci_high"],
                             "final_auroc": r["sens_auroc"], "final_auroc_ci_low": r["sens_auroc_ci_low"],
                             "final_auroc_ci_high": r["sens_auroc_ci_high"],
                             "auroc_gain": r["auroc_diff"], "auroc_gain_ci_low": r["auroc_diff_ci_low"],
                             "auroc_gain_ci_high": r["auroc_diff_ci_high"], "delong_p": r["delong_p"],
                             "baseline_scaled_brier": bm["scaled_brier"], "final_scaled_brier": fm["scaled_brier"],
                             "baseline_oe": bm["oe_ratio"], "baseline_slope": bm["calibration_slope"],
                             "baseline_ici": bm["ici"]})
        pl.log(arm.run, "review2 R5 baseline model done")
    return pd.DataFrame(rows), pd.DataFrame(dev_rows)


# ----------------------------------------------------------------------------- R6
def r6_lab_change():
    arm = pl.Arm("paired_b")
    mods = joblib.load(arm.run / "models_selected.joblib")
    mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
    df = se.holdout(arm, "temporal")
    xs = holdout_imputed(arm, df, mice)
    p_main = np.mean([m.predict(x) for m, x in zip(mods, xs)], axis=0)
    p_saved = df["selected"].to_numpy(float)
    assert np.abs(p_main - p_saved).max() < 1e-9
    conv = df.copy()
    late = conv["year"] >= 2022
    for v, (a, b) in CONVERT_2022.items():
        conv.loc[late, v] = a * conv.loc[late, v] + b
    a, b = TG_OLD_TO_NEW
    conv.loc[late, "triglycerides"] = (conv.loc[late, "triglycerides"] - b) / a
    p_conv = np.mean([m.predict(x) for m, x in zip(mods, holdout_imputed(arm, conv, mice))], axis=0)
    y = df["anemia"].to_numpy(int)
    rows = []
    for label, keep in (("Temporal validation, all (2021-2023)", np.ones(len(df), bool)),
                        ("2022-2023 only", late.to_numpy())):
        r = se.summarize(y[keep], p_conv[keep], p_main[keep], None, ev.SEED + 950 + len(rows))
        rows.append({"sample": label, **r})
    # 검사값 평균의 연도별 변화(원자료와 전환 후)
    means = []
    full = pd.read_csv(pl.DATA / "paired_ab.csv.gz", low_memory=False)
    full = full[full["country"] == "KNHANES"]
    for yr, g in full.groupby("year"):
        row = {"year": int(yr), "n": len(g), "anemia_pct": 100 * g["anemia"].mean(), "hb_mean": g["hb"].mean()}
        for v in ("hba1c", "ast", "alt", "triglycerides"):
            row[f"{v}_raw_mean"] = g[v].mean()
            if yr >= 2022:
                c = conv.loc[conv["year"] == yr, v]
                row[f"{v}_converted_mean"] = c.mean()
        means.append(row)
    pl.log(arm.run, "review2 R6 2022 laboratory change done")
    return pd.DataFrame(rows), pd.DataFrame(means)


# ----------------------------------------------------------------------------- R7
def r7_sex_menopause():
    rows = []
    for name in ("full_a", "paired_b"):
        arm, mods, out = mo.compute_shap(name)
        js, jm = arm.features.index("sex"), arm.features.index("menopause")
        for split, d in out.items():
            phi = d["phi"]
            mean_abs = np.abs(phi).mean(axis=0)
            comb = np.abs(phi[:, js] + phi[:, jm]).mean()
            # 단위(체격 묶음 포함) 중 합산 값의 순위: 성별·폐경을 하나로 묶은 단위 목록에서
            units, members, phi_g = d["units"], d["members"], d["phi_g"]
            keep = [i for i, u in enumerate(units) if u not in ("sex", "menopause")]
            vals = {units[i]: np.abs(phi_g[:, i]).mean() for i in keep} | {"sex_menopause": comb}
            ranked = sorted(vals, key=vals.get, reverse=True)
            rows.append({"arm": name, "split": split, "sex": mean_abs[js], "menopause": mean_abs[jm],
                         "sex_plus_menopause": comb, "rank_combined": ranked.index("sex_menopause") + 1,
                         "top5": "; ".join(f"{u} {vals[u]:.3f}" for u in ranked[:5])})
        # 국가 간 순위 상관(성별+폐경 묶음 기준)
        def unit_vals(d):
            units, phi_g = d["units"], d["phi_g"]
            v = {u: np.abs(phi_g[:, i]).mean() for i, u in enumerate(units) if u not in ("sex", "menopause")}
            v["sex_menopause"] = np.abs(d["phi"][:, js] + d["phi"][:, jm]).mean()
            return v
        a, b = unit_vals(out["development"]), unit_vals(out["external"])
        ks = sorted(a)
        rows[-1]["spearman_dev_vs_external_grouped"] = spearmanr([a[k] for k in ks], [b[k] for k in ks])[0]
        pl.log(arm.run, "review2 R7 sex+menopause SHAP done")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- R8
def term_names(mod, features):
    names = []
    for j, v in enumerate(features):
        if v in mod.levels:
            for lv in mod.levels[v][1:]:
                if v == "menopause" and "sex" not in features:  # 3수준 성별·폐경 변수
                    lab = {0: "premenopausal woman", 1: "postmenopausal woman"}.get(lv, "man")
                    code = 2 if lv == me.STRUCTURAL else lv
                    names.append(("sex_menopause", f"sex_menopause = {code}: {lab}"))
                    continue
                lab = "not applicable" if (v in pl.STRUCT and lv == me.STRUCTURAL) else mo.LEVELS[v][lv]
                names.append((v, f"{v} = {lv}: {lab}"))
        else:
            k = len(mod.knots[j])
            names.append((v, f"{v} (linear)"))
            names += [(v, f"{v} (spline term {i})") for i in range(1, k - 1)]
    return names


def raw_coefficients(mod):
    b = mod.est.coef_[0] / mod.scale
    b0 = mod.est.intercept_[0] - np.sum(mod.est.coef_[0] * mod.center / mod.scale)
    return b0, b


def score_from_table(x, features, knots, b0, b, levels):
    """공개 표의 값만으로 확률 계산(검증용, models.Model과 독립 구현)."""
    cols = []
    for j, v in enumerate(features):
        if v in levels:
            cols += [(x[:, j] == lv).astype(float) for lv in levels[v][1:]]
        else:
            cols += md.rcs_basis(x[:, j], knots[v])
    return expit(b0 + np.column_stack(cols) @ b)


def r8_coefficients():
    sheets, checks = {}, []
    for name, tier in (("full_a", "Tier A"), ("paired_b", "Tier B")):
        arm = pl.Arm(name)
        # 공개 계수는 성별·폐경 3수준 모형(recode_sex_menopause.py): 저장 모형과 예측이 같고 계수가 유일함
        rec = joblib.load(arm.run / "models_selected_3level.joblib")
        mods, feats = rec["models"], rec["features"]
        keep = [arm.features.index(v) for v in feats]
        names = term_names(mods[0], feats)
        coef = {"Term": ["Intercept"] + [n for _, n in names], "Predictor": [""] + [v for v, _ in names]}
        knot_rows = []
        for m, mod in enumerate(mods, 1):
            assert term_names(mod, feats) == names
            b0, b = raw_coefficients(mod)
            coef[f"Model {m}"] = np.r_[b0, b]
            for j, v in enumerate(feats):
                if v not in mod.levels:
                    kn = mod.knots[j]
                    assert len(kn) == 4
                    knot_rows.append({"Model": m, "Predictor": v, "Unit": mo.UNIT.get(v, ""),
                                      **{f"Knot {i + 1}": kn[i] for i in range(4)}})
        sheets[f"{tier} coefficients"] = pd.DataFrame(coef)
        sheets[f"{tier} knots"] = pd.DataFrame(knot_rows)
        # 검증: 공개 계수·절점으로 계산한 확률 = 저장 모형 예측(시간·외부검증 대치자료)
        mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
        kn_df = sheets[f"{tier} knots"]
        for split in ("temporal", "external"):
            df = se.holdout(arm, split)
            xs = holdout_imputed(arm, df, mice)
            ps = []
            for m, (mod, xi) in enumerate(zip(mods, xs), 1):
                kd = {r.Predictor: np.array([r[f"Knot {i}"] for i in range(1, 5)])
                      for _, r in kn_df[kn_df["Model"] == m].iterrows()}
                cm = sheets[f"{tier} coefficients"][f"Model {m}"].to_numpy()
                ps.append(score_from_table(xi[:, keep], feats, kd, cm[0], cm[1:], mod.levels))
            p_tab = np.mean(ps, axis=0)
            p_3 = np.mean([mod.predict(xi[:, keep]) for mod, xi in zip(mods, xs)], axis=0)
            diff = np.abs(p_tab - p_3).max()
            diff_saved = np.abs(p_tab - df["selected"].to_numpy(float)).max()
            checks.append({"arm": name, "split": split, "n": len(df), "max_abs_diff": diff,
                           "max_abs_diff_vs_study_predictions": diff_saved})
            assert diff < 1e-6 and diff_saved < 1e-4, (name, split, diff, diff_saved)
        pl.log(arm.run, "review2 R8 coefficient table verified")
    return sheets, pd.DataFrame(checks)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r5, r5dev = r5_baseline()
    r5.to_csv(OUT / "r5_baseline_model.csv", index=False)
    r5dev.to_csv(OUT / "r5_baseline_development_cv.csv", index=False)
    r6, r6m = r6_lab_change()
    r6.to_csv(OUT / "r6_lab_change_2022.csv", index=False)
    r6m.to_csv(OUT / "r6_lab_means_by_year.csv", index=False)
    r7 = r7_sex_menopause()
    r7.to_csv(OUT / "r7_sex_menopause_shap.csv", index=False)
    sheets, checks = r8_coefficients()
    checks.to_csv(OUT / "r8_coefficient_check.csv", index=False)
    joblib.dump(sheets, OUT / "r8_coefficient_sheets.joblib")
    print("done")


if __name__ == "__main__":
    main()
