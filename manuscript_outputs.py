"""논문 결과용 표·그림(BMC 원고 형식 참고).

출력: results/manuscript/
  Table1~5 (Tables.docx), ROC 곡선, SHAP beeswarm, 변수중요도 막대그래프, 모형별 AUROC 막대그래프.

SHAP: 최종 모형(세 분석군 모두 로지스틱, 연속형 4절점 RCS)의 정확한 선형 SHAP(로그오즈 척도).
배경 = 개발 자료(표준화 설계행렬의 훈련 평균이 0이므로 열별 SHAP = z × 계수). 원-핫·스플라인 열은
원 변수별로 합하고, 대치 10개 각각의 모형·완성 자료에서 구한 값을 평균했다.
모형을 다시 학습하지 않는다(저장된 models_selected.joblib, mice.joblib, 예측 파일만 사용).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

import evaluate as ev
import mice_engine as me
import models as md
import pipeline as pl

OUT = ev.RES / "manuscript"
B = 1000
TIERS = {"full_a": "Tier A (nonlaboratory)", "paired_b": "Tier B (+ laboratory)"}
MODELS = ["lr", "elastic", "rf", "xgb", "lgbm", "mlp"]
MODEL_LABEL = {"lr": "Logistic regression (RCS)", "elastic": "Elastic net", "rf": "Random forest",
               "xgb": "XGBoost", "lgbm": "LightGBM", "mlp": "Multilayer perceptron"}
# Okabe-Ito colorblind-safe palette
MODEL_COLOR = {"lr": "#000000", "elastic": "#56B4E9", "rf": "#009E73", "xgb": "#E69F00",
               "lgbm": "#D55E00", "mlp": "#0072B2"}
SPLIT_LABEL = {"development": "KNHANES 2013-2020 (development)", "temporal": "KNHANES 2021-2023 (temporal validation)",
               "external": "NHANES 2011-2018, 2021-2023 (external validation)"}

LABEL = {
    "age": "Age", "sex": "Sex", "education": "Educational level", "income": "Household income",
    "marital": "Marital status", "height": "Height", "weight": "Weight", "bmi": "BMI", "waist": "Waist circumference",
    "sbp": "Systolic BP", "dbp": "Diastolic BP", "smoking": "Smoking status", "alcohol": "Alcohol consumption",
    "sleep": "Sleep duration", "hypertension_history": "Hypertension", "diabetes_history": "Diabetes",
    "dyslipidemia_history": "Dyslipidemia", "kidney_history": "Chronic kidney disease",
    "menopause": "Menopausal status", "parity": "Parity", "fasting_glucose": "Fasting glucose",
    "triglycerides": "Triglycerides", "hba1c": "HbA1c", "total_cholesterol": "Total cholesterol",
    "hdl": "HDL cholesterol", "ast": "AST", "alt": "ALT", "egfr": "eGFR", "bun": "BUN"}
UNIT = {"age": "years", "height": "cm", "weight": "kg", "bmi": "kg/m²", "waist": "cm", "sbp": "mmHg", "dbp": "mmHg",
        "sleep": "h/day", "fasting_glucose": "mg/dL", "triglycerides": "mg/dL", "hba1c": "%",
        "total_cholesterol": "mg/dL", "hdl": "mg/dL", "ast": "U/L", "alt": "U/L", "egfr": "mL/min/1.73 m²",
        "bun": "mg/dL"}
LEVELS = {
    "sex": {1: "Male", 2: "Female"},
    "education": {0: "Below high school", 1: "High school", 2: "Some college", 3: "Bachelor's or higher"},
    "income": {1: "Q1 (lowest)", 2: "Q2", 3: "Q3", 4: "Q4 (highest)"},
    "marital": {0: "Married/partnered", 1: "Separated/widowed/divorced", 2: "Never married"},
    "smoking": {0: "Never", 1: "Former", 2: "Current"},
    "alcohol": {0: "None in past year", 1: "<1 per month", 2: "≥1 per month"},
    "menopause": {0: "Premenopausal", 1: "Postmenopausal"},
    "parity": {0: "No", 1: "Yes"},
}
for v in ("hypertension_history", "diabetes_history", "dyslipidemia_history", "kidney_history"):
    LEVELS[v] = {0: "No", 1: "Yes"}
DOMAIN = {"age": "Demographic", "sex": "Demographic", "education": "Socioeconomic", "income": "Socioeconomic",
          "marital": "Socioeconomic", "height": "Anthropometric", "weight": "Anthropometric",
          "bmi": "Anthropometric", "waist": "Anthropometric", "sbp": "Blood pressure", "dbp": "Blood pressure",
          "smoking": "Lifestyle", "alcohol": "Lifestyle", "sleep": "Lifestyle",
          "hypertension_history": "Comorbidity", "diabetes_history": "Comorbidity",
          "dyslipidemia_history": "Comorbidity", "kidney_history": "Comorbidity",
          "menopause": "Reproductive (women)", "parity": "Reproductive (women)"}
for v in pl.MAN["tier_b_add"]:
    DOMAIN[v] = "Laboratory (Tier B)"
DOMAIN_COLOR = {"Demographic": "#0072B2", "Socioeconomic": "#56B4E9", "Anthropometric": "#009E73",
                "Blood pressure": "#F0E442", "Lifestyle": "#E69F00", "Comorbidity": "#CC79A7",
                "Reproductive (women)": "#999999", "Laboratory (Tier B)": "#D55E00"}
from matplotlib.colors import LinearSegmentedColormap
SHAP_CMAP = LinearSegmentedColormap.from_list("okabe_ito_bw", ["#0072B2", "#CC79A7", "#D55E00"])
DESCRIPTION = {
    "age": "Age at survey", "sex": "Biological sex", "education": "Highest completed education",
    "income": "Household income quartile (within country)", "marital": "Marital status",
    "height": "Measured height", "weight": "Measured weight", "bmi": "Body mass index",
    "waist": "Measured waist circumference", "sbp": "Mean of valid systolic readings",
    "dbp": "Mean of valid diastolic readings", "smoking": "Lifetime ≥100 cigarettes and current use",
    "alcohol": "Drinking frequency in past year", "sleep": "Usual daily sleep duration",
    "hypertension_history": "Physician-diagnosed hypertension", "diabetes_history": "Physician-diagnosed diabetes",
    "dyslipidemia_history": "Physician-diagnosed dyslipidemia",
    "kidney_history": "Physician-diagnosed chronic kidney disease",
    "menopause": "Natural menopause (women only)", "parity": "Ever given birth (women aged 20-59 years)",
    "fasting_glucose": "Fasting plasma glucose", "triglycerides": "Serum triglycerides", "hba1c": "Glycated hemoglobin",
    "total_cholesterol": "Serum total cholesterol", "hdl": "HDL cholesterol", "ast": "Aspartate aminotransferase",
    "alt": "Alanine aminotransferase", "egfr": "CKD-EPI 2021 creatinine equation", "bun": "Blood urea nitrogen"}


# 체격 묶음: BMI = 체중/키²라 세 변수의 SHAP가 서로 상쇄되므로 합산해 하나의 단위로 제시(색 = BMI)
# 성별·폐경 묶음: 폐경 '해당 없음' = 남성이라 두 변수는 하나의 3수준 변수(남성/폐경 전/폐경 후)와 같다.
# 가산 모형에서 두 SHAP의 합이 3수준 변수의 SHAP이며 유일하다(색 = 폐경 상태, 남성은 해당 없음 회색).
LABEL["body_size"] = "Body size (weight, height, BMI)"
DOMAIN["body_size"] = "Anthropometric"
LABEL["sex_menopause"] = "Sex and menopausal status"
DOMAIN["sex_menopause"] = DOMAIN.get("sex", "Demographic")
COLOR_BY = {"body_size": "bmi", "sex_menopause": "menopause"}
DISPLAY_GROUPS = {"sex_menopause": ("sex", "menopause"), "body_size": ("weight", "height", "bmi")}


def units(features, groups=DISPLAY_GROUPS):
    """표시 단위: 묶음은 하나로(첫 구성원 자리), 나머지는 변수 하나씩. [(단위 이름, [변수들])]."""
    out, seen = [], set()
    for v in features:
        g = next((n for n, mem in groups.items() if v in mem), None)
        if g is None:
            out.append((v, [v]))
        elif g not in seen:
            seen.add(g)
            out.append((g, [u for u in features if u in groups[g]]))
    return out


def group_shap(features, phi, raw, groups=DISPLAY_GROUPS):
    """변수별 SHAP → 단위별 SHAP(묶음은 합). 값 색칠용 원자료는 묶음의 대표 변수."""
    us = units(list(features), groups)
    col = {v: j for j, v in enumerate(features)}
    phi_g = np.column_stack([phi[:, [col[v] for v in mem]].sum(axis=1) for _, mem in us])
    raw_g = np.column_stack([raw[:, col[COLOR_BY.get(u, mem[0])]] for u, mem in us])
    return [u for u, _ in us], [mem for _, mem in us], phi_g, raw_g


def label(v, unit=False):
    return f"{LABEL[v]} ({UNIT[v]})" if unit and v in UNIT else LABEL[v]


# ----------------------------------------------------------------------------- 그림 공통
def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Sans"], "mathtext.fontset": "stix", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    return plt


def outcome(arm, split):
    df, _ = ev.load(arm, split)
    return df


# ----------------------------------------------------------------------------- SHAP
def _groups(mod, features, x1):
    widths = []
    for j, v in enumerate(features):
        widths.append(len(mod.levels[v]) - 1 if v in mod.levels else len(md.rcs_basis(x1[:, j], mod.knots[j])))
    return np.cumsum([0] + widths)


def shap_values(mods, xs, features):
    """대치별 모형·완성 자료 쌍에서 변수별 SHAP(로그오즈)을 구해 평균. 확률 재현 검증용 예측도 반환."""
    phis, base, prob = [], [], []
    for mod, xi in zip(mods, xs):
        z = (mod._matrix(xi) - mod.center) / mod.scale
        col = z * mod.est.coef_[0]
        cut = _groups(mod, features, xi[:1])
        assert cut[-1] == col.shape[1]
        phis.append(np.column_stack([col[:, a:b].sum(axis=1) for a, b in zip(cut[:-1], cut[1:])]))
        base.append(mod.est.intercept_[0])
        prob.append(mod.predict(xi))
    return np.mean(phis, axis=0), float(np.mean(base)), np.mean(prob, axis=0)


def compute_shap(arm_name):
    arm = pl.Arm(arm_name)
    mods = joblib.load(arm.run / "models_selected.joblib")
    info = json.loads((arm.run / "model.json").read_text(encoding="utf-8"))
    assert info["selected"] == "lr" and all(m.name == "lr" for m in mods)
    mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
    out = {}
    train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
    xs = [np.asarray(train[m]) for m in range(len(mods))]
    phi, base, _ = shap_values(mods, xs, arm.features)
    out["development"] = dict(phi=phi, base=base, raw=arm.dev[arm.features].to_numpy(float),
                              y=arm.y, xs=None)
    for split in ("temporal", "external"):
        frame = arm.holdout_predictors(split)
        x, appl = arm.matrix(frame)
        xs = mice.transform(x, me.pid_keys(frame["pid"]), appl)
        phi, base, prob = shap_values(mods, xs, arm.features)
        df = outcome(arm_name, split).set_index("pid").loc[frame["pid"]]
        diff = np.abs(prob - df["selected"].to_numpy()).max()
        assert diff < 1e-9, f"{arm_name} {split} prediction mismatch {diff}"
        out[split] = dict(phi=phi, base=base, raw=frame[arm.features].to_numpy(float),
                          y=df["anemia"].to_numpy(int), xs=xs, prob=prob)
        print(f"  SHAP {arm_name} {split}: n={len(frame)}, prediction check max diff {diff:.1e}", flush=True)
    for dd in out.values():
        dd["units"], dd["members"], dd["phi_g"], dd["raw_g"] = group_shap(arm.features, dd["phi"], dd["raw"])
        assert np.allclose(dd["phi_g"].sum(axis=1), dd["phi"].sum(axis=1))
    return arm, mods, out


def permutation_importance(arm, mods, d, seed, repeats=5):
    """시간검증 자료에서 단위 하나(체격 묶음은 세 변수를 같은 순열로)를 섞었을 때 AUROC 감소(대치 10개에 같은 순열 적용)."""
    rng = np.random.default_rng(seed)
    base_auc = roc_auc_score(d["y"], d["prob"])
    rows = []
    for v, mem in zip(d["units"], d["members"]):
        j = [arm.features.index(x) for x in mem]
        drops = []
        for _ in range(repeats):
            perm = rng.permutation(len(d["y"]))
            p = []
            for mod, xi in zip(mods, d["xs"]):
                xp = xi.copy()
                xp[:, j] = xi[perm][:, j]
                p.append(mod.predict(xp))
            drops.append(base_auc - roc_auc_score(d["y"], np.mean(p, axis=0)))
        rows.append({"variable": v, "auroc_drop_mean": np.mean(drops), "auroc_drop_sd": np.std(drops, ddof=1)})
    return pd.DataFrame(rows)


def beeswarm_panel(ax, phi, raw, features, title, seed, n_plot=5000, max_display=30):
    import shap
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(phi), size=min(n_plot, len(phi)), replace=False)
    order = np.argsort(-np.abs(phi).mean(axis=0))
    names = [label(v) + (f" [color = {LABEL[COLOR_BY[v]]}]" if v in COLOR_BY else "") for v in features]
    expl = shap.Explanation(values=phi[idx], data=raw[idx], feature_names=names)
    shap.plots.beeswarm(expl, max_display=max_display, order=order, ax=ax, show=False, plot_size=None,
                        s=6, alpha=0.6, color_bar=True, color=SHAP_CMAP)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("SHAP value (log-odds)\n(positive = higher predicted anemia risk)")


def fig_beeswarm(shaps, split, plt):
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5))
    for k, (ax, (arm, (a, _, d))) in enumerate(zip(axes, shaps.items())):
        dd = d[split]
        beeswarm_panel(ax, dd["phi_g"], dd["raw_g"], dd["units"], f"({'AB'[k]})  {TIERS[arm]}", ev.SEED + k)
    fig.tight_layout(w_pad=4)
    name = f"Fig_SHAP_beeswarm_{split}.png"
    fig.savefig(OUT / name)
    plt.close(fig)
    return name


def importance_table(shaps, grouped=True):
    rows = []
    for arm, (a, _, d) in shaps.items():
        for split, dd in d.items():
            if grouped:
                phi, names = dd["phi_g"], dd["units"]
            else:  # 체격 세 변수는 따로, 성별·폐경은 하나의 3수준 변수
                names, _, phi, _ = group_shap(a.features, dd["phi"], dd["raw"],
                                              {"sex_menopause": DISPLAY_GROUPS["sex_menopause"]})
            imp = np.abs(phi).mean(axis=0)
            rank = (-imp).argsort().argsort() + 1
            for v, s, r in zip(names, imp, rank):
                rows.append({"arm": arm, "split": split, "variable": v, "label": LABEL[v], "domain": DOMAIN[v],
                             "mean_abs_shap": s, "rank": int(r)})
    return pd.DataFrame(rows)


def fig_importance(imp, split, plt, name=None):
    from matplotlib.patches import Patch
    sub = imp[imp["split"] == split]
    n_a, n_b = (sub["arm"] == "full_a").sum(), (sub["arm"] == "paired_b").sum()
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.28 * max(n_a, n_b) + 2.2))
    for k, (ax, arm) in enumerate(zip(axes, TIERS)):
        t = sub[sub["arm"] == arm].sort_values("mean_abs_shap")
        ax.barh(t["label"], t["mean_abs_shap"], color=[DOMAIN_COLOR[x] for x in t["domain"]], height=0.7)
        for yy, val in enumerate(t["mean_abs_shap"]):
            ax.text(val, yy, f" {val:.3f}", va="center", fontsize=7.5)
        ax.set_title("AB"[k], loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean |SHAP value| (log-odds)")
        ax.set_xlim(0, t["mean_abs_shap"].max() * 1.15)
        ax.grid(axis="x", alpha=0.3)
        ax.set_ylim(-0.6, len(t) - 0.4)
    used = [d for d in DOMAIN_COLOR if d in set(sub["domain"])]
    fig.legend([Patch(color=DOMAIN_COLOR[d]) for d in used], used, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=3)
    name = name or f"Fig_importance_bar_{split}.png"
    fig.savefig(OUT / name)
    plt.close(fig)
    return name


def fig_importance_country(imp, plt):
    """KNHANES(시간검증) vs NHANES(외부검증) 평균 |SHAP| 비교."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 9.5))
    notes = {}
    for k, (ax, arm) in enumerate(zip(axes, TIERS)):
        kn = imp[(imp["arm"] == arm) & (imp["split"] == "temporal")].set_index("variable")
        us = imp[(imp["arm"] == arm) & (imp["split"] == "external")].set_index("variable")
        order = kn["mean_abs_shap"].sort_values().index
        yy = np.arange(len(order))
        ax.barh(yy + 0.2, kn.loc[order, "mean_abs_shap"], height=0.4, color="#0072B2", label="KNHANES 2021-2023")
        ax.barh(yy - 0.2, us.loc[order, "mean_abs_shap"], height=0.4, color="#E69F00", label="NHANES")
        ax.set_yticks(yy, [LABEL[v] for v in order])
        rho = stats.spearmanr(kn.loc[order, "mean_abs_shap"], us.loc[order, "mean_abs_shap"]).statistic
        notes[arm] = rho
        ax.set_title("AB"[k], loc="left", fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean |SHAP value| (log-odds)")
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "Fig_importance_KNHANES_vs_NHANES.png")
    plt.close(fig)
    return notes


# ----------------------------------------------------------------------------- ROC
def roc_band(y, p, idx_list, grid):
    tprs = []
    for idx in idx_list:
        f, t, _ = roc_curve(y[idx], p[idx])
        tprs.append(np.interp(grid, f, t))
    return np.percentile(tprs, [2.5, 97.5], axis=0)


def strat_boot(y, seed, b=B):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(b)]


def fig_roc(split, plt, tuned):
    grid = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    summary = []
    for k, (ax, arm) in enumerate(zip(axes, TIERS)):
        df = outcome(arm, split)
        y = df["anemia"].to_numpy(int)
        boots = strat_boot(y, ev.SEED + 11 * k + (0 if split == "temporal" else 5))
        for m in MODELS:
            p = df[m].to_numpy(float)
            auc = roc_auc_score(y, p)
            aucs = [roc_auc_score(y[i], p[i]) for i in boots]
            lo, hi = np.percentile(aucs, [2.5, 97.5])
            summary.append({"arm": arm, "split": split, "model": m, "auroc": auc, "ci_low": lo, "ci_high": hi})
            band = roc_band(y, p, boots, grid)
            sel = m == "lr"
            f, t, _ = roc_curve(y, p)
            tag = ("★ " if sel else "") + MODEL_LABEL[m] + ("" if tuned[arm][m] else "†")
            ax.plot(f, t, color=MODEL_COLOR[m], lw=2.6 if sel else 1.3, zorder=5 if sel else 3,
                    label=f"{tag} (AUROC {auc:.3f})")
            ax.fill_between(grid, band[0], band[1], color=MODEL_COLOR[m], alpha=0.10, lw=0)
        ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
        ax.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), xlabel="False positive rate (1 − specificity)",
               ylabel="True positive rate (sensitivity)")
        ax.set_title("AB"[k], loc="left", fontsize=13, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout(w_pad=3)
    name = f"Fig_ROC_{split}.png"
    fig.savefig(OUT / name)
    plt.close(fig)
    return name, summary


# ----------------------------------------------------------------------------- 모형별 AUROC 막대그래프
def nested_auc(arm, seed):
    """바깥 폴드 예측을 모아 모형별 AUROC(최종 모형과 같은 조율 여부의 열 사용) + 부트스트랩 CI."""
    run = ev.RUNS / arm / "checkpoints"
    pred = pd.concat([pd.read_csv(run / f"outer{k}_outer_predictions.csv") for k in range(1, 6)])
    y = pred[["pid"]].merge(pl.Arm(arm).dev[["pid", "anemia"]], on="pid", how="left")["anemia"].to_numpy(int)
    boots = strat_boot(y, seed)
    rows = []
    for m in MODELS:
        col = f"tuned_{m}" if f"tuned_{m}" in pred else f"fixed_{m}"
        p = pred[col].to_numpy(float)
        aucs = [roc_auc_score(y[i], p[i]) for i in boots]
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        rows.append({"arm": arm, "split": "nested_cv", "model": m, "auroc": roc_auc_score(y, p),
                     "ci_low": lo, "ci_high": hi, "source_column": col})
    return rows


def fig_auc_bars(auc, plt, tuned):
    stages = [("nested_cv", "Development\n(nested CV)"), ("temporal", "Temporal\n(KNHANES 2021-2023)"),
              ("external", "External\n(NHANES)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    w = 0.13
    for k, (ax, arm) in enumerate(zip(axes, TIERS)):
        for i, m in enumerate(MODELS):
            t = auc[(auc["arm"] == arm) & (auc["model"] == m)].set_index("split").loc[[s for s, _ in stages]]
            x = np.arange(len(stages)) + (i - 2.5) * w
            ax.bar(x, t["auroc"], w * 0.92, color=MODEL_COLOR[m], edgecolor="black" if m == "lr" else "none",
                   lw=1.2, label=("★ " if m == "lr" else "") + MODEL_LABEL[m] + ("" if tuned[arm][m] else "†"))
            ax.errorbar(x, t["auroc"], yerr=[t["auroc"] - t["ci_low"], t["ci_high"] - t["auroc"]], fmt="none",
                        ecolor="black", elinewidth=0.7, capsize=1.5)
        ax.set_xticks(np.arange(len(stages)), [s for _, s in stages])
        ax.set_ylim(0.6, 0.86)
        ax.set_ylabel("AUROC (95% CI)")
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("AB"[k], loc="left", fontsize=13, fontweight="bold")
        ax.legend(fontsize=7.5, ncol=2, loc="upper right", frameon=False)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "Fig_model_AUROC_bar.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- 특성표
def characteristics(split):
    full = pd.read_csv(pl.DATA / "tier_a_full.csv.gz", low_memory=False)
    full = full[full["split"] == split].reset_index(drop=True)
    lab = pd.read_csv(pl.DATA / "paired_ab.csv.gz", low_memory=False, usecols=["pid", "split"] + pl.MAN["tier_b_add"])
    lab = lab[lab["split"] == split].drop(columns="split")
    df = full.merge(lab, on="pid", how="left", validate="one_to_one")
    tier_b = df["pid"].isin(lab["pid"])  # Tier B 표본(검사값이 모두 결측인 사람도 포함)
    g1, g0 = df[df["anemia"] == 1], df[df["anemia"] == 0]
    sections = [("Sociodemographic characteristics", ["age", "sex", "education", "income", "marital"]),
                ("Anthropometry and blood pressure", ["height", "weight", "bmi", "waist", "sbp", "dbp"]),
                ("Lifestyle", ["smoking", "alcohol", "sleep"]),
                ("Physician-diagnosed comorbidities", ["hypertension_history", "diabetes_history",
                                                      "dyslipidemia_history", "kidney_history"]),
                ("Reproductive factors (women)", ["menopause", "parity"]),
                ("Laboratory measures (Tier B)", pl.MAN["tier_b_add"])]
    rows = []
    for title, vars_ in sections:
        rows.append({"kind": "section", "variable": title})
        for v in vars_:
            if v == "menopause":
                base = df["sex"] == 2
            elif v == "parity":
                base = (df["sex"] == 2) & df["age"].between(20, 59)
            elif v in pl.MAN["tier_b_add"]:
                base = tier_b
            else:
                base = pd.Series(True, index=df.index)
            miss = int((base & df[v].isna()).sum())
            miss_txt = f"{miss:,} ({100 * miss / base.sum():.1f})"
            a, b = df.loc[base & (df["anemia"] == 1), v], df.loc[base & (df["anemia"] == 0), v]
            if v in LEVELS:
                tab = pd.crosstab(df.loc[base, v], df.loc[base, "anemia"])
                p = stats.chi2_contingency(tab.to_numpy())[1]
                first = True
                for code, name in LEVELS[v].items():
                    na, nb = int((a == code).sum()), int((b == code).sum())
                    rows.append({"kind": "row", "variable": label(v) if first else "", "category": name,
                                 "anemia": f"{na:,} ({100 * na / a.notna().sum():.1f}%)",
                                 "non": f"{nb:,} ({100 * nb / b.notna().sum():.1f}%)",
                                 "p": p if first else None, "missing": miss_txt if first else ""})
                    first = False
            else:
                p = stats.ttest_ind(a.dropna(), b.dropna(), equal_var=False).pvalue
                rows.append({"kind": "row", "variable": label(v, True) + ", mean ± SD", "category": "",
                             "anemia": f"{a.mean():.1f} ± {a.std():.1f}", "non": f"{b.mean():.1f} ± {b.std():.1f}",
                             "p": p, "missing": miss_txt})
    n_lab = int(tier_b.sum())
    return rows, len(g1), len(g0), len(df), n_lab


# ----------------------------------------------------------------------------- Word 표
def _borders(table, top=True):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tbl = table._tbl
    pr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge, val in (("top", "single"), ("bottom", "single"), ("left", "nil"), ("right", "nil"),
                      ("insideH", "nil"), ("insideV", "nil")):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), val)
        e.set(qn("w:sz"), "8")
        b.append(e)
    pr.append(b)


def _cell_bottom(cell):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tcPr = cell._tc.get_or_add_tcPr()
    bd = OxmlElement("w:tcBorders")
    e = OxmlElement("w:bottom")
    e.set(qn("w:val"), "single")
    e.set(qn("w:sz"), "8")  # 선 두께 1 pt
    bd.append(e)
    tcPr.append(bd)


def _table(doc, header, body, widths=None, bold_rows=(), bold_cells=()):
    from docx.shared import Cm, Pt
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    t = doc.add_table(rows=1 + len(body), cols=len(header))
    _borders(t)
    for r, row in enumerate([header] + body):
        for c, val in enumerate(row):
            cell = t.cell(r, c)
            cell.text = "" if val is None else str(val)
            par = cell.paragraphs[0]
            par.paragraph_format.space_after = Pt(0)
            if c >= 2 or (c == 1 and r == 0 and len(header) > 4):
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in par.runs:
                run.font.size = Pt(8.5)
                run.font.name = "Times New Roman"
                run.bold = r == 0 or (r - 1) in bold_rows or (r - 1, c) in bold_cells
            if r == 0:
                _cell_bottom(cell)
            if widths:
                cell.width = Cm(widths[c])
    return t


def _para(doc, text, size=9, bold=False, italic=False):
    from docx.shared import Pt
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    run.bold, run.italic = bold, italic
    p.paragraph_format.space_after = Pt(2)
    return p


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    # JMIR 통계 보고 지침: 소수 둘째 자리. P<.01이거나 둘째 자리 반올림이 0.05 기준 판단을
    # 바꾸면(예: .048) 셋째 자리. 매우 큰 값은 >0.99. 앞 0은 부록 정리 단계에서 뺀다.
    if p < 0.001:
        return "<0.001"
    if p > 0.99:
        return ">0.99"
    if p < 0.01 or (p < 0.05) != (round(p, 2) < 0.05):
        return f"{p:.3f}"
    return f"{p:.2f}"


def write_docx(perf_rows, auc_df, tuned):
    import docx
    from docx.shared import Pt
    from docx.enum.section import WD_ORIENT
    doc = docx.Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Pt(54))

    # Table 1 예측변수
    _para(doc, "Table 1 Candidate predictor variables used in the machine learning models", 10, bold=True)
    body = []
    feats = pl.MAN["tier_a"] + pl.MAN["tier_b_add"]
    for i, v in enumerate(feats, 1):
        val = "; ".join(f"{k} = {n}" for k, n in LEVELS[v].items()) if v in LEVELS else f"Continuous ({UNIT[v]})"
        body.append([i, label(v), DOMAIN[v].replace(" (Tier B)", ""), DESCRIPTION[v], val,
                     "A, B" if v in pl.MAN["tier_a"] else "B"])
    _table(doc, ["No", "Variable", "Domain", "Description", "Coding / unit", "Tier"], body,
           widths=[0.8, 4.0, 3.2, 6.5, 7.5, 1.2])
    _para(doc, "Tier A, nonlaboratory model (20 predictors); Tier B, Tier A plus 9 laboratory predictors (29). "
               "Continuous predictors entered the logistic models as 4-knot restricted cubic splines. Menopausal "
               "status was defined for women and parity for women aged 20-59 years; for others the variable was "
               "coded as structurally not applicable. BMI, body mass index; BP, blood pressure; HbA1c, glycated "
               "hemoglobin; HDL, high-density lipoprotein; AST, aspartate aminotransferase; ALT, alanine "
               "aminotransferase; eGFR, estimated glomerular filtration rate; BUN, blood urea nitrogen.", 8, italic=True)
    doc.add_page_break()

    # Table 2-4 특성표
    for no, split in ((2, "development"), (3, "temporal"), (4, "external")):
        rows, n1, n0, n, n_lab = characteristics(split)
        _para(doc, f"Table {no} General characteristics of the {SPLIT_LABEL[split]} set stratified by anemia "
                   f"status", 10, bold=True)
        body, bold_rows, bold_cells = [], [], []
        for r in rows:
            if r["kind"] == "section":
                bold_rows.append(len(body))
                body.append([r["variable"], "", "", "", "", ""])
            else:
                if r["p"] is not None and r["p"] < 0.05:
                    bold_cells.append((len(body), 4))
                body.append([r["variable"], r["category"], r["anemia"], r["non"], fmt_p(r["p"]), r["missing"]])
        _table(doc, ["Variable", "Category", f"Anemia\n(n = {n1:,})", f"No anemia\n(n = {n0:,})", "p-value",
                     "Missing, n (%)"], body, widths=[6.0, 4.6, 3.6, 3.6, 2.0, 3.0], bold_rows=bold_rows,
               bold_cells=bold_cells)
        _para(doc, f"Values are n (%) for categorical variables (percentages among participants with observed "
                   f"values) and mean ± SD for continuous variables; unweighted. p-values from the chi-square test "
                   f"(categorical) and Welch t test (continuous); bold values denote p < 0.05. Anemia was defined "
                   f"by WHO hemoglobin cutoffs (<13.0 g/dL men, <12.0 g/dL non-pregnant women). Total n = {n:,}. "
                   f"Laboratory variables are summarized in the Tier B sample (n = {n_lab:,}); means and SDs use observed "
                   f"values, and missingness uses the full Tier B denominator; menopausal status among women and parity among women aged 20-59 years. "
                   f"SD, standard deviation.", 8, italic=True)
        doc.add_page_break()

    # Table 5 모형 성능
    _para(doc, "Table 5 Performance of the candidate machine learning models by validation stage", 10, bold=True)
    body, bold_rows = [], []
    perf = pd.DataFrame(perf_rows)
    for arm in ("full_a", "paired_a", "paired_b"):
        title = {"full_a": "Tier A (full sample)", "paired_a": "Tier A (paired Tier B sample)",
                 "paired_b": "Tier B (+ laboratory)"}[arm]
        bold_rows.append(len(body))
        body.append([title] + [""] * 7)
        for split in ("nested_cv", "temporal", "external"):
            for i, m in enumerate(MODELS):
                r = perf[(perf.arm == arm) & (perf.split == split) & (perf.model == m)].iloc[0]
                body.append([{"nested_cv": "Development (nested CV)", "temporal": "Temporal (KNHANES 2021-2023)",
                              "external": "External (NHANES)"}[split] if i == 0 else "",
                             ("★ " if m == "lr" else "") + MODEL_LABEL[m] + ("" if tuned[arm][m] else "†"),
                             f"{r.auroc:.3f} ({r.ci_low:.3f}-{r.ci_high:.3f})", f"{r.auprc:.3f}",
                             f"{r.brier:.4f}", f"{r.oe_ratio:.2f}", f"{r.calibration_slope:.2f}", f"{r.ici:.3f}"])
    _table(doc, ["Stage", "Model", "AUROC (95% CI)", "AUPRC", "Brier", "O/E", "Calibration slope", "ICI"], body,
           widths=[4.6, 5.2, 4.2, 1.8, 1.8, 1.5, 2.6, 1.6], bold_rows=bold_rows)
    _para(doc, "★ Final model selected by the prespecified rule (lowest cross-validated log-loss; when AUROC differed by <0.01 the "
               "simpler model was preferred). † Default hyperparameters (not among the top three candidates tuned "
               "with Optuna). Development performance was estimated by 5 × 5 nested cross-validation with multiple "
               "imputation inside each fold. 95% CIs from 1000 bootstrap resamples stratified by outcome for nested "
               "cross-validation and from 2000 participant-level bootstrap resamples for temporal and external "
               "validation. AUROC, area under "
               "the receiver operating characteristic curve; AUPRC, area under the precision-recall curve; O/E, "
               "observed-to-expected ratio; ICI, integrated calibration index; RCS, restricted cubic splines; LR, "
               "logistic regression.", 8, italic=True)
    doc.save(OUT / "Tables.docx")


def perf_rows_all(auc_rows, tuned):
    """모형별 지표: 검증 단계는 evaluate 결과, 개발(nested CV)은 바깥 폴드 예측에서 계산."""
    summ = pd.read_csv(ev.RES / "performance_summary.csv")
    auc = pd.DataFrame(auc_rows).set_index(["arm", "split", "model"])
    rows = []
    for arm in ("full_a", "paired_a", "paired_b"):
        run = ev.RUNS / arm / "checkpoints"
        pred = pd.concat([pd.read_csv(run / f"outer{k}_outer_predictions.csv") for k in range(1, 6)])
        y = pred[["pid"]].merge(pl.Arm(arm).dev[["pid", "anemia"]], on="pid", how="left")["anemia"].to_numpy(int)
        for m in MODELS:
            col = f"tuned_{m}" if f"tuned_{m}" in pred else f"fixed_{m}"
            r = ev.metrics(y, pred[col].to_numpy(float), full=True)
            a = auc.loc[(arm, "nested_cv", m)]
            rows.append({"arm": arm, "split": "nested_cv", "model": m, **r, "ci_low": a.ci_low, "ci_high": a.ci_high})
            for split in ("temporal", "external"):
                s = summ[(summ.arm == arm) & (summ.split == split) & (summ.scope == "overall") & (summ.model == m)]
                s = s.iloc[0]
                rows.append({"arm": arm, "split": split, "model": m, "auroc": s.auroc, "ci_low": s.auroc_ci_low,
                             "ci_high": s.auroc_ci_high, "auprc": s.auprc, "brier": s.brier, "oe_ratio": s.oe_ratio,
                             "calibration_slope": s.calibration_slope, "ici": s.ici})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt = mpl()
    tuned = {a: {m: json.loads((ev.RUNS / a / "model.json").read_text(encoding="utf-8"))["fitted"][m]["tuned"]
                 for m in MODELS} for a in ("full_a", "paired_a", "paired_b")}
    files = []

    print("ROC", flush=True)
    roc_rows = []
    for split in ("temporal", "external"):
        name, s = fig_roc(split, plt, tuned)
        files.append(name)
        roc_rows += s

    print("nested CV AUROC", flush=True)
    auc_rows = []
    for i, arm in enumerate(("full_a", "paired_a", "paired_b")):
        auc_rows += nested_auc(arm, ev.SEED + 500 + i)
    perf = perf_rows_all(auc_rows, tuned)
    pd.DataFrame(perf).to_csv(OUT / "model_performance_all.csv", index=False, encoding="utf-8-sig")
    fig_auc_bars(pd.DataFrame(perf), plt, tuned)
    files.append("Fig_model_AUROC_bar.png")

    print("SHAP", flush=True)
    shaps = {arm: compute_shap(arm) for arm in TIERS}
    imp = importance_table(shaps)
    imp.to_csv(OUT / "shap_importance.csv", index=False, encoding="utf-8-sig")
    # 보충: 묶지 않은 변수별 SHAP(체중·키·BMI는 서로 상쇄되어 개별값이 부풀려짐)
    imp_var = importance_table(shaps, grouped=False)
    imp_var.to_csv(OUT / "shap_importance_by_variable.csv", index=False, encoding="utf-8-sig")
    files.append(fig_importance(imp_var, "temporal", plt, name="FigS_importance_by_variable_temporal.png"))
    for split in ("temporal", "external"):
        files.append(fig_beeswarm(shaps, split, plt))
    files.append(fig_importance(imp, "temporal", plt))
    rho = fig_importance_country(imp, plt)
    files.append("Fig_importance_KNHANES_vs_NHANES.png")

    print("permutation importance", flush=True)
    perm = []
    for i, (arm, (a, mods, d)) in enumerate(shaps.items()):
        t = permutation_importance(a, mods, d["temporal"], ev.SEED + 900 + i)
        t.insert(0, "arm", arm)
        perm.append(t)
    pd.concat(perm).to_csv(OUT / "permutation_importance_temporal.csv", index=False, encoding="utf-8-sig")

    print("tables", flush=True)
    write_docx(perf, pd.DataFrame(perf), tuned)
    pl.write_json(OUT / "summary.json", {"files": files + ["Tables.docx"], "spearman_rho_knhanes_vs_nhanes": rho,
                                         "bootstrap": B})
    print("manuscript outputs done", flush=True)


if __name__ == "__main__":
    main()
