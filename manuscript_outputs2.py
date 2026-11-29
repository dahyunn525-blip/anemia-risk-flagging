"""논문 결과용 표·그림 2부(Word §21 계획 표·그림 + §14 설명가능성 나머지).

그림: 흐름도(Fig 1), 분석 흐름 도식(Fig 2), PR 곡선, 보정(NHANES 재보정 전후), DCA,
      SHAP dependence(나이·BMI·eGFR), SHAP waterfall(TP·FP·FN 사례).
표:   하위군·공정성(Tier A·B), 민감도 분석, 보충표(변수 대응, 결측, 하이퍼파라미터, 가중 특성표).
모형 재학습 없음. 출력: results/manuscript/
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from statsmodels.nonparametric.smoothers_lowess import lowess

import evaluate as ev
import manuscript_outputs as mo
import pipeline as pl

OUT = mo.OUT
TIERS = mo.TIERS
plt = mo.mpl()
from matplotlib.patches import FancyBboxPatch  # noqa: E402


# ============================================================================ Fig 1 흐름도
STEP_TEXT = {"age>=19": "Aged <19 years", "age>=20": "Aged <20 years",
             "health examination/MEC": "No health examination (MEC)", "valid Hb and sex": "No valid hemoglobin or sex",
             "pregnancy exclusion": "Pregnant",
             "S4 20-44 women RIDEXPRG=2": "Women 20-44 y without confirmed\nnon-pregnancy at examination",
             "Tier A missing<=50%": ">50% of Tier A\npredictors missing"}


def flow_counts():
    f = pd.read_csv(pl.HERE / "cohort_flow.csv")
    f["cohort"] = np.where(f["country"] == "NHANES", "external",
                           np.where(pd.to_numeric(f["period"], errors="coerce") <= 2020, "development", "temporal"))
    out = {}
    for c, g in f.groupby("cohort", sort=False):
        steps = list(dict.fromkeys(g["step"]))
        out[c] = [(s, int(g.loc[g.step == s, "n_before"].sum()), int(g.loc[g.step == s, "n_after"].sum()))
                  for s in steps]
    return out


def fig_flow():
    counts = flow_counts()
    events = {}
    for sample in ("tier_a_full", "paired_ab"):
        d = pd.read_csv(pl.DATA / f"{sample}.csv.gz", usecols=["split", "anemia"])
        for s, g in d.groupby("split"):
            events[(sample, s)] = (len(g), int(g.anemia.sum()))
    titles = {"development": "KNHANES 2013-2020\n(development)", "temporal": "KNHANES 2021-2023\n(temporal validation)",
              "external": "NHANES 2011-2018, 2021-2023\n(external validation)"}
    fig, ax = plt.subplots(figsize=(17, 9.5))
    ax.set_axis_off()
    ax.set_xlim(-0.02, 3)
    ax.set_ylim(0.13, 1)
    H, STEP = 0.034, 0.082

    def box(x, y, w, h, text, fc="#ffffff", ec="#333333", fs=8.5, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.004", fc=fc, ec=ec, lw=0.9))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

    def down(x, y_from, y_to):
        ax.annotate("", xy=(x, y_to), xytext=(x, y_from), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333"))

    def side(xm, xs, y, text):
        ax.plot([xm, xs - 0.22], [y, y], color="#D55E00", lw=0.7)
        box(xs, y, 0.44, 0.042, text, fc="#FBEADF", ec="#D55E00", fs=7.2)

    for k, c in enumerate(("development", "temporal", "external")):
        xm, xs = 0.24 + k, 0.7 + k
        steps = counts[c]
        box(0.42 + k, 0.965, 0.8, 0.055, titles[c], fc="#DDEDF7", bold=True)
        y = 0.88
        box(xm, y, 0.34, H + 0.008, f"Survey participants\nn = {steps[0][1]:,}")
        for s_, nb, na in [s for s in steps if not s[0].startswith("paired")]:
            if nb == na:
                continue
            down(xm, y - H / 2 - 0.004, y - STEP + H / 2 + 0.004)
            side(xm, xs, y - STEP / 2, f"Excluded: {STEP_TEXT.get(s_, s_)}\nn = {nb - na:,}")
            y -= STEP
            box(xm, y, 0.34, H, f"n = {na:,}", fs=8)
        n_a, e_a = events[("tier_a_full", c)]
        down(xm, y - H / 2 - 0.004, y - 0.075)
        y -= 0.1
        box(xm, y, 0.46, 0.05, f"Tier A analytic sample\nn = {n_a:,}; anemia {e_a:,} ({100 * e_a / n_a:.1f}%)",
            fc="#DDF2EC", ec="#009E73", bold=True, fs=8)
        paired = [s for s in steps if s[0].startswith("paired")]
        nb, na = paired[0][1], paired[-1][2]
        n_b, e_b = events[("paired_ab", c)]
        assert na == n_b
        down(xm, y - 0.029, y - 0.091)
        side(xm, xs, y - 0.06, f"Excluded: Not fasting eligible,\nor >50% of Tier B predictors\nmissing; n = {nb - na:,}")
        y -= 0.12
        box(xm, y, 0.46, 0.05, f"Tier B (paired) sample\nn = {n_b:,}; anemia {e_b:,} ({100 * e_b / n_b:.1f}%)",
            fc="#FCF0D6", ec="#E69F00", bold=True, fs=8)
    fig.savefig(OUT / "Fig1_flow_diagram.png")
    plt.close(fig)


# ============================================================================ Fig 2 분석 흐름 도식
def fig_workflow():
    # 원고 폭(약 6.1 in)으로 줄였을 때 상자 글자가 약 5.5-6.5 pt가 되도록 글자를 키우고 줄바꿈을 다시 했다.
    fig, ax = plt.subplots(figsize=(15, 8.2))
    ax.set_axis_off()
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.2)
    T, B, IT, IB = 16, 14.5, 14.5, 13      # 상자 제목, 상자 본문, 평가 항목 제목, 평가 항목 본문 (pt, 15 in 캔버스 기준)

    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#444", lw=1))
        top = y + h - 0.2
        ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=T, fontweight="bold", linespacing=1.15)
        ax.text(x + w / 2, top - 0.3 * (title.count("\n") + 1) - 0.2, body, ha="center", va="top", fontsize=B,
                linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#444"))

    box(0.2, 4.2, 3.0, 3.8, "Development data", "KNHANES 2013-2020\nTier A: n = 44,947 (9.2%)\nTier B: n = 43,652 (9.0%)\n\n"
        "Tier A: 20 nonlaboratory\npredictors\nTier B: + 9 laboratory\npredictors", "#DDEDF7")
    box(3.8, 4.2, 4.3, 3.8, "5 × 5 nested cross-validation", "Inside each training fold:\nMICE (m = 10) incl. outcome\n"
        "6 algorithms screened:\nLR (RCS), elastic net, RF,\nXGBoost, LightGBM, MLP\nTop 3 tuned with Optuna\n"
        "(50 trials, log-loss)\nSelection: lowest log-loss;\nsimpler model if AUROC\ndifference < 0.01", "#f2f2f2")
    box(8.7, 4.2, 2.9, 3.8, "Final model", "Selection repeated on\nfull development data\n→ LR (RCS) in both tiers\n\n"
        "Refit on all\ndevelopment data\nThresholds fixed:\n80% sensitivity,\nprevalence, Youden", "#DDF2EC")
    box(12.1, 6.15, 2.7, 1.85, "Temporal validation", "KNHANES 2021-2023\nTier A n = 16,313\nTier B n = 15,849", "#FCF9DC")
    box(12.1, 4.2, 2.7, 1.85, "External validation", "NHANES 2011-2018,\n2021-2023\nTier A n = 26,011\nTier B n = 12,037",
        "#FCF0D6")
    box(12.1, 0.9, 2.7, 3.0, "Model updating\n(NHANES)", "10-fold CV:\nintercept\nrecalibration,\nlogistic\nrecalibration,\n"
        "revision with\nrace/ethnicity", "#FBEADF")
    ax.add_patch(FancyBboxPatch((0.2, 0.1), 11.4, 3.8, boxstyle="round,pad=0.05", fc="#ffffff", ec="#444", lw=1))
    ax.text(5.9, 3.72, "Evaluation and interpretation", ha="center", va="top", fontsize=T, fontweight="bold")
    items = [("Discrimination", "AUROC,\nAUPRC, DeLong,\nbootstrap CIs"),
             ("Calibration", "O/E, intercept,\nslope, ICI,\nloess curves"),
             ("Clinical utility", "Decision curves\n(2-30%)\nclassification at\nfixed thresholds"),
             ("Fairness", "Subgroups: sex,\nage, income,\neducation,\nreduced eGFR,\ndiabetes,\nmenopause, race"),
             ("Explainability", "Exact linear\nSHAP beeswarm,\nimportance,\ndependence,\nwaterfall"),
             ("Robustness", "Tier B vs A\n(paired),\nparsimonious\nmodel,\nsensitivity\nanalyses\n(complete-case,\n"
              "CKD/cancer\nexclusion,\nweighted fit)")]
    for i, (t, b) in enumerate(items):
        x = 0.27 + i * 1.9
        ax.add_patch(FancyBboxPatch((x, 0.28), 1.78, 2.95, boxstyle="round,pad=0.02", fc="#f7f7fb", ec="#888", lw=0.7))
        ax.text(x + 0.89, 3.1, t, ha="center", va="top", fontsize=IT, fontweight="bold")
        ax.text(x + 0.89, 2.7, b, ha="center", va="top", fontsize=IB, linespacing=1.22)
    arrow(3.2, 6.1, 3.8, 6.1)
    arrow(8.1, 6.1, 8.7, 6.1)
    arrow(11.6, 6.6, 12.1, 7.05)
    arrow(11.6, 5.7, 12.1, 5.15)
    arrow(13.45, 4.2, 13.45, 3.9)
    arrow(10.15, 4.2, 10.15, 3.9)
    fig.savefig(OUT / "Fig2_analysis_workflow.png")
    plt.close(fig)


# ============================================================================ PR 곡선
def fig_pr():
    fig, axes = plt.subplots(2, 2, figsize=(13, 11.5))
    for r, arm in enumerate(TIERS):
        for c, split in enumerate(("temporal", "external")):
            ax = axes[r, c]
            df = mo.outcome(arm, split)
            y = df["anemia"].to_numpy(int)
            for m in mo.MODELS:
                p = df[m].to_numpy(float)
                pr, rc, _ = precision_recall_curve(y, p)
                sel = m == "lr"
                ax.plot(rc, pr, color=mo.MODEL_COLOR[m], lw=2.4 if sel else 1.1, zorder=5 if sel else 3,
                        label=("★ " if sel else "") + mo.MODEL_LABEL[m] + f" (AUPRC {average_precision_score(y, p):.3f})")
            ax.axhline(y.mean(), ls="--", color="grey", lw=0.8, label=f"Prevalence ({y.mean():.3f})")
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall (sensitivity)", ylabel="Precision (PPV)")
            ax.set_title("ABCD"[2 * r + c], loc="left", fontsize=13, fontweight="bold")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "Fig_PR_curves.png")
    plt.close(fig)


# ============================================================================ 보정 그림
def updating_predictions(df):
    """evaluate.model_updating과 같은 분할·시드로 10-fold CV 업데이트 예측을 재현."""
    y = df["anemia"].to_numpy(int)
    lp = logit(np.clip(df["selected"].to_numpy(float), 1e-7, 1 - 1e-7))
    out = {"as_is": expit(lp), "intercept": np.zeros(len(y)), "logistic": np.zeros(len(y))}
    fam = sm.families.Binomial()
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=ev.SEED + 9).split(lp, y):
        a = sm.GLM(y[tr], np.ones((len(tr), 1)), family=fam, offset=lp[tr]).fit().params[0]
        out["intercept"][te] = expit(lp[te] + a)
        b = sm.GLM(y[tr], sm.add_constant(lp[tr]), family=fam).fit().params
        out["logistic"][te] = expit(b[0] + b[1] * lp[te])
    return y, out


def calib_points(y, p, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q")
    pm, om, n = g.p.mean(), g.y.mean(), g.y.size()
    se = np.sqrt(om * (1 - om) / n)
    return pm.to_numpy(), om.to_numpy(), se.to_numpy()


def fig_calibration():
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 12))
    styles = {"as_is": ("Original model", "#000000", "-"),
              "intercept": ("Intercept recalibration", "#0072B2", "--"),
              "logistic": ("Logistic recalibration", "#E69F00", "-")}
    check = {}
    for r, arm in enumerate(TIERS):
        for c, split in enumerate(("temporal", "external")):
            ax = axes[r, c]
            df = mo.outcome(arm, split)
            if split == "external":
                y, preds = updating_predictions(df)
                check[arm] = {k: float(ev.metrics(y, p)["calibration_slope"]) for k, p in preds.items()}
            else:
                y = df["anemia"].to_numpy(int)
                preds = {"as_is": df["selected"].to_numpy(float)}
            lim = 0.5
            for k, p in preds.items():
                lab, col, ls = styles[k]
                o = np.argsort(p)
                sm_ = np.clip(lowess(y, p, frac=0.75, it=0, return_sorted=False)[o], 0, 1)
                mm = ev.metrics(y, p)
                ax.plot(p[o], sm_, color=col, ls=ls, lw=2,
                        label=f"{lab}: O/E {mm['oe_ratio']:.2f}, slope {mm['calibration_slope']:.2f}, ICI {mm['ici']:.3f}")
                if k in ("as_is", "logistic"):
                    pm, om, se = calib_points(y, p)
                    ax.errorbar(pm, om, yerr=1.96 * se, fmt="o", ms=4, color=col, elinewidth=0.8, capsize=2)
            ax.plot([0, lim], [0, lim], color="grey", ls=":", lw=1)
            ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted probability", ylabel="Observed proportion")
            ax.set_title("ABCD"[2 * r + c], loc="left", fontsize=13, fontweight="bold")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7.6, loc="upper left")
            ins = ax.inset_axes([0.55, 0.04, 0.42, 0.16])
            ins.hist(preds["as_is"], bins=60, range=(0, lim), color="#999", alpha=0.8)
            ins.set_yticks([])
            ins.set_xticks([])
            ins.set_title("Predicted risk distribution", fontsize=6.5, pad=1)
    fig.tight_layout()
    fig.savefig(OUT / "Fig_calibration.png")
    plt.close(fig)
    # evaluate 결과(validation json)와 업데이트 예측이 같은지 확인
    for arm, v in check.items():
        js = json.loads((ev.RES / f"validation_{arm}.json").read_text(encoding="utf-8"))
        ref = js["external/model_updating_10fold"]["logistic_recalibration"]["calibration_slope"]["estimate"]
        assert abs(ref - v["logistic"]) < 1e-9, (arm, ref, v["logistic"])


# ============================================================================ DCA
def fig_dca():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    t = ev.DCA_T
    for c, split in enumerate(("temporal", "external")):
        ax = axes[c]
        a = mo.outcome("paired_a", split).set_index("pid")
        b = mo.outcome("paired_b", split).set_index("pid").loc[a.index]
        y = a["anemia"].to_numpy(int)
        prev = y.mean()
        for lab, p, col in (("Tier A model", a["selected"].to_numpy(float), "#0072B2"),
                            ("Tier B model", b["selected"].to_numpy(float), "#D55E00")):
            ax.plot(t, [ev.net_benefit(y, p, x) for x in t], color=col, lw=2, label=lab)
        if split == "external":
            yb, preds = updating_predictions(b.reset_index())
            ax.plot(t, [ev.net_benefit(yb, preds["logistic"], x) for x in t], color="#D55E00", ls="--", lw=1.4,
                    label="Tier B, logistic recalibration")
            ya, pa = updating_predictions(a.reset_index())
            ax.plot(t, [ev.net_benefit(ya, pa["logistic"], x) for x in t], color="#0072B2", ls="--", lw=1.4,
                    label="Tier A, logistic recalibration")
        ax.plot(t, prev - (1 - prev) * t / (1 - t), color="grey", lw=1, label="Test all")
        ax.axhline(0, color="black", lw=0.8, label="Test none")
        ax.set(xlim=(0.02, 0.30), ylim=(-0.01, prev + 0.01), xlabel="Threshold probability", ylabel="Net benefit")
        ax.set_title(f"({'AB'[c]})  {'Temporal validation (KNHANES 2021-2023)' if split == 'temporal' else 'External validation (NHANES)'}"
                     f"\npaired sample n = {len(y):,}, prevalence {prev:.1%}", fontsize=9.5, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.8)
    fig.tight_layout()
    fig.savefig(OUT / "Fig_DCA.png")
    plt.close(fig)


# ============================================================================ SHAP dependence·waterfall
def fig_dependence(shaps):
    """로지스틱은 가법 모형이라 변수별 SHAP는 그 변수만의 함수(국가와 무관한 같은 곡선). 곡선 + 국가별 분포."""
    # 체격은 묶음 SHAP(체중+키+BMI)을 BMI에 대해 그린다. 키·체중에 따라 달라지므로 곡선이 아니라 점 + 구간 평균
    panels = [("full_a", "age"), ("full_a", "body_size"), ("paired_b", "age"), ("paired_b", "body_size"),
              ("paired_b", "egfr")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes[0, 2].set_axis_off()
    pos = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
    cols = {"temporal": ("#0072B2", "KNHANES 2021-2023"), "external": ("#E69F00", "NHANES")}
    for k, ((arm, v), (r, c)) in enumerate(zip(panels, pos)):
        ax = axes[r, c]
        a, _, d = shaps[arm]
        j = d["temporal"]["units"].index(v)
        xv = mo.COLOR_BY.get(v, v)
        raw = np.concatenate([d[s]["raw_g"][:, j] for s in cols])
        phi = np.concatenate([d[s]["phi_g"][:, j] for s in cols])
        ok = ~np.isnan(raw)
        lo, hi = np.nanpercentile(raw, [0.5, 99.5])
        inr = ok & (raw >= lo) & (raw <= hi)
        if v in mo.COLOR_BY:
            rng = np.random.default_rng(ev.SEED + k)
            for s_, (col, lab) in cols.items():
                xr, ph = d[s_]["raw_g"][:, j], d[s_]["phi_g"][:, j]
                keep = np.flatnonzero(~np.isnan(xr) & (xr >= lo) & (xr <= hi))
                keep = rng.choice(keep, size=min(4000, len(keep)), replace=False)
                ax.scatter(xr[keep], ph[keep], s=3, alpha=0.25, color=col, zorder=3, rasterized=True)
            edges = np.linspace(lo, hi, 26)
            mid = (edges[:-1] + edges[1:]) / 2
            b = np.digitize(raw[inr], edges[1:-1])
            mean = np.array([phi[inr][b == i].mean() if (b == i).sum() >= 20 else np.nan for i in range(len(mid))])
            ax.plot(mid, mean, color="black", lw=2, zorder=5, label="Mean SHAP by BMI bin (weight + height + BMI)")
        else:
            o = np.argsort(raw[inr])
            ax.plot(raw[inr][o], phi[inr][o], color="black", lw=2, zorder=5,
                    label="SHAP (same function in both countries)")
        ax.axhline(0, color="grey", lw=0.7)
        ax.set_xlim(lo, hi)
        pad = 0.1 * (phi[inr].max() - phi[inr].min())
        ax.set_ylim(np.percentile(phi[inr], 0.2) - pad, np.percentile(phi[inr], 99.8) + pad)
        ax.set_xlabel(mo.label(xv, True))
        ax.set_ylabel("SHAP value (log-odds)")
        ax.set_title("ABCDE"[k], loc="left", fontsize=13, fontweight="bold")
        ax.grid(alpha=0.3)
        tw = ax.twinx()
        bins = np.arange(np.floor(lo) - 0.5, hi + 5, 5) if v == "age" else np.linspace(lo, hi, 51)
        for s_, (col, lab) in cols.items():
            x = d[s_]["raw_g"][:, j]
            x = x[~np.isnan(x)]
            tw.hist(x, bins=bins, density=True, histtype="stepfilled", alpha=0.25, color=col, label=lab)
            tw.hist(x, bins=bins, density=True, histtype="step", lw=1, color=col)
        tw.set_ylim(0, tw.get_ylim()[1] * 3.2)
        tw.set_yticks([])
        tw.spines["right"].set_visible(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = tw.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + [f"{x} distribution" for x in l2], fontsize=7.5, loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "Fig_SHAP_dependence.png")
    plt.close(fig)


def _value_text(v, x, sex, age):
    if v == "menopause" and sex != 2 or v == "parity" and not (sex == 2 and 20 <= age <= 59):
        return "not applicable"
    if np.isnan(x):
        return "missing (imputed)"
    if v in mo.LEVELS:
        return mo.LEVELS[v].get(int(x), str(x))
    return f"{x:.0f}" if abs(x) >= 20 else f"{x:.1f}"


def _unit_text(a, dd, i, u, mem):
    raw = {v: dd["raw"][i, a.features.index(v)] for v in mem}
    if u == "sex_menopause":
        if raw["sex"] == 1:
            return "Sex and menopausal status = man"
        m = raw["menopause"]
        return "Sex and menopausal status = " + ("woman, menopausal status imputed" if np.isnan(m) else
                                                 ("postmenopausal woman" if m == 1 else "premenopausal woman"))
    if u == "body_size":
        parts = [f"BMI {raw['bmi']:.1f}" if not np.isnan(raw["bmi"]) else "BMI imputed",
                 f"{raw['weight']:.0f} kg" if not np.isnan(raw["weight"]) else "weight imputed",
                 f"{raw['height']:.0f} cm" if not np.isnan(raw["height"]) else "height imputed"]
        return f"Body size = {', '.join(parts)}"
    sex, age = dd["raw"][i, a.features.index("sex")], dd["raw"][i, a.features.index("age")]
    return f"{mo.LABEL[u]} = {_value_text(u, raw[u], sex, age)}"


def fig_waterfall(shaps, top=10):
    fig, axes = plt.subplots(2, 3, figsize=(17, 11))
    picks = []
    for r, arm in enumerate(TIERS):
        a, _, d = shaps[arm]
        dd = d["temporal"]
        thr = json.loads((ev.RUNS / arm / "model.json").read_text(encoding="utf-8"))["thresholds"]["sensitivity_80"]
        flag = dd["prob"] >= thr
        groups = {"True positive": flag & (dd["y"] == 1), "False positive": flag & (dd["y"] == 0),
                  "False negative": ~flag & (dd["y"] == 1)}
        for c, (name, m) in enumerate(groups.items()):
            ax = axes[r, c]
            idx = np.flatnonzero(m)
            i = idx[np.argmin(np.abs(dd["prob"][idx] - np.median(dd["prob"][idx])))]
            phi = dd["phi_g"][i]
            order = np.argsort(-np.abs(phi))
            shown, rest = order[:top], order[top:]
            vals = list(phi[shown]) + [phi[rest].sum()]
            labs = [_unit_text(a, dd, i, dd["units"][k], dd["members"][k]) for k in shown]
            labs.append(f"{len(rest)} other predictors")
            start = dd["base"]
            cum = start
            for yy, (val, lab) in enumerate(zip(vals, labs)):
                ax.barh(yy, val, left=cum, color="#D55E00" if val > 0 else "#0072B2", height=0.65)
                ax.text(cum + val + (0.02 if val >= 0 else -0.02), yy, f"{val:+.2f}", va="center",
                        ha="left" if val >= 0 else "right", fontsize=7.5)
                cum += val
            ax.set_yticks(range(len(labs)), labs, fontsize=8)
            ax.invert_yaxis()
            ax.axvline(start, color="grey", ls=":", lw=1)
            ax.axvline(cum, color="black", lw=1)
            lo = min(start, cum, *(start + np.cumsum(vals))) - 0.4
            hi = max(start, cum, *(start + np.cumsum(vals))) + 0.4
            ax.set_xlim(lo, hi)
            ax.set_xlabel(f"Log-odds (base {start:.2f} = {expit(start):.1%} → f(x) {cum:.2f}; predicted risk "
                          f"{dd['prob'][i]:.1%})")
            ax.set_title("ABCDEF"[3 * r + c], loc="left", fontsize=13, fontweight="bold")
            ax.grid(axis="x", alpha=0.3)
            picks.append({"arm": arm, "case": name, "row": int(i), "predicted": float(dd["prob"][i]),
                          "threshold": thr, "anemia": int(dd["y"][i])})
    fig.tight_layout()
    fig.savefig(OUT / "Fig_SHAP_waterfall.png")
    plt.close(fig)
    return picks


# ============================================================================ 표
SUB_LABEL = {"sex": "Sex", "age_group": "Age group, years", "income_quartile": "Household income",
             "education": "Educational level", "ckd_egfr_lt60": "CKD (eGFR <60)", "diabetes_history": "Diabetes",
             "menopause_women": "Menopausal status (women)", "race_ethnicity": "Race/ethnicity (NHANES)"}


def _level(sub, lv):
    lv = str(lv)
    m = {"sex": {"male": "Male", "female": "Female"},
         "income_quartile": {"1.0": "Q1 (lowest)", "2.0": "Q2", "3.0": "Q3", "4.0": "Q4 (highest)"},
         "education": {"0.0": "Below high school", "1.0": "High school", "2.0": "Some college",
                       "3.0": "Bachelor's or higher"},
         "ckd_egfr_lt60": {"0.0": "No", "1.0": "Yes"}, "diabetes_history": {"0.0": "No", "1.0": "Yes"},
         "menopause_women": {"0.0": "Premenopausal", "1.0": "Postmenopausal"},
         "age_group": {"19/20-39": "19/20-39", "40-64": "40-64", ">=65": "≥65"}}
    return m.get(sub, {}).get(lv, lv)


def subgroup_table(doc, arm, no):
    t = {s: pd.read_csv(ev.RES / f"subgroups_{arm}_{s}.csv") for s in ("temporal", "external")}
    mo._para(doc, f"Table {no} Subgroup and fairness performance of the final {TIERS[arm]} model at the "
                  f"80%-sensitivity threshold", 10, bold=True)
    keys = list(dict.fromkeys(list(zip(t["temporal"].subgroup, t["temporal"].level)) +
                              list(zip(t["external"].subgroup, t["external"].level))))
    order = list(SUB_LABEL)
    keys.sort(key=lambda k: order.index(k[0]))
    body, last = [], None

    def cells(s, k):
        r = t[s][(t[s].subgroup == k[0]) & (t[s].level.astype(str) == str(k[1]))]
        if r.empty:
            return ["", "", "", ""]
        r = r.iloc[0]
        if pd.isna(r.get("auroc")):
            return [f"{int(r.n):,} ({int(r.events):,})", "—", "—", "—"]
        return [f"{int(r.n):,} ({int(r.events):,})", f"{r.auroc:.3f} ({r.auroc_ci95_low:.3f}-{r.auroc_ci95_high:.3f})",
                f"{r.oe_ratio:.2f}", f"{r.sens80thr_sensitivity:.2f} / {r.sens80thr_specificity:.2f}"]

    for k in keys:
        body.append([SUB_LABEL[k[0]] if k[0] != last else "", _level(k[0], k[1])] + cells("temporal", k) +
                    cells("external", k))
        last = k[0]
    mo._table(doc, ["Subgroup", "Level", "Temporal, n (events)", "AUROC (95% CI)", "O/E", "Sens / Spec",
                    "External, n (events)", "AUROC (95% CI)", "O/E", "Sens / Spec"], body,
              widths=[3.4, 3.4, 2.4, 3.4, 1.2, 1.9, 2.4, 3.4, 1.2, 1.9])
    mo._para(doc, "Temporal, KNHANES 2021-2023; external, NHANES. Sensitivity and specificity at the threshold "
                  "giving 80% sensitivity in the development data, applied unchanged. 95% CIs from 2,000 bootstrap "
                  "resamples. O/E, observed-to-expected ratio (>1 = under-prediction). CKD defined by eGFR <60 "
                  "mL/min/1.73 m² (CKD-EPI 2021). —, too few events for estimation. AUROC: area under the receiver "
                  "operating characteristic curve; CKD: chronic kidney disease; CKD-EPI: Chronic Kidney Disease "
                  "Epidemiology Collaboration; eGFR: estimated glomerular filtration rate; KNHANES: Korea National "
                  "Health and Nutrition Examination Survey; NHANES: National Health and Nutrition Examination Survey; "
                  "Sens: sensitivity; Spec: specificity.", 8, italic=True)


def _signed_diff(e, lo, hi):
    """차이와 CI. 소수 셋째 자리에서 0이 되는 값(-0.000, +0.000)이 있으면 넷째 자리로."""
    d = 4 if any(round(abs(x), 3) == 0 for x in (e, lo, hi)) else 3
    return f"{e:+.{d}f} ({lo:+.{d}f} to {hi:+.{d}f})"


def sensitivity_table(doc, no):
    path = ev.RES / "sensitivity" / "sensitivity_performance.csv"
    if not path.is_file():
        return False
    s = pd.read_csv(path)
    mo._para(doc, f"Table {no} Sensitivity analyses of the final logistic regression model", 10, bold=True)
    body, bold_rows = [], []
    for arm in TIERS:
        bold_rows.append(len(body))
        body.append([TIERS[arm]] + [""] * 8)
        for an, g in s[s.arm == arm].groupby("analysis", sort=False):
            for i, (_, r) in enumerate(g.iterrows()):
                body.append([{"S1": "Complete-case analysis", "S2": "Excluding CKD and cancer", "S3": "Survey-weighted fit"}[an[:2]] if i == 0 else "",
                             "Temporal" if r.split == "temporal" else "External",
                             f"{int(r.development_n):,} / {int(r.n):,}",
                             f"{r.sens_auroc:.3f} ({r.sens_auroc_ci_low:.3f}-{r.sens_auroc_ci_high:.3f})",
                             f"{r.main_auroc:.3f}",
                             _signed_diff(r.auroc_diff, r.auroc_diff_ci_low, r.auroc_diff_ci_high),
                             f"{r.sens_oe_ratio:.2f} ({r.main_oe_ratio:.2f})",
                             f"{r.sens_calibration_slope:.2f} ({r.main_calibration_slope:.2f})",
                             f"{r.sens_ici:.3f} ({r.main_ici:.3f})"])
    mo._table(doc, ["Analysis", "Validation", "n (development / validation)", "AUROC (95% CI)", "Reference AUROC",
                    "ΔAUROC (95% CI)", "O/E (reference)", "Calibration slope (reference)", "ICI (reference)"], body,
              widths=[4.2, 1.8, 3.4, 3.5, 2.0, 3.8, 2.0, 2.6, 2.2], bold_rows=bold_rows)
    mo._para(doc, "Each analysis refitted the final model specification (logistic regression with 4-knot restricted "
                  "cubic splines) under the stated condition and compared it with a reference model in the same "
                  "validation participants: the main model specification refitted on the same development "
                  "imputations to full convergence (L-BFGS tolerance 1e-10), so that differences reflect the "
                  "condition only (the reference and the reported main model differ in validation AUROC by ≤0.003)." " Complete-case: participants with no missing predictor in development "
                  "and validation, no imputation. CKD and cancer exclusion: physician-diagnosed CKD or eGFR <60, or "
                  "ever-diagnosed cancer (KNHANES 2013-2021 items, not available in 2022-2023; NHANES MCQ220), removed from "
                  "development and validation; imputation refitted. Survey-weighted fit: development survey weights "
                  "as observation weights on the same imputations. ΔAUROC = sensitivity − reference model; 95% CI from "
                  "1,000 paired stratified bootstrap resamples. Values in parentheses are the reference model.", 8,
             italic=True)
    return True


# --- 보충표
MAPPING = [
    ("age", "age", "RIDAGEYR"), ("sex", "sex", "RIAGENDR"), ("education", "educ, graduat", "DMDEDUC2"),
    ("income", "ho_incm (household income quartile)", "INDFMPIR (quartile cutoffs from weighted NHANES 2009-2010)"),
    ("marital", "marri_1, marri_2", "DMDMARTL (2011-2018); DMDMARTZ (2021-2023)"),
    ("height", "HE_ht", "BMXHT"), ("weight", "HE_wt", "BMXWT"), ("bmi", "HE_BMI", "BMXBMI"),
    ("waist", "HE_wc", "BMXWAIST"), ("sbp", "HE_sbp1-3 (mean)", "BPXSY1-4 (2011-2018); BPXOSY1-3 (2021-2023)"),
    ("dbp", "HE_dbp1-3 (mean)", "BPXDI1-4 (2011-2018); BPXODI1-3 (2021-2023)"),
    ("smoking", "BS1_1, BS3_1", "SMQ020, SMQ040"),
    ("alcohol", "BD1, BD1_11", "ALQ101, ALQ110, ALQ120Q/U (2011-2016); ALQ111, ALQ121 (2017-2023)"),
    ("sleep", "BP8 (2013-15); Total_slp_wk (2016-18); BP16_1 (2019-20, 2022-23); BP16_11-14 (2021)",
     "SLD010H (2011-2014); SLD012 (2015-2023)"),
    ("hypertension_history", "DI1_dg", "BPQ020"), ("diabetes_history", "DE1_dg", "DIQ010"),
    ("dyslipidemia_history", "DI2_dg", "BPQ080"), ("kidney_history", "DN1_dg", "KIQ022"),
    ("menopause", "LW_ms, LW_mp", "RHQ031, RHD042/RHD043, RHD280, RHQ305"),
    ("parity", "LW_mt, LW_pr", "RHQ131, RHQ166, RHQ169 (2011-2018); RHD167 (2021-2023)"),
    ("fasting_glucose", "HE_glu", "LBXGLU"), ("triglycerides", "HE_TG", "LBXTR; LBXTLG (2021-2023)"),
    ("hba1c", "HE_HbA1c", "LBXGH"), ("total_cholesterol", "HE_chol", "LBXTC"), ("hdl", "HE_HDL_st2", "LBDHDD"),
    ("ast", "HE_ast", "LBXSASSI"), ("alt", "HE_alt", "LBXSATSI"),
    ("egfr", "HE_crea → CKD-EPI 2021", "LBXSCR → CKD-EPI 2021"), ("bun", "HE_BUN", "LBXSBU")]


def supp_mapping(doc):
    mo._para(doc, "Table S1 Harmonization of predictors between KNHANES and NHANES", 10, bold=True)
    body = [[mo.label(v, True), k, n] for v, k, n in MAPPING]
    body.append(["Outcome: hemoglobin (g/dL)", "HE_HB", "LBXHGB"])
    mo._table(doc, ["Variable", "KNHANES source variable(s)", "NHANES source variable(s)"], body, widths=[5.5, 9, 10])
    mo._para(doc, "Coding of each harmonized variable is given in Table 1. Income quartiles were defined within each "
                  "country. Blood pressure was the mean of available readings after nonpositive readings were "
                  "excluded (systolic and diastolic in KNHANES, diastolic only in NHANES).", 8, italic=True)


def supp_missing(doc):
    m = pd.read_csv(pl.HERE / "missingness_by_variable.csv")
    m["cohort"] = np.where(m["country"] == "NHANES", "external", m["split"])
    rows = []
    feats = pl.MAN["tier_a"] + pl.MAN["tier_b_add"]
    for v in feats:
        sample = "tier_a_full" if v in pl.MAN["tier_a"] else "paired_ab"
        row = [mo.label(v)]
        for c in ("development", "temporal", "external"):
            g = m[(m["sample"] == sample) & (m["variable"] == v) & (m["cohort"] == c)]
            row.append(f"{int(g.missing.sum()):,} ({100 * g.missing.sum() / max(g.applicable.sum(), 1):.1f})")
        rows.append(row)
    mo._para(doc, "Table S2 Missing predictor values by cohort", 10, bold=True)
    mo._table(doc, ["Variable", "KNHANES 2013-2020\nn (%)", "KNHANES 2021-2023\nn (%)", "NHANES\nn (%)"], rows,
              widths=[6, 5, 5, 5])
    mo._para(doc, "Percentages among participants to whom the item applies (menopausal status: women; parity: women "
                  "aged 20-59 years). Tier A variables in the Tier A sample; laboratory variables in the Tier B "
                  "sample. Missing values were handled by multiple imputation (MICE, m = 10) fitted in the "
                  "development data only.", 8, italic=True)


def supp_hyper(doc):
    rows = []
    for arm in ("full_a", "paired_a", "paired_b"):
        info = json.loads((ev.RUNS / arm / "model.json").read_text(encoding="utf-8"))
        for m in mo.MODELS:
            f = info["fitted"][m]
            ps = "; ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in f["params"].items())
            rows.append([{"full_a": "Tier A (full)", "paired_a": "Tier A (paired)", "paired_b": "Tier B"}[arm],
                         mo.MODEL_LABEL[m], "—" if m == "lr" else ("Tuned (Optuna)" if f["tuned"] else "Default"),
                         ps or ("No tuning parameters (unpenalized, 4-knot RCS)" if m == "lr" else "")])
    mo._para(doc, "Table S3 Hyperparameters of the candidate models refitted on the full development data", 10,
             bold=True)
    mo._table(doc, ["Sample", "Model", "Status", "Hyperparameters"], rows, widths=[3, 4.5, 3, 14])
    mo._para(doc, "The top three non-reference algorithms by screening AUROC were tuned with Optuna (50 trials, "
                  "median pruning, log-loss) inside 5-fold cross-validation; the others used default values.", 8,
             italic=True)


def _wmean_se(x, w, dom, strata, psu):
    """도메인 가중평균과 테일러 선형화 SE(층·PSU, 복원추출 근사)."""
    wd = np.where(dom, w, 0.0)
    xs = np.where(dom, x, 0.0)
    W = wd.sum()
    mu = (wd * xs).sum() / W
    u = wd * (xs - mu) / W
    t = pd.DataFrame({"h": strata, "i": psu, "u": u}).groupby(["h", "i"]).u.sum().reset_index()
    var = 0.0
    for _, g in t.groupby("h"):
        n = len(g)
        if n > 1:
            var += n / (n - 1) * ((g.u - g.u.mean()) ** 2).sum()
    return mu, np.sqrt(var)


def _design_p(y, X, w, strata, psu):
    """설계 기반 Wald 검정: 가중 로지스틱 점추정 + 테일러 선형화 샌드위치 분산(층 내 PSU 간 변동, svyglm과 동일)."""
    from scipy import stats as st
    Xc = sm.add_constant(X, has_constant="add")
    try:
        beta = sm.GLM(y, Xc, family=sm.families.Binomial(), var_weights=w).fit().params
    except Exception:
        return np.nan
    mu = expit(Xc @ beta)
    A = (Xc * (w * mu * (1 - mu))[:, None]).T @ Xc
    U = Xc * (w * (y - mu))[:, None]
    tot = pd.DataFrame(U).groupby([strata, psu]).sum()
    M = np.zeros((Xc.shape[1], Xc.shape[1]))
    for _, g in tot.groupby(level=0):
        n = len(g)
        if n > 1:
            d = g.to_numpy() - g.to_numpy().mean(axis=0)
            M += n / (n - 1) * d.T @ d
    Ai = np.linalg.pinv(A)
    V = Ai @ M @ Ai
    b, Vb = beta[1:], V[1:, 1:]
    stat = float(b @ np.linalg.pinv(Vb) @ b)
    return float(st.chi2.sf(stat, len(b)))


def weighted_characteristics(doc, split, no):
    full = pd.read_csv(pl.DATA / "tier_a_full.csv.gz", low_memory=False)
    full = full[full["split"] == split].reset_index(drop=True)
    lab = pd.read_csv(pl.DATA / "paired_ab.csv.gz", low_memory=False, usecols=["pid", "split"] + pl.MAN["tier_b_add"])
    lab = lab[lab["split"] == split].drop(columns="split")
    df = full.merge(lab, on="pid", how="left")
    if split == "external":  # 2021-2023 주기는 가중치 체계가 달라 합치지 않는다 (CDC 안내, 본문 Table 3과 같은 기준)
        df = df[df["period"] != "2021-2023"].reset_index(drop=True)
    w_a = ev.weight_column("full_a", df)
    w_b = np.nan_to_num(ev.weight_column("paired_b", df), nan=0.0)
    strata, psu = df["strata"].to_numpy(), df["psu"].to_numpy()
    y = df["anemia"].to_numpy(int)
    has_lab = df[pl.MAN["tier_b_add"]].notna().any(axis=1).to_numpy() & (w_b > 0)
    prev, prev_se = _wmean_se(y.astype(float), w_a, np.ones(len(y), bool), strata, psu)
    body, bold_rows, bold_cells = [], [], []
    sections = [("Sociodemographic characteristics", ["age", "sex", "education", "income", "marital"]),
                ("Anthropometry and blood pressure", ["height", "weight", "bmi", "waist", "sbp", "dbp"]),
                ("Lifestyle", ["smoking", "alcohol", "sleep"]),
                ("Physician-diagnosed comorbidities", ["hypertension_history", "diabetes_history",
                                                      "dyslipidemia_history", "kidney_history"]),
                ("Reproductive factors (women)", ["menopause", "parity"]),
                ("Laboratory measures (Tier B)", pl.MAN["tier_b_add"])]
    for title, vars_ in sections:
        bold_rows.append(len(body))
        body.append([title, "", "", "", ""])
        for v in vars_:
            lab_v = v in pl.MAN["tier_b_add"]
            w = w_b if lab_v else w_a
            base = has_lab if lab_v else np.ones(len(df), bool)
            if v == "menopause":
                base = base & (df["sex"].to_numpy() == 2)
            if v == "parity":
                base = base & (df["sex"].to_numpy() == 2) & df["age"].between(20, 59).to_numpy()
            x = df[v].to_numpy(float)
            obs = base & ~np.isnan(x) & (w > 0)
            if v in mo.LEVELS:
                codes = list(mo.LEVELS[v])
                dummies = np.column_stack([(x[obs] == c).astype(float) for c in codes[1:]])
                p = _design_p(y[obs], dummies, w[obs], strata[obs], psu[obs])
                for i, c in enumerate(codes):
                    ind = (x == c).astype(float)
                    cells = []
                    for g in (1, 0):
                        dom = obs & (y == g)
                        mu, _ = _wmean_se(np.nan_to_num(ind), w, dom, strata, psu)
                        cells.append(f"{int((dom & (x == c)).sum()):,} ({100 * mu:.1f}%)")
                    if i == 0 and p < 0.05:
                        bold_cells.append((len(body), 4))
                    body.append([mo.label(v) if i == 0 else "", mo.LEVELS[v][c], *cells,
                                 mo.fmt_p(p) if i == 0 else ""])
            else:
                p = _design_p(y[obs], x[obs][:, None], w[obs], strata[obs], psu[obs])
                cells = []
                for g in (1, 0):
                    mu, se = _wmean_se(np.nan_to_num(x), w, obs & (y == g), strata, psu)
                    cells.append(f"{mu:.1f} ± {se:.2f}")
                if p < 0.05:
                    bold_cells.append((len(body), 4))
                body.append([mo.label(v, True) + ", mean ± SE", "", *cells, mo.fmt_p(p)])
    n1, n0 = int(y.sum()), int((1 - y).sum())
    mo._para(doc, f"Table {no} Survey-weighted characteristics of the {mo.SPLIT_LABEL[split]} set by anemia status",
             10, bold=True)
    mo._table(doc, ["Variable", "Category", f"Anemia\n(n = {n1:,})", f"No anemia\n(n = {n0:,})", "p-value"], body,
              widths=[6.5, 5, 4.2, 4.2, 2.2], bold_rows=bold_rows, bold_cells=bold_cells)
    mo._para(doc, f"Unweighted n with survey-weighted % for categorical variables; survey-weighted mean ± linearized "
                  f"SE for continuous variables. Weighted anemia prevalence {100 * prev:.1f}% (SE {100 * prev_se:.2f}). "
                  f"Examination weights (fasting weights for laboratory variables), pooled across survey years/cycles"
                  f"{' (NHANES 2011-2018 only, the period with a common examination weight)' if split == 'external' else ''}; "
                  f"strata and PSUs used for variance estimation. p-values from design-based Wald tests "
                  f"(survey-weighted logistic regression of anemia on the variable; Taylor-linearized variance with strata and PSUs). Bold, "
                  f"p < 0.05. SE, standard error.", 8, italic=True)


def write_docx():
    import docx
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt
    doc = docx.Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Pt(54))
    subgroup_table(doc, "full_a", 6)
    doc.add_page_break()
    subgroup_table(doc, "paired_b", 7)
    doc.add_page_break()
    has_sens = sensitivity_table(doc, 8)
    if has_sens:
        doc.add_page_break()
    supp_mapping(doc)
    doc.add_page_break()
    supp_missing(doc)
    doc.add_page_break()
    supp_hyper(doc)
    for k, split in enumerate(("development", "temporal", "external")):
        doc.add_page_break()
        weighted_characteristics(doc, split, f"S{4 + k}")
    doc.save(OUT / "Tables_additional.docx")
    return has_sens


def main():
    import sys
    parts = sys.argv[1:] or ["figs", "shap", "tables"]
    if "figs" in parts:
        fig_flow(); print("flow", flush=True)
        fig_workflow(); print("workflow", flush=True)
        fig_pr(); print("pr", flush=True)
        fig_calibration(); print("calibration", flush=True)
        fig_dca(); print("dca", flush=True)
    if "shap" in parts:
        shaps = {arm: mo.compute_shap(arm) for arm in TIERS}
        fig_dependence(shaps); print("dependence", flush=True)
        picks = fig_waterfall(shaps)
        pl.write_json(OUT / "waterfall_cases.json", picks)
        print("waterfall", flush=True)
    if "tables" in parts:
        print("tables (sensitivity included: %s)" % write_docx(), flush=True)
    print("manuscript outputs 2 done", flush=True)


if __name__ == "__main__":
    main()
