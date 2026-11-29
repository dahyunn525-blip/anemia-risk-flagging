"""3단계 위험 분류(프로토콜 §13.1 "A three-level flag (low / intermediate / high risk) will also be proposed").

절단점은 개발 자료 OOF 확률에서만 정하고 검증 자료에 그대로 적용한다(결과 미사용).
  저위험: p < 민감도 80% 임계값(주 선별 임계값, 기존 고정값 그대로)
  중간위험: 민감도 80% 임계값 ≤ p < 특이도 90% 임계값
  고위험: p ≥ 특이도 90% 임계값(개발 OOF에서 비빈혈자의 90%가 이 값 미만)
즉 저위험 = 선별 음성(rule-out), 중간+고위험 = 기존 선별 양성, 고위험 = 우선 검사 대상(rule-in).
대상: 최종 모형(selected)과 간결 모형(parsimonious), 분석군 3개, 개발 OOF·시간검증·외부검증(전체, 2011-2018, 2021-2023).
출력: results/risk_levels/(risk_levels.csv, thresholds.json, Fig_risk_levels.png, Table_risk_levels.docx)
"""
import json

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

import evaluate as ev
import manuscript_outputs as mo
import manuscript_outputs2 as mo2
import pipeline as pl

OUT = ev.RES / "risk_levels"
ARMS = ("full_a", "paired_a", "paired_b")
LEVELS = ("Low", "Intermediate", "High")
SPEC = 0.90
MODEL_LABEL = {"selected": "Final model", "parsimonious": "Parsimonious model"}
SCOPE_LABEL = {"development": "KNHANES 2013-2020 (development, out-of-fold)",
               "temporal": "KNHANES 2021-2023 (temporal validation)",
               "external": "NHANES 2011-2018 and 2021-2023 (external validation)",
               "external_2011-2018": "NHANES 2011-2018", "external_2021-2023": "NHANES 2021-2023"}


def spec_threshold(y, p, spec=SPEC):
    """비빈혈자 확률 분포의 spec 분위(그 이상이면 고위험). 동률은 높은 값으로."""
    return float(np.quantile(p[y == 0], spec, method="higher"))


def levels(p, lo, hi):
    return np.where(p < lo, 0, np.where(p < hi, 1, 2))


def meta(arm):
    m = pd.read_csv(ev.HERE / "data" / f"{ev.ARMS[arm]}.csv.gz", low_memory=False)
    return m


def frames(arm, model, m):
    """범위별 (df[pid, anemia, p, 가중치·설계 열]), 개발은 OOF, 검증은 저장 예측."""
    run = ev.RUNS / arm
    if model == "selected":
        dev = pd.read_csv(run / "development_oof_selected.csv", float_precision="round_trip").rename(columns={"oof_selected": "p"})
    else:
        dev = pd.read_csv(run / "parsimony" / "development_oof_parsimonious.csv", float_precision="round_trip").rename(
            columns={"oof_parsimonious": "p"})
    dev = dev.merge(m[m["split"] == "development"], on="pid", how="left", validate="one_to_one")
    out = {"development": dev}
    for split in ("temporal", "external"):
        df, _ = ev.load(arm, split)
        if model == "selected":
            df = df.rename(columns={"selected": "p"})
        else:
            par = pd.read_csv(run / "parsimony" / f"{split}_predictions.csv")
            df = df.merge(par, on="pid", how="left", validate="one_to_one").rename(columns={"parsimonious": "p"})
        out[split] = df
        if split == "external":
            for per, mask in (("2011-2018", df["period"] != "2021-2023"), ("2021-2023", df["period"] == "2021-2023")):
                out[f"external_{per}"] = df[mask].reset_index(drop=True)
    for k, d in out.items():
        assert d["anemia"].notna().all() and d["p"].notna().all(), (arm, model, k)
    return out


def summarize(arm, model, scope, df, lo, hi):
    y = df["anemia"].to_numpy(int)
    p = df["p"].to_numpy(float)
    g = levels(p, lo, hi)
    w = ev.weight_column(arm, df)
    strata, psu = df["strata"].to_numpy(), df["psu"].to_numpy()
    rows = []
    for i, lev in enumerate(LEVELS):
        m = g == i
        n, e = int(m.sum()), int(y[m].sum())
        lo_ci, hi_ci = proportion_confint(e, n, method="wilson") if n else (np.nan, np.nan)
        wprev, wse = mo2._wmean_se(y.astype(float), w, m, strata, psu)
        # 위험군 우도비 = P(군 | 빈혈) / P(군 | 비빈혈)
        lr = (m[y == 1].mean()) / (m[y == 0].mean()) if m[y == 0].any() else np.nan
        rows.append({"arm": arm, "model": model, "scope": scope, "level": lev, "low_cut": lo, "high_cut": hi,
                     "n": n, "pct_of_sample": 100 * n / len(y), "events": e,
                     "observed_risk": e / n if n else np.nan, "observed_risk_ci_low": lo_ci,
                     "observed_risk_ci_high": hi_ci, "mean_predicted_risk": float(p[m].mean()) if n else np.nan,
                     "pct_of_all_cases": 100 * e / y.sum(), "likelihood_ratio": lr,
                     "weighted_pct_of_population": 100 * w[m].sum() / w.sum(),
                     "weighted_observed_risk": wprev, "weighted_observed_risk_ci_low": wprev - 1.96 * wse,
                     "weighted_observed_risk_ci_high": wprev + 1.96 * wse,
                     "overall_risk": y.mean(), "scope_n": len(y), "scope_events": int(y.sum())})
    return rows


def fig(res):
    plt = mo.mpl()
    sub = res[(res["model"] == "selected") & res["arm"].isin(["full_a", "paired_b"]) &
              res["scope"].isin(["development", "temporal", "external"])]
    fig_, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    colors = {"development": "#999999", "temporal": "#0072B2", "external": "#E69F00"}
    short = {"development": "KNHANES 2013-2020 (development, OOF)", "temporal": "KNHANES 2021-2023",
             "external": "NHANES"}
    for k, (ax, arm) in enumerate(zip(axes, ("full_a", "paired_b"))):
        t = sub[sub["arm"] == arm]
        for j, sc in enumerate(("development", "temporal", "external")):
            s = t[t["scope"] == sc].set_index("level").loc[list(LEVELS)]
            x = np.arange(3) + (j - 1) * 0.27
            r = 100 * s["observed_risk"].to_numpy()
            err = 100 * np.vstack([s["observed_risk"] - s["observed_risk_ci_low"],
                                   s["observed_risk_ci_high"] - s["observed_risk"]])
            ax.bar(x, r, width=0.26, color=colors[sc], label=short[sc], yerr=err, capsize=2.5,
                   error_kw={"lw": 0.8})
            for xx, top, rr, pc in zip(x, 100 * s["observed_risk_ci_high"], r, s["pct_of_sample"]):
                ax.text(xx, top + 0.6, f"{rr:.1f}%\n({pc:.0f}%)", ha="center", va="bottom", fontsize=6.8)
        cut = t.iloc[0]
        # 경계값은 소수 둘째 자리 (Table 3의 80% 민감도 기준값 7.97%, 7.85%와 같게)
        ax.set_xticks(range(3), [f"Low\n(<{100 * cut['low_cut']:.2f}%)",
                                 f"Intermediate\n({100 * cut['low_cut']:.2f} to <{100 * cut['high_cut']:.2f}%)",
                                 f"High\n(≥{100 * cut['high_cut']:.2f}%)"])
        ax.set_title(f"({'AB'[k]})  {mo.TIERS[arm]}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted risk category (cut points fixed in development data)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Observed anemia prevalence, % (95% CI)")
    axes[0].set_ylim(0, max(45, 100 * sub["observed_risk_ci_high"].max() + 9))
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)
    fig_.text(0.5, -0.02, "Labels: observed prevalence (share of the sample in the category).", ha="center",
              fontsize=8)
    fig_.tight_layout()
    fig_.savefig(OUT / "Fig_risk_levels.png")
    plt.close(fig_)


def table(res):
    import docx
    from docx.enum.section import WD_ORIENT
    from docx.shared import Pt
    doc = docx.Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Pt(54))
    first = True
    for model in ("selected", "parsimonious"):
        if not first:
            doc.add_page_break()
        first = False
        no = "9" if model == "selected" else "S7"
        mo._para(doc, f"Table {no}. Three-level risk categories of the {MODEL_LABEL[model].lower()}: observed "
                      f"anemia prevalence by category", size=10, bold=True)
        header = ["Tier / cohort", "Category", "n (% of sample)", "Anemia, n (% of all cases)",
                  "Observed prevalence, % (95% CI)", "Mean predicted, %", "Likelihood ratio",
                  "Weighted population %", "Weighted prevalence, % (95% CI)"]
        body, bold = [], []
        for arm in ("full_a", "paired_a", "paired_b"):
            t = res[(res["model"] == model) & (res["arm"] == arm)]
            c = t.iloc[0]
            tier = {"full_a": "Tier A (full sample)", "paired_a": "Tier A (paired sample)",
                    "paired_b": "Tier B (paired sample)"}[arm]
            bold.append(len(body))
            body.append([f"{tier}: low <{100 * c['low_cut']:.2f}%, intermediate {100 * c['low_cut']:.2f}% to "
                         f"<{100 * c['high_cut']:.2f}%, high ≥{100 * c['high_cut']:.2f}%"] + [""] * 8)
            for sc in ("development", "temporal", "external", "external_2011-2018", "external_2021-2023"):
                s = t[t["scope"] == sc].set_index("level")
                for i, lev in enumerate(LEVELS):
                    r = s.loc[lev]
                    body.append([SCOPE_LABEL[sc] if i == 0 else "", lev,
                                 f"{r['n']:,} ({r['pct_of_sample']:.1f})",
                                 f"{r['events']:,} ({r['pct_of_all_cases']:.1f})",
                                 f"{100 * r['observed_risk']:.1f} ({100 * r['observed_risk_ci_low']:.1f}-"
                                 f"{100 * r['observed_risk_ci_high']:.1f})",
                                 f"{100 * r['mean_predicted_risk']:.1f}", f"{r['likelihood_ratio']:.2f}",
                                 *(["N/A", "N/A"] if sc == "external" else [
                                 f"{r['weighted_pct_of_population']:.1f}",
                                 f"{100 * r['weighted_observed_risk']:.1f} "
                                 f"({100 * r['weighted_observed_risk_ci_low']:.1f}-"
                                 f"{100 * r['weighted_observed_risk_ci_high']:.1f})"])])
        tb = mo._table(doc, header, body, widths=[5.2, 2.0, 2.6, 2.8, 3.2, 1.8, 1.6, 1.9, 3.2], bold_rows=bold)
        for r in bold:
            row = tb.rows[r + 1]
            row.cells[0].merge(row.cells[-1])
        mo._para(doc, "Cut points were derived once in the development data from out-of-fold predicted "
                      "probabilities and applied unchanged to the validation cohorts: the low/intermediate "
                      "cut-point is the pre-specified screening threshold giving 80% sensitivity, and the "
                      "intermediate/high cut-point is the probability above which 10% of nonanemic development "
                      "participants fall (90% specificity). Low = screen negative; intermediate + high = screen "
                      "positive. Likelihood ratio = proportion of anemic participants in the category divided "
                      "by the proportion of nonanemic participants in the category. Weighted estimates use "
                      "survey weights with Taylor-linearized 95% CIs (strata and PSU). Development-row values "
                      "are out-of-fold and include the data used to set the cut points. N/A: not applicable (pooled NHANES "
                      "periods use different weights; weighted estimates are shown by period).", size=8, italic=True)
    doc.save(OUT / "Table_risk_levels.docx")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, cuts = [], {}
    for arm in ARMS:
        m = meta(arm)
        for model in ("selected", "parsimonious"):
            fr = frames(arm, model, m)
            info = json.loads(((ev.RUNS / arm / "model.json") if model == "selected" else
                               (ev.RUNS / arm / "parsimony" / "model.json")).read_text(encoding="utf-8"))
            lo = info["thresholds"]["sensitivity_80"]
            d = fr["development"]
            hi = spec_threshold(d["anemia"].to_numpy(int), d["p"].to_numpy(float))
            assert hi > lo
            cuts[f"{arm}/{model}"] = {"low_intermediate_sensitivity_80": lo, "intermediate_high_specificity_90": hi}
            for scope, df in fr.items():
                rows += summarize(arm, model, scope, df, lo, hi)
    res = pd.DataFrame(rows)
    # 검증: 중간+고위험 = 기존 민감도 80% 선별 양성과 동일
    for arm in ARMS:
        t = res[(res["arm"] == arm) & (res["model"] == "selected") & (res["scope"] == "temporal")]
        flagged = t[t["level"] != "Low"]["pct_of_sample"].sum()
        j = json.loads((ev.RES / f"validation_{arm}.json").read_text(encoding="utf-8"))
        ref = j["temporal/overall/selected"]["classification"]["sensitivity_80"]["flagged_pct"]["estimate"]
        assert abs(flagged - ref) < 1e-9, (arm, flagged, ref)
    res.to_csv(OUT / "risk_levels.csv", index=False, encoding="utf-8-sig")
    pl.write_json(OUT / "thresholds.json", cuts)
    fig(res)
    table(res)
    pd.set_option("display.width", 250)
    show = res[res["scope"].isin(["development", "temporal", "external"])]
    print(show[["arm", "model", "scope", "level", "pct_of_sample", "observed_risk", "mean_predicted_risk",
                "pct_of_all_cases", "likelihood_ratio"]].round(3).to_string(index=False))
    print(json.dumps(cuts, indent=1))
    print("risk levels done")


if __name__ == "__main__":
    main()
