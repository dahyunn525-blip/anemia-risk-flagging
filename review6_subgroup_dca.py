"""하위집단별 결정곡선분석과 보정 곡선 (사후 분석).

동결 모델 예측(selected)과 기준선 모델 예측(baseline)을 그대로 쓴다. 모델은 다시 적합하지 않는다.
- 하위집단: 남성, 폐경 전 여성, 폐경 후 여성(관측 폐경 상태), NHANES 인종·민족 6군
- DCA: 임계 확률 1%-30%, 전원 검사·기준선 모델 대비 순편익 차이, 하위집단 안에서 1000회 부트스트랩
- 보정: O/E, 보정 기울기, ICI (원 모델, 외부검증은 10겹 교차검증 로지스틱 재보정 후도 함께)
- 그림: results/manuscript/figS10_subgroup_calibration.png

실행: python -c "import review6_subgroup_dca as r; r.main()"
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.nonparametric.smoothers_lowess import lowess

import evaluate as ev
import review4_posthoc as r4
import manuscript_outputs2 as mo2
import fig_style as fs

OUT = ev.RES / "review6"
FIG = ev.RES / "manuscript" / "figS10_subgroup_calibration.png"
ARMS = {"full_a": "Tier A", "paired_b": "Tier B"}
SEX_GROUPS = [("Sex and menopausal status", "Men"), ("Menopausal status (observed)", "Premenopausal women"),
              ("Menopausal status (observed)", "Postmenopausal women")]
KEY_T = (0.05, 0.10, 0.20)


def groups(df):
    g = r4.subgroup_masks(df)
    out = {"Men": g[("Sex", "Men")],
           "Premenopausal women": g[("Menopausal status (observed)", "Premenopausal women")],
           "Postmenopausal women": g[("Menopausal status (observed)", "Postmenopausal women")]}
    if df["country"].iloc[0] == "NHANES":
        for lab in r4.RACE.values():
            out[lab] = g[("Race and ethnicity", lab)]
    return out


def calib_stats(y, p):
    oe = y.mean() / p.mean()
    _, slope, _ = r4.calib(y, p)
    return {"oe_ratio": oe, "calibration_slope": slope, "ici": r4.ici(y, p)}


def run_set(arm, split, grp, y, ps, seed):
    est = r4._dca_stat(y, ps, r4.DCA_T, np.arange(len(y)))
    seeds = [seed * 100003 + j for j in range(r4.B)]
    res = Parallel(n_jobs=r4.JOBS, backend="loky")(
        delayed(r4._dca_chunk)(y, ps, list(c)) for c in np.array_split(seeds, r4.JOBS))
    sm = r4.summarize_reps(est, [x for c in res for x in c])
    rows = []
    for t in r4.DCA_T:
        row = {"arm": arm, "split": split, "group": grp, "n": len(y), "events": int(y.sum()),
               "prevalence": y.mean(), "threshold": t, "nb_test_all": sm[f"all_{t}"]}
        for key in ("nb", "diff_all", "diff_base"):
            nm = f"model_{key}_{t}"
            row[key], row[key + "_ci_low"], row[key + "_ci_high"] = sm[nm], sm[nm + "_ci_low"], sm[nm + "_ci_high"]
        row["baseline_nb"] = sm[f"baseline_nb_{t}"]
        row["benefit_vs_test_all"] = bool(row["diff_all_ci_low"] > 0)
        row["benefit_vs_both"] = bool(row["diff_all_ci_low"] > 0 and row["diff_base_ci_low"] > 0)
        rows.append(row)
    return rows


def summarize(dca, cal):
    out = []
    for (arm, split, grp), g in dca.groupby(["arm", "split", "group"], sort=False):
        ok = g.loc[g["benefit_vs_both"], "threshold"]
        ok_all = g.loc[g["benefit_vs_test_all"], "threshold"]
        r = {"arm": arm, "split": split, "group": grp, "n": g["n"].iloc[0], "events": g["events"].iloc[0],
             "prevalence": g["prevalence"].iloc[0], "imprecise": bool(g["events"].iloc[0] < 100),
             "thresholds_benefit_vs_test_all": f"{ok_all.min():.2f}-{ok_all.max():.2f} ({len(ok_all)} of {len(g)})" if len(ok_all) else "none",
             "thresholds_benefit_vs_both": f"{ok.min():.2f}-{ok.max():.2f} ({len(ok)} of {len(g)})" if len(ok) else "none"}
        for t in KEY_T:
            x = g[np.isclose(g["threshold"], t)].iloc[0]
            for k in ("nb", "diff_all", "diff_base"):
                r[f"{k}_{t:.2f}"] = x[k]
                r[f"{k}_{t:.2f}_ci_low"], r[f"{k}_{t:.2f}_ci_high"] = x[k + "_ci_low"], x[k + "_ci_high"]
        out.append(r)
    s = pd.DataFrame(out)
    return s.merge(cal, on=["arm", "split", "group"], how="left")


def figure(curves):
    plt = fs.setup()
    cols = ["#000000", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    layout = [("temporal", "sex"), ("external", "sex"), ("external", "race")]
    fig, axes = plt.subplots(2, 3, figsize=(fs.WIDTH, 5.5))
    lim = 0.5
    handles = {}
    for r, arm in enumerate(ARMS):
        for c, (split, kind) in enumerate(layout):
            ax = axes[r, c]
            sexlabs = [g for _, g in SEX_GROUPS]
            labs = [g for g in curves[(arm, split)] if (g in sexlabs) == (kind == "sex")]
            for k, lab in enumerate(labs):
                y, p = curves[(arm, split)][lab]
                lo, hi = np.quantile(p, [0.01, 0.99])
                o = np.argsort(p)
                sm_ = np.clip(lowess(y, p, frac=0.75, it=0, return_sorted=False)[o], 0, 1)
                keep = (p[o] >= lo) & (p[o] <= hi)
                ax.plot(p[o][keep], sm_[keep], color=cols[k % len(cols)], lw=1.1, label=lab)
            ax.plot([0, lim], [0, lim], color="grey", ls=":", lw=0.8)
            ax.set(xlim=(0, lim), ylim=(0, lim))
            ax.set_aspect("equal")
            ax.grid(color=fs.GRID, lw=0.5)
            if r == 1:
                ax.set_xlabel("Predicted probability")
            if c == 0:
                ax.set_ylabel("Observed proportion")
            title = {"temporal": "Temporal", "external": "External"}[split]
            fs.panel_label(ax, "ABCDEF"[3 * r + c], x=-0.08)
            if r == 0 and c in (0, 2):
                handles[c] = ax.get_legend_handles_labels()
    leg1 = fig.legend(*handles[0], loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=1, fontsize=6.5,
                      title="Panels A, B, D, and E", title_fontsize=6.5, handlelength=1.6)
    leg1._legend_box.align = "left"
    leg2 = fig.legend(*handles[2], loc="lower left", bbox_to_anchor=(0.36, 0.0), ncol=2, fontsize=6.5,
                      title="Panels C and F", title_fontsize=6.5, handlelength=1.6)
    leg2._legend_box.align = "left"
    fig.tight_layout(rect=(0, 0.11, 1, 1), h_pad=1.4, w_pad=0.8)
    fig.savefig(FIG, dpi=300)
    plt.close(fig)


def redraw():
    """계산 결과는 그대로 두고 그림만 다시 그린다."""
    curves = {}
    for arm in ARMS:
        for split in ("temporal", "external"):
            _, df, _, _ = r4.load_split(arm, split)
            y, p = df["anemia"].to_numpy(int), df["selected"].to_numpy(float)
            curves[(arm, split)] = {g: (y[m], p[m]) for g, m in groups(df).items()}
    figure(curves)


def main():
    OUT.mkdir(exist_ok=True)
    dca_rows, cal_rows, curves = [], [], {}
    k = 0
    for arm in ARMS:
        for split in ("temporal", "external"):
            _, df, _, _ = r4.load_split(arm, split)
            y_all = df["anemia"].to_numpy(int)
            p_all, b_all = df["selected"].to_numpy(float), df["baseline"].to_numpy(float)
            recal = mo2.updating_predictions(df)[1]["logistic"] if split == "external" else None
            curves[(arm, split)] = {}
            for grp, m in groups(df).items():
                y, p, b = y_all[m], p_all[m], b_all[m]
                k += 1
                dca_rows += run_set(arm, split, grp, y, {"model": p, "baseline": b}, ev.SEED + 9100 + k)
                c = {"arm": arm, "split": split, "group": grp} | {f"frozen_{a}": v for a, v in calib_stats(y, p).items()}
                if recal is not None:
                    c |= {f"recalibrated_{a}": v for a, v in calib_stats(y, recal[m]).items()}
                cal_rows.append(c)
                curves[(arm, split)][grp] = (y, p)
                print(arm, split, grp, len(y), int(y.sum()), flush=True)
    dca = pd.DataFrame(dca_rows)
    dca.to_csv(OUT / "subgroup_dca.csv", index=False, encoding="utf-8-sig")
    summ = summarize(dca, pd.DataFrame(cal_rows))
    summ.to_csv(OUT / "subgroup_dca_summary.csv", index=False, encoding="utf-8-sig")
    figure(curves)
    pd.set_option("display.width", 250)
    print(summ[["arm", "split", "group", "n", "events", "thresholds_benefit_vs_test_all", "thresholds_benefit_vs_both",
                "nb_0.10", "diff_base_0.10", "diff_base_0.10_ci_low", "diff_base_0.10_ci_high", "frozen_oe_ratio",
                "frozen_calibration_slope", "frozen_ici"]].round(3).to_string())


if __name__ == "__main__":
    main()
