"""본문 그림 1-6을 학술지 실제 크기로 다시 그린다.

- 가로 6.6 in(원고 폭 15.5 cm에 거의 그대로 들어감)로 그리고 글자는 8-9 pt, 패널 표시는 12 pt 굵은 A, B, C, D.
- 그림 안의 설명형 제목·표본 수·설명 문장은 없애고 캡션으로 옮긴다 (JMIR: 캡션을 이미지에 넣지 않음).
- 선은 색과 선 모양을 함께 써서 흑백 인쇄에서도 구분된다 (JMIR 그림 안내).
- 값은 기존 분석 결과와 같다(저장된 예측과 동결 모형, 재학습 없음).
출력: results/manuscript/figv2_*.png
"""
import json

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.nonparametric.smoothers_lowess import lowess

import evaluate as ev
import fig_style as fs
import manuscript_outputs as mo
import manuscript_outputs2 as mo2
import pipeline as pl

OUT = ev.RES / "manuscript"
W = fs.WIDTH  # 6.6 in
LAB = 12      # 패널 문자 크기


def setup():
    plt = fs.setup()
    plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7.8, "axes.titlesize": 9, "ytick.major.size": 2.5})
    return plt


def letter(ax, s, x=-0.13, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=LAB, fontweight="bold", va="bottom", ha="left")


# ============================================================================ Figure 1 분석 흐름 (단순화)
def jn(x):
    """JMIR 숫자 표기: 4자리 이하는 쉼표 없이, 5자리 이상은 천 단위 쉼표."""
    x = int(x)
    return f"{x:,}" if abs(x) >= 10000 else str(x)


def figure1(plt):
    """분석 흐름. 상자 높이를 글 분량에 맞춰 빈 공간을 줄이고, 오른쪽 열 아래 빈칸을 없앤다."""
    H = 2.5
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_axis_off()
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)

    def box(x, y, w, h, title, body, fc, center=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec="#444",
                                    lw=0.8))
        if center:  # 제목과 본문을 상자 가운데에 함께 놓는다
            nb = body.count("\n") + 1
            block = 0.17 + 0.15 * nb
            top = y + h / 2 + block / 2
        else:
            top = y + h - 0.08
        ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, top - 0.21, body, ha="center", va="top", fontsize=8.2, linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#444"))

    y0, h = 1.47, 0.98                     # 윗줄
    box(0.02, y0, 1.45, h, "Development", "KNHANES 2013-2020\nTier A n = 44,947\nTier B n = 43,652", "#DDEDF7")
    box(1.67, y0, 1.55, h, "Model development", "6 algorithms\n5 × 5 nested CV\nMICE within folds", "#f2f2f2")
    box(3.42, y0, 1.2, h, "Final model", "Logistic\nregression\n(RCS)", "#DDF2EC")
    xr, wr = 4.87, 1.71                    # 오른쪽 열
    box(xr, 1.95, wr, 0.50, "Temporal", "KNHANES 2021-2023", "#FCF9DC")
    box(xr, 1.25, wr, 0.63, "External", "NHANES 2011-2018,\n2021-2023", "#FCF0D6")
    box(xr, 0.05, wr, 1.07, "Updating", "Recalibration-in-the-large,\nlogistic recalibration,\nmodel revision",
        "#FBEADF", center=True)
    arrow(1.47, y0 + h / 2, 1.67, y0 + h / 2)
    arrow(3.22, y0 + h / 2, 3.42, y0 + h / 2)
    arrow(4.62, y0 + h * 0.72, xr, 2.20)
    arrow(4.62, y0 + h * 0.30, xr, 1.56)
    arrow(xr + wr / 2, 1.25, xr + wr / 2, 1.12)
    # 평가 항목
    ax.add_patch(FancyBboxPatch((0.02, 0.05), 4.6, 1.07, boxstyle="round,pad=0.02,rounding_size=0.06", fc="#ffffff",
                                ec="#444", lw=0.8))
    ax.text(2.32, 1.04, "Evaluation", ha="center", va="top", fontsize=9, fontweight="bold")
    items = ["Discrimi-\nnation", "Calibration", "Clinical\nutility", "Subgroups\nand fairness", "SHAP\nexplanations",
             "Sensitivity\nanalyses"]
    for i, t in enumerate(items):
        x = 0.1 + i * 0.755
        ax.add_patch(FancyBboxPatch((x, 0.13), 0.69, 0.70, boxstyle="round,pad=0.02,rounding_size=0.05",
                                    fc="#f7f7fb", ec="#999", lw=0.6))
        ax.text(x + 0.345, 0.48, t, ha="center", va="center", fontsize=7.6, linespacing=1.2)
    arrow(4.02, y0, 4.02, 1.12)
    fig.savefig(OUT / "figv2_1_workflow.png")
    plt.close(fig)


# ============================================================================ Figure 2 참가자 흐름 (가로, 코호트별 한 줄)
EXCL = {"age>=19": "Aged <19 years", "age>=20": "Aged <20 years",
        "health examination/MEC": "No MEC examination", "valid Hb and sex": "No valid hemoglobin or sex",
        "pregnancy exclusion": "Pregnant",
        "S4 20-44 women RIDEXPRG=2": "Women aged 20-44 years,\npregnancy not ruled out",
        "Tier A missing<=50%": ">50% of predictors missing"}


def figure2(plt):
    """참가자 흐름. JMIR 흐름도(Park 2025 e67525)처럼 무채색 상자, 굵은 글씨는 표본 이름만,
    제외 사유는 왼쪽 정렬·숫자는 오른쪽 정렬로 정리한다. 수치는 분석 자료에서 다시 계산한다."""
    counts = mo2.flow_counts()
    events = {}
    for sample in ("tier_a_full", "paired_ab"):
        d = pd.read_csv(pl.DATA / f"{sample}.csv.gz", usecols=["split", "anemia"])
        for s, g in d.groupby("split"):
            events[(sample, s)] = (len(g), int(g.anemia.sum()))
    rows = [("development", "KNHANES 2013-2020 (development)"), ("temporal", "KNHANES 2021-2023 (temporal validation)"),
            ("external", "NHANES 2011-2018 and 2021-2023 (external validation)")]
    LS = 0.155                              # 줄 간격(in)
    heights = []
    for c, _ in rows:
        n_lines = sum(1 + EXCL.get(s, s).count("\n") for s, nb, na in counts[c]
                      if nb != na and not s.startswith("paired"))
        heights.append(max(0.84, 0.16 + LS * (n_lines + 1)))
    total = sum(heights) + 0.36 * len(rows)
    fig, ax = plt.subplots(figsize=(W, total))
    ax.set_axis_off()
    ax.set_xlim(0, W)
    ax.set_ylim(0, total)
    GREY, SAMPLE, EDGE = "#F2F2F2", "#DDEDF7", "#555555"

    def rect(x, yc, w, h, fc, ec=EDGE, lw=0.8):
        ax.add_patch(FancyBboxPatch((x, yc - h / 2), w, h, boxstyle="round,pad=0.012,rounding_size=0.03", fc=fc,
                                    ec=ec, lw=lw))

    def arrow(x1, x2, y):
        ax.annotate("", xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#444"))

    def sample_box(x, yc, w, label, n, e):
        rect(x, yc, w, 0.80, SAMPLE)
        ax.text(x + w / 2, yc + 0.24, label, ha="center", va="center", fontsize=8.4, fontweight="bold")
        ax.text(x + w / 2, yc - 0.07, f"n = {jn(n)}\nanemia {jn(e)}\n({100 * e / n:.1f}%)", ha="center",
                va="center", fontsize=8, linespacing=1.3)

    y_top = total
    for (c, title), hgt in zip(rows, heights):
        y_top -= 0.05
        ax.text(0.02, y_top, title, ha="left", va="top", fontsize=8.8, fontweight="bold")
        yc = y_top - 0.25 - hgt / 2
        steps = counts[c]
        main = [s for s in steps if not s[0].startswith("paired")]
        excl = [(EXCL.get(s, s), nb - na) for s, nb, na in main if nb != na]
        n0 = steps[0][1]
        n_a, e_a = events[("tier_a_full", c)]
        paired = [s for s in steps if s[0].startswith("paired")]
        nb, na = paired[0][1], paired[-1][2]
        n_b, e_b = events[("paired_ab", c)]
        assert na == n_b and n0 - sum(v for _, v in excl) == n_a
        # 조사 참여자
        rect(0.02, yc, 0.92, 0.80, GREY)
        ax.text(0.48, yc, f"Survey\nparticipants\nn = {jn(n0)}", ha="center", va="center", fontsize=8, linespacing=1.3)
        arrow(0.94, 1.04, yc)
        # 제외 사유: 사유는 왼쪽, 숫자는 오른쪽
        xe, we = 1.04, 2.12
        rect(xe, yc, we, hgt, "#FFFFFF", ec="#999999")
        lines = [(f"Excluded", jn(n0 - n_a), True)] + [(t, jn(v), False) for t, v in excl]
        n_rows = sum(1 + t.count("\n") for t, _, _ in lines)
        y = yc + (n_rows - 1) * LS / 2
        for t, v, head in lines:
            k = t.count("\n")
            mid = y - LS * k / 2
            ax.text(xe + 0.07, mid, t, ha="left", va="center", fontsize=7.8, linespacing=1.25,
                    fontweight="bold" if head else "normal")
            ax.text(xe + we - 0.07, y, v, ha="right", va="center", fontsize=7.8,
                    fontweight="bold" if head else "normal")
            y -= LS * (1 + k)
        arrow(xe + we, xe + we + 0.10, yc)
        xa = xe + we + 0.10
        sample_box(xa, yc, 1.12, "Tier A sample", n_a, e_a)
        arrow(xa + 1.12, xa + 1.22, yc)
        xb = xa + 1.22
        rect(xb, yc, 0.82, 0.80, "#FFFFFF", ec="#999999")
        ax.text(xb + 0.41, yc, f"Excluded\nfor Tier B\nn = {jn(nb - na)}", ha="center", va="center", fontsize=7.8,
                linespacing=1.3)
        arrow(xb + 0.82, xb + 0.92, yc)
        sample_box(xb + 0.92, yc, W - (xb + 0.92) - 0.02, "Tier B sample", n_b, e_b)
        y_top -= 0.30 + hgt
    fig.savefig(OUT / "figv2_2_flow.png")
    plt.close(fig)


# ============================================================================ Figure 3 ROC (2 x 2)
SHORT = {"lr": "Logistic regression", "elastic": "Elastic net", "rf": "Random forest", "xgb": "XGBoost",
         "lgbm": "LightGBM", "mlp": "Multilayer perceptron"}
DASH = {"lr": "-", "elastic": (0, (5, 2)), "rf": (0, (1, 1.5)), "xgb": (0, (5, 1.5, 1, 1.5)), "lgbm": (0, (8, 2)),
        "mlp": (0, (3, 1, 1, 1, 1, 1))}


def figure3(plt):
    tuned = {a: {m: json.loads((ev.RUNS / a / "model.json").read_text(encoding="utf-8"))["fitted"][m]["tuned"]
                 for m in mo.MODELS} for a in mo.TIERS}
    grid = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(2, 2, figsize=(W, 6.9))
    for r, split in enumerate(("temporal", "external")):
        for k, arm in enumerate(mo.TIERS):
            ax = axes[r, k]
            df = mo.outcome(arm, split)
            y = df["anemia"].to_numpy(int)
            boots = mo.strat_boot(y, ev.SEED + 11 * k + (0 if split == "temporal" else 5))
            for m in mo.MODELS:
                p = df[m].to_numpy(float)
                auc = roc_auc_score(y, p)
                sel = m == "lr"
                band = mo.roc_band(y, p, boots, grid)
                ax.fill_between(grid, band[0], band[1], color=mo.MODEL_COLOR[m], alpha=0.10, lw=0)
                f, t, _ = roc_curve(y, p)
                tag = SHORT[m] + ("*" if sel else "") + ("" if tuned[arm][m] else "†")
                ax.plot(f, t, color=mo.MODEL_COLOR[m], ls=DASH[m], lw=1.9 if sel else 1.0, zorder=5 if sel else 3,
                        label=f"{tag}  {auc:.3f}")
            ax.plot([0, 1], [0, 1], ls=":", color="grey", lw=0.7)
            ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="1 - specificity", ylabel="Sensitivity")
            ax.set_aspect("equal")
            ax.grid(color=fs.GRID, lw=0.5)
            ax.legend(loc="lower right", title="AUROC", title_fontsize=7.8, fontsize=7.2, handlelength=2.6,
                      borderpad=0.2, labelspacing=0.25)
            letter(ax, "ABCD"[2 * r + k], x=-0.2)
    fig.tight_layout(h_pad=1.6, w_pad=1.8)
    fig.savefig(OUT / "figv2_3_roc.png")
    plt.close(fig)


# ============================================================================ Figure 4 보정 (2 x 2)
def figure4(plt):
    styles = {"as_is": ("Original model", "#000000", "-"),
              "intercept": ("Intercept recalibration", "#0072B2", (0, (5, 2))),
              "logistic": ("Logistic recalibration", "#E69F00", (0, (1.5, 1)))}
    fig, axes = plt.subplots(2, 2, figsize=(W, 6.9))
    lim = 0.5
    for r, arm in enumerate(mo.TIERS):
        for c, split in enumerate(("temporal", "external")):
            ax = axes[r, c]
            df = mo.outcome(arm, split)
            if split == "external":
                y, preds = mo2.updating_predictions(df)
            else:
                y = df["anemia"].to_numpy(int)
                preds = {"as_is": df["selected"].to_numpy(float)}
            for key, p in preds.items():
                lab, col, ls = styles[key]
                o = np.argsort(p)
                sm_ = np.clip(lowess(y, p, frac=0.75, it=0, return_sorted=False)[o], 0, 1)
                ax.plot(p[o], sm_, color=col, ls=ls, lw=1.6)
                if key in ("as_is", "logistic"):
                    pm, om, se = mo2.calib_points(y, p)
                    ax.errorbar(pm, om, yerr=1.96 * se, fmt="o" if key == "as_is" else "s", ms=3, color=col,
                                elinewidth=0.7, capsize=1.5)
            ax.plot([0, lim], [0, lim], color="grey", ls=":", lw=0.8)
            ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted probability", ylabel="Observed proportion")
            ax.set_aspect("equal")
            ax.grid(color=fs.GRID, lw=0.5)
            ins = ax.inset_axes([0.58, 0.05, 0.38, 0.17])
            ins.hist(preds["as_is"], bins=50, range=(0, lim), color="#999999")
            ins.set_yticks([])
            ins.set_xticks([])
            for sp in ins.spines.values():
                sp.set_linewidth(0.4)
            letter(ax, "ABCD"[2 * r + c], x=-0.2)
    handles = [Line2D([], [], color=styles[k][1], ls=styles[k][2], lw=1.6, label=styles[k][0]) for k in styles]
    handles += [Line2D([], [], color="#000000", marker="o", ls="none", ms=3, label="Observed by decile (original)"),
                Line2D([], [], color="#E69F00", marker="s", ls="none", ms=3, label="Observed by decile (logistic)"),
                Line2D([], [], color="grey", ls=":", lw=0.8, label="Perfect calibration")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005), columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.6, w_pad=1.8)
    fig.savefig(OUT / "figv2_4_calibration.png")
    plt.close(fig)


# ============================================================================ Figure 5 DCA (1 x 2)
def figure5(plt):
    t = ev.DCA_T
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.6))
    for c, split in enumerate(("temporal", "external")):
        ax = axes[c]
        a = mo.outcome("paired_a", split).set_index("pid")
        b = mo.outcome("paired_b", split).set_index("pid").loc[a.index]
        y = a["anemia"].to_numpy(int)
        prev = y.mean()
        ax.plot(t, [ev.net_benefit(y, a["selected"].to_numpy(float), x) for x in t], color="#0072B2", lw=1.6)
        ax.plot(t, [ev.net_benefit(y, b["selected"].to_numpy(float), x) for x in t], color="#D55E00", lw=1.6)
        # 사후 분석: 나이·성별·폐경 기준선 모형(같은 공복 표본, runs/paired_b/review4)
        base = pd.read_csv(ev.RUNS / "paired_b" / "review4" / f"baseline_{split}.csv").set_index("pid").loc[a.index]
        ax.plot(t, [ev.net_benefit(y, base["baseline"].to_numpy(float), x) for x in t], color="#555555",
                ls=(0, (5, 1.5, 1, 1.5)), lw=1.1)
        if split == "external":
            yb, pb = mo2.updating_predictions(b.reset_index())
            ax.plot(t, [ev.net_benefit(yb, pb["logistic"], x) for x in t], color="#D55E00", ls=(0, (4, 1.5)), lw=1.1)
            ya, pa = mo2.updating_predictions(a.reset_index())
            ax.plot(t, [ev.net_benefit(ya, pa["logistic"], x) for x in t], color="#0072B2", ls=(0, (4, 1.5)), lw=1.1)
        ax.plot(t, prev - (1 - prev) * t / (1 - t), color="grey", lw=0.9, ls=(0, (1, 1)))
        ax.axhline(0, color="black", lw=0.7)
        ax.set(xlim=(0.02, 0.30), ylim=(-0.01, prev + 0.01), xlabel="Threshold probability", ylabel="Net benefit")
        ax.grid(color=fs.GRID, lw=0.5)
        letter(ax, "AB"[c], x=-0.2)
    handles = [Line2D([], [], color="#0072B2", lw=1.6, label="Tier A"),
               Line2D([], [], color="#D55E00", lw=1.6, label="Tier B"),
               Line2D([], [], color="#555555", ls=(0, (5, 1.5, 1, 1.5)), lw=1.1, label="Baseline model"),
               Line2D([], [], color="#666666", ls=(0, (4, 1.5)), lw=1.1, label="After logistic recalibration (panel B)"),
               Line2D([], [], color="grey", ls=(0, (1, 1)), lw=0.9, label="Test all"),
               Line2D([], [], color="black", lw=0.7, label="Test none")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), columnspacing=1.2,
               handlelength=2.4)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2.0)
    fig.savefig(OUT / "figv2_5_dca.png")
    plt.close(fig)


# ============================================================================ Figure 6 SHAP beeswarm (색 막대 하나)
def _swarm(x, rng, nbins=100, height=0.38):
    n = len(x)
    lo, hi = np.nanmin(x), np.nanmax(x)
    quant = np.round(nbins * (x - lo) / (hi - lo + 1e-8))
    inds = np.argsort(quant + rng.standard_normal(n) * 1e-6)
    ys, layer, last = np.zeros(n), 0, None
    for i in inds:
        if quant[i] != last:
            layer = 0
        ys[i] = np.ceil(layer / 2) * ((layer % 2) * 2 - 1)
        layer += 1
        last = quant[i]
    return ys * (height / max(np.abs(ys).max(), 1))


def _colors(raw):
    from matplotlib.colors import to_rgba
    c = np.empty((len(raw), 4))
    ok = ~np.isnan(raw)
    if ok.any():
        lo, hi = np.nanpercentile(raw, [5, 95])
        if hi <= lo:
            lo, hi = np.nanmin(raw), np.nanmax(raw)
        c[ok] = fs.SHAP_CMAP(np.clip((raw[ok] - lo) / (hi - lo if hi > lo else 1), 0, 1))
    c[~ok] = to_rgba(fs.MISSING)
    return c


SHAP_LABEL = {"body_size": "Body size (BMI)", "sex_menopause": "Sex and menopausal status"}


def _beeswarm(ax, phi, raw, units, seed, n_plot=5000):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(phi), size=min(n_plot, len(phi)), replace=False)
    order = np.argsort(-np.abs(phi).mean(axis=0))
    k = len(order)
    for r, j in enumerate(order):
        y0 = k - 1 - r
        if r % 2 == 0:
            ax.axhspan(y0 - 0.5, y0 + 0.5, color=fs.BAND, lw=0, zorder=0)
        x = phi[idx, j]
        ax.scatter(x, y0 + _swarm(x, np.random.default_rng(seed + 100 + r)), c=_colors(raw[idx, j]), s=2.2, lw=0,
                   alpha=0.9, rasterized=True, zorder=2)
    ax.axvline(0, color="#777777", lw=0.6, zorder=1)
    ax.set_yticks(range(k))
    ax.set_yticklabels([SHAP_LABEL.get(units[j], mo.LABEL[units[j]]) for j in order[::-1]], fontsize=7.8)
    ax.set_ylim(-0.6, k - 0.4)
    x = phi[idx]
    pad = 0.04 * (x.max() - x.min())
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_xlabel("SHAP value (log-odds)")
    ax.grid(axis="x", color=fs.GRID, lw=0.5, zorder=0)


def figure6(plt, split="temporal", name="figv2_6_shap.png"):
    shaps = {arm: mo.compute_shap(arm)[2][split] for arm in mo.TIERS}
    rows = [shaps[a]["phi_g"].shape[1] for a in mo.TIERS]
    height = 0.2 * max(rows) + 0.75
    fig = plt.figure(figsize=(W, height))
    bottom, top = 0.55 / height, 1 - 0.25 / height        # 아래 x축 제목, 위 패널 문자 자리
    unit = (top - bottom) / max(rows)                      # 두 패널의 행 간격을 같게
    lefts = (0.245, 0.66)                                  # 변수 이름 자리(왼쪽 약 1.6 in)를 패널마다 따로 둔다
    axes = []
    for k, arm in enumerate(mo.TIERS):
        d = shaps[arm]
        h = unit * rows[k]
        ax = fig.add_axes([lefts[k], top - h, 0.235, h])
        _beeswarm(ax, d["phi_g"], d["raw_g"], d["units"], ev.SEED + k)
        axes.append(ax)
    # 패널 문자는 각 패널의 가장 긴 변수 이름 왼쪽 끝에 맞춘다
    renderer = fig.canvas.get_renderer()
    for k, ax in enumerate(axes):
        x0 = min(t.get_window_extent(renderer).x0 for t in ax.get_yticklabels()) / fig.bbox.width
        fig.text(x0, top + 0.012, "AB"[k], fontsize=LAB, fontweight="bold", va="bottom", ha="left")
    cax = fig.add_axes([0.935, bottom + (top - bottom) * 0.45, 0.018, (top - bottom) * 0.3])
    sm = plt.cm.ScalarMappable(cmap=fs.SHAP_CMAP)
    cb = fig.colorbar(sm, cax=cax, ticks=[0, 1])
    cb.ax.set_yticklabels(["Low", "High"])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=0, labelsize=8)
    cb.set_label("Predictor value", fontsize=8.5, labelpad=-6)
    fig.savefig(OUT / name)
    plt.close(fig)


def main():
    import sys
    plt = setup()
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    for k in which:
        {"1": figure1, "2": figure2, "3": figure3, "4": figure4, "5": figure5, "6": figure6}[k](plt)
        print("figure", k, "done", flush=True)


if __name__ == "__main__":
    main()
