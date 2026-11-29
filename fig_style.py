"""논문 그림 공통 스타일.

- 원고 폭(약 15.5 cm)에서 글자가 7-8 pt가 되도록 그림을 실제 크기 가까이(가로 6.6 in)로 그린다.
- 글꼴 Times New Roman (JMIR 원고 틀 권장), 얇은 축선, 옅은 격자, 패널 표시는 왼쪽 위 굵은 A, B, C, D.
- 색은 Okabe-Ito(색각 이상 고려): Tier A 파랑, Tier B 주홍, NHANES 주황, 최종 로지스틱 회귀 검정.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

WIDTH = 6.6                       # in, 원고 15.5 cm로 줄면 약 0.92배
INK = "#222222"                   # 글자·축 색 (순검정보다 부드럽게)
GRID = "#E6E6E6"
BAND = "#F5F5F5"                  # 번갈아 깔리는 행 띠
MISSING = "#BDBDBD"
TIER_COLOR = {"A": "#0072B2", "B": "#D55E00"}
COHORT_COLOR = {"development": "#999999", "temporal": "#0072B2", "external": "#E69F00"}
SHAP_CMAP = LinearSegmentedColormap.from_list("okabe_ito_bw", ["#0072B2", "#CC79A7", "#D55E00"])


def setup():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "DejaVu Sans"], "mathtext.fontset": "stix", "font.size": 7.5,
        "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 7.5,
        "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.linewidth": 0.6,
        "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 7, "legend.frameon": False,
        "text.color": INK, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
    })
    return plt


def panel_label(ax, letter, title=None, x=-0.02, y=1.02):
    """왼쪽 위 굵은 패널 문자와 짧은 제목."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")
    if title:
        ax.text(x + 0.02, y, title, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")
