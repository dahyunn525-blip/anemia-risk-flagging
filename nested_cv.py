"""개발 자료 내부검증: 5×5 중첩 교차검증 성능 요약 (부트스트랩 낙관도 보정 대체).

외측 폴드마다 고정 설정 선별·튜닝·모형 선택을 처음부터 다시 했으므로, 외측 폴드 예측은 튜닝과 선택까지 포함한
개발 과정 전체의 성능을 추정한다. pipeline.py train이 저장한 outer{k}_outer_predictions.csv 5개를 모아 개발 자료의
결과변수와 결합한다(개발 자료만 사용, 시간·외부검증 자료는 읽지 않음).

- selected: 폴드별로 선택된 모형의 예측(개발 과정 전체의 성능, 주 결과)
- fixed_*: 고정 설정 7개 / tuned_*: 모든 폴드에서 튜닝된 모형(기준 로지스틱 포함)
출력: results/nested_cv_performance.csv, results/nested_cv_folds.csv
사용법: python nested_cv.py full_a paired_a paired_b
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import evaluate as ev

SAMPLES = {"full_a": "tier_a_full", "paired_a": "paired_ab", "paired_b": "paired_ab"}
OUTER = 5


def load(arm):
    ck = ev.RUNS / arm / "checkpoints"
    files = [ck / f"outer{k}_outer_predictions.csv" for k in range(1, OUTER + 1)]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise SystemExit(f"{arm}: 외측 폴드 예측 없음 {missing}")
    pred = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    data = pd.read_csv(ev.HERE / "data" / f"{SAMPLES[arm]}.csv.gz", usecols=["pid", "split", "anemia"], low_memory=False)
    dev = data[data["split"] == "development"]
    df = pred.merge(dev[["pid", "anemia"]], on="pid", how="left", validate="one_to_one")
    assert df["anemia"].notna().all() and len(df) == len(dev), f"{arm}: 개발 자료와 외측 예측 대상자 불일치"
    return df


def summarize(arm, seed):
    df = load(arm)
    y = df["anemia"].to_numpy(int)
    cols = ["selected"] + [c for c in df.columns if (c.startswith("fixed_") or c.startswith("tuned_")) and df[c].notna().all()]
    rows = []
    for col in cols:
        p = df[col].to_numpy(float)
        est = ev.metrics(y, p)
        reps = None
        if col == "selected":  # 주 결과만 개인 단위 bootstrap 2,000회 95% CI
            reps = ev.iid_boot(lambda i: ev.metrics(y[i], p[i], full=False) | dict(
                zip(("calibration_intercept", "calibration_slope"), ev.calib_glm(y[i], p[i]))), len(y), seed)
        for k, v in est.items():
            lo, hi = ev.ci([r[k] for r in reps if k in r]) if reps is not None else (np.nan, np.nan)
            rows.append({"arm": arm, "predictor": col, "metric": k, "estimate": v, "ci_low": lo, "ci_high": hi,
                         "n": len(y), "events": int(y.sum())})
    folds = []
    for k, g in df.groupby("outer_fold"):
        yk = g["anemia"].to_numpy(int)
        folds.append({"arm": arm, "outer_fold": k, "selected_model": g["selected_model"].iloc[0], "n": len(g),
                      "events": int(yk.sum()), "auroc_selected": roc_auc_score(yk, g["selected"]),
                      "oe_selected": yk.mean() / g["selected"].mean()})
    return rows, folds


def main():
    arms = sys.argv[1:] or list(SAMPLES)
    ev.RES.mkdir(exist_ok=True)
    perf, folds = [], []
    for i, arm in enumerate(arms):
        r, f = summarize(arm, ev.SEED + 101 + i)
        perf += r
        folds += f
    pd.DataFrame(perf).to_csv(ev.RES / "nested_cv_performance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(folds).to_csv(ev.RES / "nested_cv_folds.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(folds).to_string(index=False))


if __name__ == "__main__":
    main()
