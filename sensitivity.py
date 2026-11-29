"""민감도 분석 3개(Word §16 중 선택): 최종 모형 규격(로지스틱, 연속형 4절점 RCS)만 조건을 바꿔 다시 적합.

S1 완전사례: 개발·검증 모두 예측변수 결측이 없는 사람만(구조적 비해당은 결측 아님). 대치 없음.
S2 CKD·암 제외: 개발·검증 모두 CKD(의사진단 또는 eGFR<60)·암 진단자 제외. 제외 후 개발 자료로 MICE 다시 적합.
   암: KNHANES DC1-7·11·12_dg=1(2023년은 문항 없음), NHANES MCQ220=1.
S3 조사가중치 적합: 주 분석과 같은 개발 대치자료(final_mice/train.npy)에 정규화 가중치를 관측치 가중으로 넣어 적합.
비교 기준: 같은 평가 대상자에서 주 분석 최종 모형의 저장된 예측.
결과: results/sensitivity/
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import pyreadstat

import evaluate as ev
import mice_engine as me
import models as md
import pipeline as pl

OUT = ev.RES / "sensitivity"
ARMS_S = ("full_a", "paired_b")
B = 1000
JOBS = 10


TOL = 1e-10  # Tier B 무벌점 RCS 로지스틱은 우도면이 평평해 기본 tol(1e-4)에서는 해가 수치적으로 흔들림


def lr_model(features):
    return md.Model("lr", {}, features, pl.MAN["categorical"], pl.STRUCT, 0)


def _tight(est):
    est.set_params(tol=TOL, max_iter=50000)
    return est


def fit_lr(features, x, y, w=None):
    mod = lr_model(features)
    if w is None:
        return mod.fit(x, y)  # models.py의 수정된 LR(tol 1e-10, BLAS 1스레드)
    # Model.fit과 동일하되 관측치 가중치 사용
    mod.knots = {j: np.unique(np.quantile(x[:, j], [0.05, 0.35, 0.65, 0.95]))
                 for j, v in enumerate(features) if v not in mod.levels}
    m = mod._matrix(x)
    mod.est = _tight(md.make_estimator("lr", {}, 0))
    mod.center, mod.scale = m.mean(axis=0), m.std(axis=0)
    mod.scale[mod.scale == 0] = 1
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        mod.est.fit((m - mod.center) / mod.scale, y, sample_weight=w)
    assert mod.est.n_iter_[0] < 50000, "not converged"
    return mod


# ----------------------------------------------------------------------------- CKD·암 표지
def ckd_flag(df):
    female = df["sex"].to_numpy() == 2
    kappa, alpha = np.where(female, 0.7, 0.9), np.where(female, -0.241, -0.302)
    r = df["creatinine"].to_numpy(float) / kappa
    egfr = 142 * np.minimum(r, 1) ** alpha * np.maximum(r, 1) ** -1.2 * 0.9938 ** df["age"].to_numpy(float) \
        * np.where(female, 1.012, 1)
    return (df["kidney_history"].to_numpy() == 1) | (egfr < 60)


def cancer_pids():
    out = set()
    root = ev.ROOT / "data"
    for y in range(13, 24):
        path = root / "knhanes" / f"HN{y:02d}_ALL(SAS)" / f"hn{y:02d}_all.sas7bdat"
        _, meta = pyreadstat.read_sas7bdat(path, metadataonly=True)
        cols = [c for c in meta.column_names if c.startswith("DC") and c.endswith("_dg")]
        if not cols:
            print(f"  KNHANES 20{y}: cancer items absent", flush=True)
            continue
        id_col = next(c for c in meta.column_names if c.lower() == "id")
        d, _ = pyreadstat.read_sas7bdat(path, usecols=[id_col] + cols)
        d = d.rename(columns={id_col: "id"})
        hit = (d[cols] == 1).any(axis=1)
        out |= set("KN" + d.loc[hit, "id"].astype(str))
    for s in ("G", "H", "I", "J", "L"):
        d = pd.read_sas(root / "nhanes" / f"MCQ_{s}.xpt", format="xport")
        out |= set("NH" + d.loc[d["MCQ220"] == 1, "SEQN"].astype(int).astype(str))
    return out


# ----------------------------------------------------------------------------- 평가
def summarize(y, p_s, p_m, w, seed, p_saved=None):
    """민감도 모형(p_s)·주 모형(p_m) 지표, AUROC 차이의 쌍체 부트스트랩 CI, DeLong p."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    from sklearn.metrics import roc_auc_score
    aucs, diffs = [], []
    for _ in range(B):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        a, b = roc_auc_score(y[i], p_s[i]), roc_auc_score(y[i], p_m[i])
        aucs.append((a, b))
        diffs.append(a - b)
    aucs = np.array(aucs)
    row = {"n": len(y), "events": int(y.sum())}
    for tag, p, k in (("sens", p_s, 0), ("main", p_m, 1)):
        mm = ev.metrics(y, p)
        row |= {f"{tag}_{m}": mm[m] for m in ("auroc", "auprc", "brier", "oe_ratio", "calibration_intercept",
                                               "calibration_slope", "ici")}
        row[f"{tag}_auroc_ci_low"], row[f"{tag}_auroc_ci_high"] = np.percentile(aucs[:, k], [2.5, 97.5])
        if w is not None:
            wm = ev.metrics(y, p, w, full=False)
            row[f"{tag}_weighted_auroc"], row[f"{tag}_weighted_oe_ratio"] = wm["auroc"], wm["oe_ratio"]
    if p_saved is not None:
        row["saved_main_auroc"] = ev.metrics(y, p_saved, full=False)["auroc"]
    row["auroc_diff"] = row["sens_auroc"] - row["main_auroc"]
    row["auroc_diff_ci_low"], row["auroc_diff_ci_high"] = np.percentile(diffs, [2.5, 97.5])
    row["delong_p"] = ev.delong(y, p_s, p_m)["p_value"] if np.abs(p_s - p_m).max() > 1e-12 else np.nan
    return row


def holdout(arm, split):
    df, _ = ev.load(arm.name, split)
    return df


_REF = {}


def reference(arm):
    """주 모형 규격(같은 개발 대치자료)을 완전 수렴으로 재적합한 예측(pid 색인). 비교 기준."""
    if arm.name in _REF:
        return _REF[arm.name]
    train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
    mods = [fit_lr(arm.features, np.asarray(train[m]), arm.y) for m in range(train.shape[0])]
    mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
    out = {}
    for split in ("temporal", "external"):
        df = holdout(arm, split)
        x, appl = arm.matrix(df)
        xs = mice.transform(x, me.pid_keys(df["pid"]), appl)
        out[split] = pd.Series(np.mean([mod.predict(xi) for mod, xi in zip(mods, xs)], axis=0), index=df["pid"])
    _REF[arm.name] = (mods, mice, out)
    pl.log(arm.run, "sensitivity reference (fully converged main specification) fitted")
    return _REF[arm.name]


# ----------------------------------------------------------------------------- S1
def s1_complete_case(arm, seed):
    rows = []
    cc = ~np.isnan(arm.x).any(axis=1)
    mod = fit_lr(arm.features, arm.x[cc], arm.y[cc])
    pl.log(arm.run, f"sensitivity S1 complete-case: development {cc.sum()}/{len(cc)}")
    for k, split in enumerate(("temporal", "external")):
        df = holdout(arm, split)
        x, _ = arm.matrix(df)
        keep = ~np.isnan(x).any(axis=1)
        y = df.loc[keep, "anemia"].to_numpy(int)
        p_s = mod.predict(x[keep])
        p_m = reference(arm)[2][split].loc[df.loc[keep, "pid"]].to_numpy()
        w = ev.weight_column(arm.name, df)[keep]
        rows.append({"analysis": "S1 complete-case", "arm": arm.name, "split": split,
                     "development_n": int(cc.sum()), "development_events": int(arm.y[cc].sum()),
                     **summarize(y, p_s, p_m, w, seed + k, df.loc[keep, "selected"].to_numpy(float))})
    return rows


# ----------------------------------------------------------------------------- S2
def s2_exclude(arm, cancer, seed):
    rows = []
    excl_dev = ckd_flag(arm.dev) | arm.dev["pid"].isin(cancer).to_numpy()
    keep_idx = np.flatnonzero(~excl_dev)
    folder = arm.run / "sensitivity" / "s2_mice"
    pl.build_cache(arm, folder, keep_idx, {}, pl.seed_for(arm.name, "sensitivity", "s2", "mice"), JOBS,
                   keep_mice=True)
    train = np.load(folder / "train.npy")
    y_tr = arm.y[keep_idx]
    mods = [fit_lr(arm.features, train[m], y_tr) for m in range(len(train))]
    mice = joblib.load(folder / "mice.joblib")
    pl.log(arm.run, f"sensitivity S2 exclude CKD/cancer: development {len(keep_idx)}/{len(excl_dev)}")
    for k, split in enumerate(("temporal", "external")):
        df = holdout(arm, split)
        keep = ~(ckd_flag(df) | df["pid"].isin(cancer).to_numpy())
        sub = df.loc[keep].reset_index(drop=True)
        x, appl = arm.matrix(sub)
        xs = mice.transform(x, me.pid_keys(sub["pid"]), appl)
        p_s = np.mean([mod.predict(xi) for mod, xi in zip(mods, xs)], axis=0)
        y = sub["anemia"].to_numpy(int)
        w = ev.weight_column(arm.name, sub)
        rows.append({"analysis": "S2 exclude CKD and cancer", "arm": arm.name, "split": split,
                     "development_n": len(keep_idx), "development_events": int(y_tr.sum()),
                     "excluded_ckd_dev": int(ckd_flag(arm.dev).sum()),
                     "excluded_cancer_dev": int(arm.dev["pid"].isin(cancer).sum()),
                     **summarize(y, p_s, reference(arm)[2][split].loc[sub["pid"]].to_numpy(), w, seed + k,
                                 sub["selected"].to_numpy(float))})
    return rows


# ----------------------------------------------------------------------------- S3
def s3_weighted(arm, seed):
    rows = []
    train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
    w = ev.weight_column(arm.name, arm.dev)
    w = w / w.mean()
    mods = [fit_lr(arm.features, np.asarray(train[m]), arm.y, w) for m in range(train.shape[0])]
    _, mice, ref = reference(arm)
    for k, split in enumerate(("temporal", "external")):
        df = holdout(arm, split)
        x, appl = arm.matrix(df)
        xs = mice.transform(x, me.pid_keys(df["pid"]), appl)
        p_s = np.mean([mod.predict(xi) for mod, xi in zip(mods, xs)], axis=0)
        p_ref = ref[split].loc[df["pid"]].to_numpy()
        y = df["anemia"].to_numpy(int)
        rows.append({"analysis": "S3 survey-weighted fit", "arm": arm.name, "split": split,
                     "development_n": len(arm.y), "development_events": int(arm.y.sum()),
                     "reference_vs_saved_max_abs_diff": float(np.abs(p_ref - df["selected"]).max()),
                     **summarize(y, p_s, p_ref, ev.weight_column(arm.name, df), seed + k,
                                 df["selected"].to_numpy(float))})
    pl.log(arm.run, "sensitivity S3 survey-weighted fit done")
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["s1", "s2", "s3"]
    cancer = cancer_pids() if "s2" in which else set()
    print(f"cancer pids: {len(cancer)}", flush=True)
    rows = []
    for i, name in enumerate(ARMS_S):
        arm = pl.Arm(name)
        if "s1" in which:
            rows += s1_complete_case(arm, ev.SEED + 700 + 10 * i)
            print(f"{name} S1 done", flush=True)
        if "s3" in which:
            rows += s3_weighted(arm, ev.SEED + 720 + 10 * i)
            print(f"{name} S3 done", flush=True)
        if "s2" in which:
            rows += s2_exclude(arm, cancer, ev.SEED + 710 + 10 * i)
            print(f"{name} S2 done", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "sensitivity_performance.csv", index=False, encoding="utf-8-sig")
    print("sensitivity done", flush=True)


if __name__ == "__main__":
    main()
