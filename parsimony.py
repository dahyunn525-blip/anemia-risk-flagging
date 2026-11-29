"""간결 모형(프로토콜 §11.4): 평균 |SHAP| 상위 예측변수만 남기되, 전체 모형 대비 AUROC 하락이 0.01 이하인
가장 적은 변수 수를 고른다. 최종 모형이 세 분석군 모두 로지스틱 회귀이므로 간결 모형도 같은 로지스틱(RCS 포함)이다.

절차(분석군별)
1. 중첩 CV(개발 자료만): 외측 폴드 k마다 외측 훈련 자료로
   (a) 대치 10개 각각에 전체 로지스틱 적합 → 변수별 평균 |SHAP|(대치 평균)로 순위,
   (b) 외측 훈련 자료의 내측 5-fold CV AUROC로 변수 수 선택(상위 k개 AUROC ≥ 전체 AUROC − 0.01인 최소 k),
   (c) 상위 k개 로지스틱을 외측 훈련 자료에 재적합 → 외측 시험 폴드 예측.
   외측 폴드의 대치는 주 분석과 같은 난수로 다시 만들어 동일하다(전체 모형 예측이 주 분석 tuned_lr와 일치하는지 확인).
2. 최종: 개발 자료 전체로 같은 순위·변수 수 선택 → 재적합. 변수 수별 CV 곡선 전체를 저장.
   임계값(민감도 80% 등)은 선택된 간결 모형의 개발 OOF 확률에서 고정한다.
3. 예측: 시간·외부검증 자료의 예측확률을 결과변수 없이 저장.
4. 평가: 정답과 결합해 간결 모형 성능(95% CI, 개인 단위 bootstrap 2,000회)과 전체 모형과의 AUROC 차이를 계산.

체격 묶음: BMI = 체중/키²이므로 완전 수렴한 로지스틱에서 세 변수의 계수가 서로 상쇄돼 개별 SHAP가 부풀려진다
(개별 0.5–0.75, 합 0.1–0.2). 그래서 체중·키·BMI는 하나의 단위(body_size)로 SHAP를 합산해 순위를 매기고,
간결 모형에도 함께 들어가거나 함께 빠진다. 변수 수 k는 이 단위 수로 센다.

SHAP: 로지스틱의 interventional SHAP(배경 = 훈련 자료)은 표준화 설계행렬 열마다 계수 × (값 − 평균)이다.
변수 하나가 여러 열(원-핫, RCS 기저)로 들어가므로 그 열들의 SHAP 합을 변수의 SHAP로 둔다(선형 모형에서 정확).
변수 수 선택용 내측 CV는 단계별로 이미 대치된 훈련 자료를 나눠 쓴다(주 분석처럼 내측 폴드마다 대치를 다시
하지 않음). 이 근사는 변수 수 선택에만 쓰이고, 성능 추정은 외측 폴드·시간·외부검증 자료로만 한다.

사용법: python parsimony.py [all | nested | final | predict | evaluate] --arm full_a [--jobs 10]
"""
import argparse
import json
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss, roc_auc_score

import mice_engine as me
import models as md
import pipeline as pl

DROP = 0.01
M = pl.M_IMPUTATIONS
GROUPS = {"body_size": ("weight", "height", "bmi")}


def units(features):
    """순위 단위: 묶음(GROUPS)은 하나로, 나머지는 변수 하나씩. [(단위 이름, [변수들])]."""
    out, seen = [], set()
    for v in features:
        g = next((n for n, mem in GROUPS.items() if v in mem), None)
        if g is None:
            out.append((v, [v]))
        elif g not in seen:
            seen.add(g)
            out.append((g, [u for u in features if u in GROUPS[g]]))
    return out


def flatten(arm, unit_names):
    mem = dict(units(arm.features))
    return [v for u in unit_names for v in mem[u]]


def out_dir(arm):
    d = arm.run / "parsimony"
    d.mkdir(exist_ok=True)
    return d


# ----------------------------------------------------------------------------- 적합 도구
def _model(features):
    return md.Model("lr", {}, features, pl.MAN["categorical"], pl.STRUCT, 0)


def _shap_one(features, train_file, m, rows, y):
    """대치 m의 훈련 자료에 전체 로지스틱 적합 → 변수별 평균 |SHAP|."""
    x = np.asarray(np.load(train_file, mmap_mode="r")[m])[rows]
    mod = _model(features).fit(x, y)
    z = (mod._matrix(x) - mod.center) / mod.scale
    phi = z * mod.est.coef_[0]
    per, c = {}, 0
    for j, v in enumerate(features):
        if v in mod.levels:
            w = len(mod.levels[v]) - 1
        else:
            w = len(md.rcs_basis(x[:1, j], mod.knots[j]))
        per[v] = phi[:, c:c + w].sum(axis=1)
        c += w
    assert c == phi.shape[1]
    # 단위(묶음은 SHAP 합)별 평균 |SHAP|
    return np.array([np.abs(sum(per[v] for v in mem)).mean() for _, mem in units(features)])


def shap_ranking(arm, train_file, rows, y, jobs):
    res = Parallel(n_jobs=jobs, backend="loky")(
        delayed(_shap_one)(arm.features, train_file, m, rows, y) for m in range(M))
    imp = np.mean(res, axis=0)
    names = [u for u, _ in units(arm.features)]
    order = sorted(range(len(names)), key=lambda j: (-imp[j], j))
    return [names[j] for j in order], {names[j]: float(imp[j]) for j in order}


def _fit_pred(features, cols, train_file, m, tr_rows, y_tr, te_rows):
    x = np.asarray(np.load(train_file, mmap_mode="r")[m])
    mod = _model(features).fit(x[tr_rows][:, cols], y_tr)
    return mod.predict(x[te_rows][:, cols])


def cv_auroc(arm, feats, train_file, rows, y, fold_values, jobs):
    """이미 대치된 자료(rows)를 fold_values로 나눈 5-fold CV. OOF 확률(대치 평균)의 AUROC·log-loss."""
    cols = [arm.features.index(v) for v in feats]
    folds = [(rows[fold_values != j], rows[fold_values == j], y[fold_values != j]) for j in range(1, 6)]
    res = Parallel(n_jobs=jobs, backend="loky")(
        delayed(_fit_pred)(feats, cols, train_file, m, tr, ytr, te) for tr, te, ytr in folds for m in range(M))
    prob = np.empty(len(rows))
    for f, (tr, te, ytr) in enumerate(folds):
        pos = np.where(fold_values == f + 1)[0]
        prob[pos] = np.mean(res[f * M:(f + 1) * M], axis=0)
    return {"auroc": roc_auc_score(y, prob), "log_loss": log_loss(y, prob)}, prob


def choose_k(arm, ranking, train_file, rows, y, fold_values, jobs, full_curve=False):
    """전체 모형 CV AUROC를 먼저 구하고, 상위 k개 단위(k=1부터) AUROC ≥ 전체 − 0.01인 최소 k를 고른다."""
    p = len(ranking)
    full, _ = cv_auroc(arm, arm.features, train_file, rows, y, fold_values, jobs)
    curve = {p: full}
    chosen = None
    for k in range(1, p):
        s, _ = cv_auroc(arm, flatten(arm, ranking[:k]), train_file, rows, y, fold_values, jobs)
        curve[k] = s
        if chosen is None and s["auroc"] >= full["auroc"] - DROP:
            chosen = k
            if not full_curve:
                break
    if chosen is None:
        chosen = p
    return chosen, full, curve


def _fit_rows(feats, cols, train_file, m, rows, y):
    return _model(feats).fit(np.asarray(np.load(train_file, mmap_mode="r")[m])[rows][:, cols], y)


def fit_all(arm, feats, train_file, rows, y, jobs):
    cols = [arm.features.index(v) for v in feats]
    return Parallel(n_jobs=jobs, backend="loky")(
        delayed(_fit_rows)(feats, cols, train_file, m, rows, y) for m in range(M))


# ----------------------------------------------------------------------------- 1. 중첩 CV
def nested(arm, jobs):
    od = out_dir(arm)
    all_idx = np.arange(len(arm.dev))
    for k in range(1, 6):
        done = od / f"outer{k}.json"
        if done.is_file():
            continue
        label = f"outer{k}"
        pl.log(arm.run, f"parsimony {label}: start")
        tr = all_idx[arm.dev["outer_fold"].to_numpy() != k]
        te = all_idx[arm.dev["outer_fold"].to_numpy() == k]
        folder = arm.run / "cache" / f"parsimony_{label}"
        # 주 분석과 같은 난수 → 같은 대치(외측 훈련 자료로 적합, 시험 폴드에 고정 적용)
        pl.build_cache(arm, folder, tr, {"test": te}, pl.seed_for(arm.name, label, "outer", "mice"), jobs)
        train_file = folder / "train.npy"
        rows = np.arange(len(tr))
        ranking, imp = shap_ranking(arm, train_file, rows, arm.y[tr], jobs)
        fold_values = arm.dev.loc[tr, f"inner_fold_o{k}"].to_numpy()
        kk, full, curve = choose_k(arm, ranking, train_file, rows, arm.y[tr], fold_values, jobs)
        feats = flatten(arm, ranking[:kk])
        preds = {}
        for key, fs in (("parsimonious", feats), ("full", arm.features)):
            cols = [arm.features.index(v) for v in fs]
            ps = Parallel(n_jobs=jobs, backend="loky")(
                delayed(_fit_test)(fs, cols, train_file, folder / "test.npy", m, arm.y[tr]) for m in range(M))
            preds[key] = np.mean(ps, axis=0)
        pd.DataFrame({"pid": arm.dev.loc[te, "pid"].to_numpy(), "outer_fold": k} | preds).to_csv(
            od / f"outer{k}_predictions.csv", index=False)
        pl.write_json(done, {"k": kk, "units": ranking[:kk], "features": feats, "ranking": ranking,
                             "unit_members": dict(units(arm.features)), "mean_abs_shap": imp,
                             "cv_full": full, "cv_curve": {str(a): b for a, b in curve.items()}, "finished": pl.now()})
        shutil.rmtree(folder, ignore_errors=True)
        pl.log(arm.run, f"parsimony {label}: k={kk}/{len(ranking)} {feats} (CV AUROC full {full['auroc']:.4f}, "
                        f"parsimonious {curve[kk]['auroc']:.4f})")


def _fit_test(feats, cols, train_file, test_file, m, y):
    x = np.asarray(np.load(train_file, mmap_mode="r")[m])
    mod = _model(feats).fit(x[:, cols], y)
    return mod.predict(np.asarray(np.load(test_file, mmap_mode="r")[m])[:, cols])


# ----------------------------------------------------------------------------- 2. 최종
def final(arm, jobs):
    od = out_dir(arm)
    if (od / "model.json").is_file():
        return
    pl.log(arm.run, "parsimony final: start")
    train_file = arm.run / "final_mice" / "train.npy"
    rows = np.arange(len(arm.dev))
    ranking, imp = shap_ranking(arm, train_file, rows, arm.y, jobs)
    fold_values = arm.dev["inner_fold_final"].to_numpy()
    kk, full, curve = choose_k(arm, ranking, train_file, rows, arm.y, fold_values, jobs, full_curve=True)
    feats = flatten(arm, ranking[:kk])
    _, oof = cv_auroc(arm, feats, train_file, rows, arm.y, fold_values, jobs)
    thresholds = pl.fixed_thresholds(arm.y, oof)
    mods = fit_all(arm, feats, train_file, rows, arm.y, jobs)
    joblib.dump(mods, od / "models_parsimonious.joblib", compress=3)
    pd.DataFrame({"pid": arm.dev["pid"].to_numpy(), "oof_parsimonious": oof}).to_csv(
        od / "development_oof_parsimonious.csv", index=False)
    pl.write_json(od / "model.json", {"arm": arm.name, "k": kk, "units": ranking[:kk], "features": feats,
                                      "ranking": ranking, "unit_members": dict(units(arm.features)),
                                      "mean_abs_shap": imp, "cv_full": full,
                                      "cv_curve": {str(a): b for a, b in sorted(curve.items())},
                                      "thresholds": thresholds, "finished": pl.now()})
    pl.log(arm.run, f"parsimony final: k={kk}/{len(ranking)} {feats} thresholds {thresholds}")


# ----------------------------------------------------------------------------- 3. 예측(결과변수 미사용)
def predict(arm, jobs):
    od = out_dir(arm)
    info = json.loads((od / "model.json").read_text(encoding="utf-8"))
    cols = [arm.features.index(v) for v in info["features"]]
    mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
    mods = joblib.load(od / "models_parsimonious.joblib")
    for split in ("temporal", "external"):
        out = od / f"{split}_predictions.csv"
        if out.is_file():
            continue
        frame = arm.holdout_predictors(split)
        x, appl = arm.matrix(frame)
        xs = mice.transform(x, me.pid_keys(frame["pid"]), appl)
        p = np.mean([mod.predict(xi[:, cols]) for mod, xi in zip(mods, xs)], axis=0)
        pd.DataFrame({"pid": frame["pid"], "parsimonious": p}).to_csv(out, index=False)
        pl.log(arm.run, f"parsimony predictions {split}: {len(frame)} rows")


# ----------------------------------------------------------------------------- 4. 평가
def evaluate(arm_name):
    import evaluate as ev
    run = ev.RUNS / arm_name
    od = run / "parsimony"
    info = json.loads((od / "model.json").read_text(encoding="utf-8"))
    seed = ev.SEED + 101
    rows, comps = [], []

    def add(scope, y, p_par, p_full, thresholds):
        est = ev.metrics(y, p_par)
        reps = ev.iid_boot(lambda i: ev.metrics(y[i], p_par[i], full=False) | dict(
            zip(("calibration_intercept", "calibration_slope"), ev.calib_glm(y[i], p_par[i]))), len(y), seed)
        full = ev.metrics(y, p_full)
        for k, v in est.items():
            lo, hi = ev.ci([r[k] for r in reps if k in r])
            rows.append({"arm": arm_name, "scope": scope, "metric": k, "parsimonious": v, "ci_low": lo, "ci_high": hi,
                         "full_model": full[k], "n": len(y), "events": int(y.sum())})
        t = thresholds["sensitivity_80"]
        for k, v in ev.classification(y, p_par, t).items():
            rows.append({"arm": arm_name, "scope": scope, "metric": f"sens80thr_{k}", "parsimonious": v,
                         "ci_low": np.nan, "ci_high": np.nan, "full_model": np.nan, "n": len(y), "events": int(y.sum())})
        d = ev.delong(y, p_par, p_full)
        dreps = ev.iid_boot(lambda i: roc_auc_score(y[i], p_par[i]) - roc_auc_score(y[i], p_full[i]), len(y), seed + 1)
        comps.append({"arm": arm_name, "scope": scope, "k": info["k"], "p": len(info["ranking"]),
                      "n_variables": len(info["features"]), "p_variables": sum(len(m) for m in info["unit_members"].values()),
                      "auroc_parsimonious": d["auroc_1"], "auroc_full": d["auroc_2"], "difference": d["difference"],
                      "diff_ci_low": ev.ci(dreps)[0], "diff_ci_high": ev.ci(dreps)[1], "delong_p": d["p_value"]})

    # 개발 중첩 CV(외측 폴드 예측)
    pred = pd.concat([pd.read_csv(od / f"outer{k}_predictions.csv") for k in range(1, 6)], ignore_index=True)
    data = pd.read_csv(ev.HERE / "data" / f"{ev.ARMS[arm_name]}.csv.gz", usecols=["pid", "split", "anemia"], low_memory=False)
    df = pred.merge(data[data["split"] == "development"][["pid", "anemia"]], on="pid", how="left", validate="one_to_one")
    assert df["anemia"].notna().all()
    main = pd.concat([pd.read_csv(run / "checkpoints" / f"outer{k}_outer_predictions.csv", usecols=["pid", "tuned_lr"])
                      for k in range(1, 6)])
    chk = df.merge(main, on="pid", validate="one_to_one")
    max_diff = float(np.abs(chk["full"] - chk["tuned_lr"]).max())
    y = df["anemia"].to_numpy(int)
    # 개발 단계 임계값은 폴드마다 다르므로 최종 모형 임계값을 참고로 적용
    add("nested_cv", y, df["parsimonious"].to_numpy(float), df["full"].to_numpy(float), info["thresholds"])
    for split in ("temporal", "external"):
        base, _ = ev.load(arm_name, split)
        par = pd.read_csv(od / f"{split}_predictions.csv")
        m = base.merge(par, on="pid", how="left", validate="one_to_one")
        assert m["parsimonious"].notna().all()
        add(split, m["anemia"].to_numpy(int), m["parsimonious"].to_numpy(float), m["selected"].to_numpy(float),
            info["thresholds"])
    folds = [json.loads((od / f"outer{k}.json").read_text(encoding="utf-8")) for k in range(1, 6)]
    summary = {"arm": arm_name, "final_k": info["k"], "final_units": info["units"], "final_features": info["features"],
               "outer_k": [f["k"] for f in folds], "outer_features": [f["features"] for f in folds],
               "check_full_vs_main_tuned_lr_max_abs_diff": max_diff}
    return rows, comps, summary


def evaluate_all(arms):
    import evaluate as ev
    rows, comps, sums, ranks, curves = [], [], [], [], []
    for a in arms:
        r, c, s = evaluate(a)
        rows += r
        comps += c
        sums.append(s)
        info = json.loads((ev.RUNS / a / "parsimony" / "model.json").read_text(encoding="utf-8"))
        for i, v in enumerate(info["ranking"], 1):
            ranks.append({"arm": a, "rank": i, "variable": v, "members": "+".join(info["unit_members"][v]),
                          "mean_abs_shap": info["mean_abs_shap"][v],
                          "in_parsimonious": i <= info["k"]})
        for k, s2 in info["cv_curve"].items():
            curves.append({"arm": a, "k": int(k), "added_variable": info["ranking"][int(k) - 1],
                           "cv_auroc": s2["auroc"], "cv_log_loss": s2["log_loss"],
                           "auroc_drop_vs_full": info["cv_full"]["auroc"] - s2["auroc"]})
    pd.DataFrame(rows).to_csv(ev.RES / "parsimony_performance.csv", index=False)
    pd.DataFrame(comps).to_csv(ev.RES / "parsimony_vs_full.csv", index=False)
    pd.DataFrame(ranks).to_csv(ev.RES / "parsimony_shap_ranking.csv", index=False)
    pd.DataFrame(curves).sort_values(["arm", "k"]).to_csv(ev.RES / "parsimony_cv_curve.csv", index=False)
    (ev.RES / "parsimony_summary.json").write_text(json.dumps(sums, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "nested", "final", "predict", "evaluate"])
    ap.add_argument("--arm", nargs="+", default=list(pl.ARMS), choices=list(pl.ARMS))
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    if a.stage in ("all", "nested", "final", "predict"):
        for name in a.arm:
            arm = pl.Arm(name)
            t = time.time()
            for st, fn in (("nested", nested), ("final", final), ("predict", predict)):
                if a.stage in ("all", st):
                    fn(arm, a.jobs)
            pl.log(arm.run, f"parsimony {a.stage} finished in {(time.time() - t) / 3600:.2f} h")
    if a.stage in ("all", "evaluate"):
        evaluate_all(a.arm)
        print("parsimony evaluate done", flush=True)


if __name__ == "__main__":
    main()
