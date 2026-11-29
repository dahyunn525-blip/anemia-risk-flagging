"""KNHANES 개발 → 동결 모델 생성 파이프라인 (프로토콜 §10-§12, Top-3 선별 절차).

단계(arm별): train(5x5 중첩 CV + 최종 선택·재적합) → bootstrap(개발 자료 200회 낙관도 보정) → predict(시간·외부검증 확률).
정답 결합과 성능 평가는 evaluate.py에서만 한다. 이 파일은 시간검증·외부검증의 결과변수를 읽지 않는다.
"""
import argparse
import gc
import json
import shutil
import time
import zlib
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

import mice_engine as me
import models as md

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RUNS = HERE / "runs"
MAN = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
SEED = MAN["seed"]
# 계산량 조정: 대치 20→10개(프로토콜 m=10-20 범위), 튜닝 100→50회.
# 체인별 난수가 [seed, c]로 고정되어 기존 20개 캐시의 앞 10개는 m=10 적합과 동일하므로 그대로 재사용한다.
M_IMPUTATIONS = 10
SWEEPS = 10
TRIALS = 50            # 시도 수(완주 + 가지치기 중단 포함)
PRUNE_STARTUP = 10     # 처음 10회 완주 전에는 가지치기 없음
PRUNE_WARMUP = 1       # 내측 폴드 2개 이상 평가한 뒤부터 가지치기
TOP_N = 3
# 튜닝 제외 모형. CatBoost는 처음에 여기서 튜닝만 제외했다가 이후 후보 목록(md.CANDIDATES)에서 아예 뺐다.
NO_TUNE = ()
BOOTSTRAPS = 200
STRUCT = {"menopause": "menopause_applicable", "parity": "parity_applicable"}
ARMS = {"full_a": ("tier_a_full", "A"), "paired_a": ("paired_ab", "A"), "paired_b": ("paired_ab", "B")}
OUTCOME_COLUMNS = ("anemia", "hb", "mcv", "hb_lt11", "microcytic_anemia")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(run, msg):
    line = f"{now()} {msg}"
    print(line, flush=True)
    with open(run / "training.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def seed_for(*parts):
    return zlib.crc32("|".join(map(str, (SEED,) + parts)).encode()) & 0x7FFFFFFF


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    tmp.replace(path)


# ------------------------------------------------------------------------ 자료
class Arm:
    def __init__(self, name):
        self.name = name
        sample, tier = ARMS[name]
        self.features = MAN["tier_a"] + (MAN["tier_b_add"] if tier == "B" else [])
        self.spec = me.Spec(self.features, MAN["categorical"], STRUCT)
        frame = pd.read_csv(DATA / f"{sample}.csv.gz", low_memory=False)
        self.dev = frame[frame["split"] == "development"].reset_index(drop=True)
        self._holdout_path = DATA / f"{sample}.csv.gz"
        self.y = self.dev["anemia"].to_numpy().astype(int)
        self.x, self.appl = self.matrix(self.dev)
        self.keys = me.pid_keys(self.dev["pid"])
        self.run = RUNS / name
        self.run.mkdir(parents=True, exist_ok=True)

    def matrix(self, frame):
        x = frame[self.features].copy()
        for v, a in STRUCT.items():
            x.loc[frame[a] == 0, v] = me.STRUCTURAL
        return x.to_numpy(float), {v: frame[a].to_numpy() == 1 for v, a in STRUCT.items()}

    def holdout_predictors(self, split):
        """시간·외부검증 예측 입력만 반환(결과변수 열은 읽지 않음)."""
        cols = ["pid", "split"] + self.features + list(STRUCT.values())
        frame = pd.read_csv(self._holdout_path, usecols=cols, low_memory=False)
        frame = frame[frame["split"] == split].reset_index(drop=True)
        assert not set(OUTCOME_COLUMNS) & set(frame.columns)
        return frame

    def sub(self, idx):
        return self.x[idx], self.y[idx], {k: a[idx] for k, a in self.appl.items()}, self.keys[idx]


# ------------------------------------------------------------------------ 대치 캐시
def _impute_chain(spec, seed, c, x_tr, y_tr, a_tr, targets):
    mice = me.MICE(spec, m=M_IMPUTATIONS, sweeps=SWEEPS, seed=seed)
    tr = mice.fit_transform(x_tr, y_tr, a_tr, chains=[c])[0]
    outs = [mice.transform(xt, kt, at, chains=[c])[0] for xt, kt, at in targets]
    return tr.astype(np.float32), [o.astype(np.float32) for o in outs], mice.chains[c]


def build_cache(arm, folder, train_idx, target_sets, seed, jobs, keep_mice=False):
    """train_idx로 MICE 적합(관측 빈혈 포함), target_sets(이름->idx 또는 (x,keys,appl))에 고정 적용."""
    done = folder / "done.json"
    if done.is_file():
        return
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    x_tr, y_tr, a_tr, _ = arm.sub(train_idx)
    names, targets = [], []
    for name, t in target_sets.items():
        names.append(name)
        if isinstance(t, tuple):
            targets.append(t)
        else:
            xt, _, at, kt = arm.sub(t)
            targets.append((xt, kt, at))
    res = Parallel(n_jobs=jobs, backend="loky")(
        delayed(_impute_chain)(arm.spec, seed, c, x_tr, y_tr, a_tr, targets) for c in range(M_IMPUTATIONS))
    np.save(folder / "train.npy", np.stack([r[0] for r in res]))
    for i, name in enumerate(names):
        np.save(folder / f"{name}.npy", np.stack([r[1][i] for r in res]))
    if keep_mice:
        mice = me.MICE(arm.spec, m=M_IMPUTATIONS, sweeps=SWEEPS, seed=seed)
        x_full = x_tr
        mice.design = me.Design(arm.spec, x_full)
        mice.order = [j for j, v in enumerate(arm.spec.features) if v not in me.ALWAYS_OBSERVED]
        mice.observed_pool = {j: x_full[~np.isnan(x_full[:, j]), j] for j in mice.order}
        mice.chains = {c: res[c][2] for c in range(M_IMPUTATIONS)}
        joblib.dump(mice, folder / "mice.joblib", compress=3)
    write_json(done, {"train_n": len(train_idx), "targets": names, "seed": seed, "finished": now()})
    del res
    gc.collect()


# ------------------------------------------------------------------------ 적합·예측
def _fit_predict(name, params, features, seed, train_file, target_files, m, y_tr, threads=1):
    xtr = np.load(train_file, mmap_mode="r")[m]
    model = md.Model(name, params, features, MAN["categorical"], STRUCT, seed, threads).fit(np.asarray(xtr), y_tr)
    return [model.predict(np.asarray(np.load(f, mmap_mode="r")[m])) for f in target_files]


def pooled_predictions(arm, name, params, folder, y_tr, target_names, jobs, seed):
    """M_IMPUTATIONS개 완성 자료별 모형의 예측확률을 개인 단위로 평균(대치별 모형 → 확률 평균)."""
    files = [folder / f"{t}.npy" for t in target_names]
    res = Parallel(n_jobs=jobs, backend="loky")(
        delayed(_fit_predict)(name, params, arm.features, seed, folder / "train.npy", files, m, y_tr)
        for m in range(M_IMPUTATIONS))
    return [np.mean([r[i] for r in res], axis=0) for i in range(len(target_names))]


def cv_score(arm, name, params, folds, jobs, seed):
    """folds: [(folder, train_idx, val_idx)]. 내측 CV의 OOF 확률을 모아 log-loss와 AUROC."""
    tasks, files = [], []
    for folder, tr, va in folds:
        for m in range(M_IMPUTATIONS):
            tasks.append(delayed(_fit_predict)(name, params, arm.features, seed, folder / "train.npy",
                                               [folder / "val.npy"], m, arm.y[tr]))
    res = Parallel(n_jobs=jobs, backend="loky")(tasks)
    idx, prob = [], []
    for f, (folder, tr, va) in enumerate(folds):
        idx.append(va)
        prob.append(np.mean([res[f * M_IMPUTATIONS + m][0] for m in range(M_IMPUTATIONS)], axis=0))
    idx, prob = np.concatenate(idx), np.concatenate(prob)
    y = arm.y[idx]
    return {"log_loss": log_loss(y, prob), "auroc": roc_auc_score(y, prob)}, idx, prob


def select(scores):
    """Word 프로토콜 §11.4: 내측 CV log-loss 최저 모형을 기준으로, 그 모형과 AUROC 차이가 <0.01인 모형이 있으면
    그중 더 단순하거나 해석 가능한 모형(md.CANDIDATES 순서가 앞선 모형)을 택한다.
    """
    ranked = sorted(scores, key=lambda n: (scores[n]["log_loss"], md.CANDIDATES.index(n)))
    lowest = ranked[0]
    near = [n for n in scores if abs(scores[n]["auroc"] - scores[lowest]["auroc"]) < 0.01]
    best = min(near, key=md.CANDIDATES.index)
    return best, ranked


def tune(arm, label, name, folds, jobs, seed):
    out = arm.run / "checkpoints" / f"{label}_{name}_tuned.json"
    if out.is_file():
        return json.loads(out.read_text(encoding="utf-8"))
    storage = optuna.storages.JournalStorage(
        optuna.storages.journal.JournalFileBackend(
            str(arm.run / "optuna_journal.log"),
            lock_obj=optuna.storages.journal.JournalFileOpenLock(str(arm.run / "optuna_journal.log"))))
    # Median pruning: 같은 내측 폴드까지의 누적 OOF log-loss가 이전 시도들의 중앙값보다 나쁘면 중단
    pruner = optuna.pruners.MedianPruner(n_startup_trials=PRUNE_STARTUP, n_warmup_steps=PRUNE_WARMUP)
    study = optuna.create_study(study_name=f"{label}_{name}", storage=storage, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed), pruner=pruner, load_if_exists=True)
    for t in study.trials:
        if t.state == optuna.trial.TrialState.RUNNING:
            study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
    done_states = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)

    def objective(trial):
        params = md.suggest(trial, name)
        idx, prob = [], []
        for j, (folder, tr, va) in enumerate(folds, 1):
            res = Parallel(n_jobs=jobs, backend="loky")(
                delayed(_fit_predict)(name, params, arm.features, seed, folder / "train.npy",
                                      [folder / "val.npy"], m, arm.y[tr]) for m in range(M_IMPUTATIONS))
            idx.append(va)
            prob.append(np.mean([r[0] for r in res], axis=0))
            y, p = arm.y[np.concatenate(idx)], np.concatenate(prob)
            trial.report(log_loss(y, p), step=j)
            if j < len(folds) and trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("auroc", roc_auc_score(y, p))  # 5개 폴드 완주 시 cv_score와 동일한 값
        return log_loss(y, p)

    def progress(study, trial):
        n = len(study.get_trials(states=done_states))
        if n % 5 == 0 or n == 1:
            pruned = len(study.get_trials(states=(optuna.trial.TrialState.PRUNED,)))
            log(arm.run, f"{label} {name}: {n}/{TRIALS} trials (pruned {pruned}), best log-loss {study.best_value:.5f}")

    remaining = TRIALS - len(study.get_trials(states=done_states))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, callbacks=[progress])
    best = study.best_trial
    params = md.suggest(optuna.trial.FixedTrial(best.params), name)
    result = {"params": params, "log_loss": best.value, "auroc": best.user_attrs["auroc"],
              "trials": len(study.get_trials(states=done_states)),
              "completed": len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))),
              "pruned": len(study.get_trials(states=(optuna.trial.TrialState.PRUNED,)))}
    write_json(out, result)
    return result


def screen_tune_select(arm, label, folds, jobs):
    """Top-3 절차: 고정 설정 후보(md.CANDIDATES, 6개) 내측 CV → LR을 뺀 나머지 중 AUROC 상위 3개 튜닝 → 선택.

    NO_TUNE 모형은 고정 설정으로만 비교(선별·예측 표에는 남음). 기존 선별 파일도 같은 규칙으로 다시 정한다.
    """
    ck = arm.run / "checkpoints"
    ck.mkdir(exist_ok=True)
    screen_file = ck / f"{label}_screening.json"
    if screen_file.is_file():
        screen = json.loads(screen_file.read_text(encoding="utf-8"))
    else:
        screen = {"fixed": {}}
        for name in md.CANDIDATES:
            s, _, _ = cv_score(arm, name, md.SCREEN_PARAMS[name], folds, jobs, seed_for(arm.name, label, name))
            screen["fixed"][name] = s
            log(arm.run, f"{label} screening {name}: AUROC {s['auroc']:.4f} log-loss {s['log_loss']:.5f}")
    others = [n for n in md.CANDIDATES if n != "lr" and n not in NO_TUNE]
    top = sorted(others, key=lambda n: (-screen["fixed"][n]["auroc"], screen["fixed"][n]["log_loss"],
                                        md.CANDIDATES.index(n)))[:TOP_N]
    if screen.get("selected_for_tuning") != top:
        if "selected_for_tuning" in screen:
            screen["selected_for_tuning_superseded"] = screen["selected_for_tuning"]
            log(arm.run, f"{label}: 튜닝 대상 변경 {screen['selected_for_tuning']} -> {top} "
                         f"(튜닝 제외 {list(NO_TUNE)}, 계산량 사유)")
        screen["selected_for_tuning"] = top
        screen["excluded_from_tuning"] = list(NO_TUNE)
        write_json(screen_file, screen)
    log(arm.run, f"{label}: tuning {screen['selected_for_tuning']}")
    tuned = {}
    for name in screen["selected_for_tuning"]:
        tuned[name] = tune(arm, label, name, folds, jobs, seed_for(arm.name, label, name, "tpe"))
    scores = {"lr": screen["fixed"]["lr"]} | {n: {"log_loss": t["log_loss"], "auroc": t["auroc"]} for n, t in tuned.items()}
    best, ranked = select(scores)
    params = {"lr": {}} | {n: t["params"] for n, t in tuned.items()}
    decision = {"screening": screen, "tuned": tuned, "comparison": scores, "ranked_by_log_loss": ranked,
                "selected": best, "selected_params": params[best]}
    write_json(ck / f"{label}_selection.json", decision)
    log(arm.run, f"{label}: selected {best}")
    return decision, params


def dev_folds(arm, label, fold_col, idx_pool, jobs, keep=False):
    """idx_pool 안에서 fold_col(1..5)로 내측 CV 캐시를 만든다."""
    folds = []
    fold_values = arm.dev.loc[idx_pool, fold_col].to_numpy()
    for j in range(1, 6):
        tr, va = idx_pool[fold_values != j], idx_pool[fold_values == j]
        folder = arm.run / "cache" / f"{label}_i{j}"
        build_cache(arm, folder, tr, {"val": va}, seed_for(arm.name, label, j, "mice"), jobs)
        folds.append((folder, tr, va))
    return folds


def train(arm, jobs):
    all_idx = np.arange(len(arm.dev))
    outer_rows = []
    for k in range(1, 6):
        label = f"outer{k}"
        done_file = arm.run / "checkpoints" / f"{label}_outer_predictions.csv"
        if done_file.is_file():
            continue
        log(arm.run, f"{label}: start")
        tr = all_idx[arm.dev["outer_fold"].to_numpy() != k]
        te = all_idx[arm.dev["outer_fold"].to_numpy() == k]
        folds = dev_folds(arm, label, f"inner_fold_o{k}", tr, jobs)
        decision, params = screen_tune_select(arm, label, folds, jobs)
        folder = arm.run / "cache" / f"{label}_outer"
        build_cache(arm, folder, tr, {"test": te}, seed_for(arm.name, label, "outer", "mice"), jobs)
        preds = {"pid": arm.dev.loc[te, "pid"].to_numpy(), "outer_fold": k}
        for name in md.CANDIDATES:  # 고정 설정 후보 전체(선별 전 비교용)
            preds[f"fixed_{name}"] = pooled_predictions(arm, name, md.SCREEN_PARAMS[name], folder, arm.y[tr], ["test"],
                                                        jobs, seed_for(arm.name, label, name))[0]
        for name, p in params.items():  # 기준 LR + 튜닝 3개
            preds[f"tuned_{name}"] = pooled_predictions(arm, name, p, folder, arm.y[tr], ["test"], jobs,
                                                        seed_for(arm.name, label, name, "final"))[0]
        preds["selected"] = preds[f"tuned_{decision['selected']}"]
        preds["selected_model"] = decision["selected"]
        pd.DataFrame(preds).to_csv(done_file, index=False)
        shutil.rmtree(arm.run / "cache", ignore_errors=True)  # 해당 외측 폴드 캐시 정리
        log(arm.run, f"{label}: done ({decision['selected']})")
    # 최종: 개발 자료 전체에서 같은 선별·튜닝·선택 → 재적합
    if (arm.run / "model.json").is_file():
        return
    label = "final"
    folds = dev_folds(arm, label, "inner_fold_final", all_idx, jobs)
    decision, params = screen_tune_select(arm, label, folds, jobs)
    # 선택 모형의 개발 OOF 확률(임계값 사전 고정용)
    _, oof_idx, oof = cv_score(arm, decision["selected"], decision["selected_params"], folds, jobs,
                               seed_for(arm.name, label, decision["selected"], "final"))
    thresholds = fixed_thresholds(arm.y[oof_idx], oof)
    folder = arm.run / "final_mice"
    build_cache(arm, folder, all_idx, {"dev": all_idx}, seed_for(arm.name, "final", "mice"), jobs, keep_mice=True)
    fitted = {}
    fit_list = {"selected": (decision["selected"], decision["selected_params"])}
    for name in md.CANDIDATES:  # 비교 표(Table 2)용: LR·튜닝 모형은 튜닝값, 나머지는 고정 설정
        fit_list[name] = (name, params.get(name, md.SCREEN_PARAMS[name]))
    for key, (name, p) in fit_list.items():
        seed = seed_for(arm.name, "final", name, "final")
        mods = Parallel(n_jobs=jobs, backend="loky")(
            delayed(_fit_full)(name, p, arm.features, seed, folder / "train.npy", m, arm.y) for m in range(M_IMPUTATIONS))
        joblib.dump(mods, arm.run / f"models_{key}.joblib", compress=3)
        fitted[key] = {"algorithm": name, "params": p, "tuned": name in params}
    pd.DataFrame({"pid": arm.dev.loc[oof_idx, "pid"].to_numpy(), "oof_selected": oof}).to_csv(
        arm.run / "development_oof_selected.csv", index=False)
    shutil.rmtree(arm.run / "cache", ignore_errors=True)
    write_json(arm.run / "model.json", {"arm": arm.name, "features": arm.features, "selected": decision["selected"],
                                         "selected_params": decision["selected_params"], "fitted": fitted,
                                         "thresholds": thresholds, "development_n": len(arm.dev),
                                         "development_events": int(arm.y.sum()), "finished": now()})
    log(arm.run, f"final model: {decision['selected']} thresholds {thresholds}")


def _fit_full(name, params, features, seed, train_file, m, y):
    x = np.asarray(np.load(train_file, mmap_mode="r")[m])
    return md.Model(name, params, features, MAN["categorical"], STRUCT, seed).fit(x, y)


def fixed_thresholds(y, p):
    """§13.1: (i) 민감도 80% 확률, (ii) 개발 유병률, (iii) Youden(비교용). 개발 OOF 확률에서 고정."""
    # 민감도 80%: 확률 내림차순 누적 진양성 비율이 처음 0.80 이상이 되는 확률(동률은 함께 양성)
    o = np.argsort(-p, kind="stable")
    ps, ys = p[o], y[o]
    tp = np.cumsum(ys)
    last_of_tie = np.r_[ps[1:] != ps[:-1], True]
    ok = np.where(last_of_tie & (tp / ys.sum() >= 0.80))[0]
    sens80 = float(ps[ok[0]])
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    youden = float(thr[np.argmax(tpr - fpr)])
    return {"sensitivity_80": sens80, "development_prevalence": float(y.mean()), "youden": youden}


# ------------------------------------------------------------------------ 낙관도 보정
def perf(y, p):
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression
    lp = logit(np.clip(p, 1e-7, 1 - 1e-7))
    slope = LogisticRegression(C=np.inf).fit(lp[:, None], y).coef_[0, 0]
    import statsmodels.api as sm
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "log_loss": log_loss(y, p), "calibration_slope": slope, "calibration_intercept": citl,
            "oe_ratio": y.mean() / p.mean()}


def bootstrap(arm, jobs):
    info = json.loads((arm.run / "model.json").read_text(encoding="utf-8"))
    name, params = info["selected"], info["selected_params"]
    out = arm.run / "development_optimism.csv"
    rows = pd.read_csv(out).to_dict("records") if out.is_file() else []
    all_idx = np.arange(len(arm.dev))
    if not (arm.run / "development_apparent.json").is_file():
        mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
        mods = joblib.load(arm.run / "models_selected.joblib")
        xs = mice.transform(arm.x, arm.keys, arm.appl)
        p = np.mean([m.predict(x) for m, x in zip(mods, xs)], axis=0)
        write_json(arm.run / "development_apparent.json", perf(arm.y, p))
    for b in range(len(rows), BOOTSTRAPS):
        rng = np.random.default_rng(seed_for(arm.name, "bootstrap", b))
        bi = rng.integers(0, len(arm.dev), len(arm.dev))
        folder = arm.run / "cache" / f"boot{b}"
        # 부트스트랩 표본 안의 중복 대상자는 같은 ID → 고정 대치 난수를 행 번호로 구분
        xb, _, ab, _ = arm.sub(bi)
        kb = me.pid_keys([f"{arm.dev.at[i, 'pid']}#{r}" for r, i in enumerate(bi)])
        build_cache(arm, folder, bi, {"boot": (xb, kb, ab), "orig": all_idx},
                    seed_for(arm.name, "bootstrap", b, "mice"), jobs)
        pb, po = pooled_predictions(arm, name, params, folder, arm.y[bi], ["boot", "orig"], jobs,
                                    seed_for(arm.name, "bootstrap", b, "fit"))
        app, test = perf(arm.y[bi], pb), perf(arm.y, po)
        rows.append({"replicate": b} | {f"apparent_{k}": v for k, v in app.items()} | {f"test_{k}": v for k, v in test.items()})
        pd.DataFrame(rows).to_csv(out, index=False)
        shutil.rmtree(folder, ignore_errors=True)
        if b % 10 == 9 or b == 0:
            log(arm.run, f"bootstrap {b + 1}/{BOOTSTRAPS}")


# ------------------------------------------------------------------------ 시간·외부검증 예측
def predict(arm, jobs):
    info = json.loads((arm.run / "model.json").read_text(encoding="utf-8"))
    mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
    for split in ("temporal", "external"):
        out = arm.run / f"{split}_predictions.csv"
        if out.is_file():
            continue
        frame = arm.holdout_predictors(split)
        x, appl = arm.matrix(frame)
        xs = mice.transform(x, me.pid_keys(frame["pid"]), appl)
        res = {"pid": frame["pid"]}
        for key in info["fitted"]:
            mods = joblib.load(arm.run / f"models_{key}.joblib")
            res[key] = np.mean([m.predict(xi) for m, xi in zip(mods, xs)], axis=0)
        pd.DataFrame(res).to_csv(out, index=False)
        log(arm.run, f"predictions {split}: {len(frame)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "bootstrap", "predict"])
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    arm = Arm(a.arm)
    t = time.time()
    {"train": train, "bootstrap": bootstrap, "predict": predict}[a.stage](arm, a.jobs)
    log(arm.run, f"{a.stage} finished in {(time.time() - t) / 3600:.2f} h")


if __name__ == "__main__":
    main()
