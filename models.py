"""프로토콜 §11.1 후보 알고리즘, 폴드 내부 인코딩·표준화·스플라인, 하이퍼파라미터 탐색 공간."""
import numpy as np
import pandas as pd

from mice_engine import STRUCTURAL

# 단순·해석 용이 순서(선택 규칙에서 AUROC 차이 <0.01이면 앞선 모형 우선)
# 후보 6개(단순·해석 가능한 순서). CatBoost는 후보에서 제외: 자체 범주형 처리 시 단일 적합 최대 9분대로
# 튜닝이 불가능한 수준이고, 원-핫으로 바꾸면 XGBoost·LightGBM과 같은 부스팅 모형이 됨. 외측 폴드 1·2의 기본 설정
# AUROC는 기준 로지스틱과 같은 수준(0.7797 대 0.7797, 0.7779 대 0.7753). 아래 "cat" 코드는 기록용으로 남김.
CANDIDATES = ("lr", "elastic", "rf", "xgb", "lgbm", "mlp")

# 후보 선별용 고정 설정(Top-3 선별 절차; 각 라이브러리 기본값 수준)
SCREEN_PARAMS = {
    "lr": {},
    "elastic": {"C": 1.0, "l1_ratio": 0.5},
    "rf": {"n_estimators": 100, "max_features": "sqrt", "min_samples_leaf": 1},
    "xgb": {"n_estimators": 100, "max_depth": 6, "learning_rate": 0.3},
    "lgbm": {"n_estimators": 100, "num_leaves": 31, "learning_rate": 0.1},
    "cat": {"iterations": 100, "depth": 6, "learning_rate": 0.1},
    "mlp": {"layers": 1, "units": 100, "dropout": 0.0, "weight_decay": 1e-4, "lr": 1e-3},
}


def suggest(trial, name):
    """§11.1 핵심 튜닝 항목에 대응하는 탐색 공간."""
    if name == "elastic":  # λ(=1/C), α(l1_ratio)
        return {"C": trial.suggest_float("C", 1e-3, 100, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0)}
    if name == "rf":  # 나무 수, mtry, 최소 노드 크기
        return {"n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
                "max_features": trial.suggest_float("max_features", 0.1, 1.0),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True)}
    if name == "xgb":  # 학습률, 깊이, 나무 수, 서브샘플, 정규화
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True)}
    if name == "lgbm":  # 잎 수, 학습률, 최소 자식 표본 수
        return {"n_estimators": trial.suggest_int("n_estimators", 100, 1000, step=50),
                "num_leaves": trial.suggest_int("num_leaves", 7, 127, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 200, log=True)}
    if name == "cat":  # 깊이, 학습률, L2
        return {"iterations": trial.suggest_int("iterations", 100, 1000, step=50),
                "depth": trial.suggest_int("depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 30, log=True)}
    if name == "mlp":  # 층, 유닛, 드롭아웃, weight decay
        return {"layers": trial.suggest_int("layers", 1, 3),
                "units": trial.suggest_categorical("units", [16, 32, 64, 128]),
                "dropout": trial.suggest_float("dropout", 0.0, 0.5),
                "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
                "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True)}
    if name == "lr":
        return {}
    raise ValueError(name)


def rcs_basis(values, knots):
    """Harrell 제한 삼차 스플라인(선형항 + k-2개 비선형항)."""
    k = len(knots)
    if k < 3:
        return [values]
    t = knots
    norm = (t[-1] - t[0]) ** 2
    cube = lambda u: np.maximum(u, 0) ** 3
    out = [values]
    for j in range(k - 2):
        out.append((cube(values - t[j]) - cube(values - t[-2]) * (t[-1] - t[j]) / (t[-1] - t[-2])
                    + cube(values - t[-1]) * (t[-2] - t[j]) / (t[-1] - t[-2])) / norm)
    return out


class TorchMLP:
    """PyTorch 다층 퍼셉트론. 훈련 자료 내부 10%로 조기 종료(검증 정답 미사용)."""

    # batch 256→1024: 단일 대치 자료 시험에서 적합 시간 77s→7s, 검증 log-loss·AUROC 동등
    def __init__(self, layers, units, dropout, weight_decay, lr, seed, max_epochs=200, patience=10, batch=1024):
        self.p = dict(layers=layers, units=units, dropout=dropout, weight_decay=weight_decay, lr=lr)
        self.seed, self.max_epochs, self.patience, self.batch = seed, max_epochs, patience, batch

    def fit(self, X, y):
        import torch
        from torch import nn
        torch.set_num_threads(1)  # 병렬 작업자당 1스레드(결과 재현성·과다 스레드 방지)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(len(X))
        n_val = max(int(0.1 * len(X)), 1)
        va, tr = idx[:n_val], idx[n_val:]
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        mods, width = [], X.shape[1]
        for _ in range(self.p["layers"]):
            mods += [nn.Linear(width, self.p["units"]), nn.ReLU(), nn.Dropout(self.p["dropout"])]
            width = self.p["units"]
        mods.append(nn.Linear(width, 1))
        net = nn.Sequential(*mods)
        opt = torch.optim.AdamW(net.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"])
        lossf = nn.BCEWithLogitsLoss()
        best, best_state, wait = np.inf, None, 0
        gen = torch.Generator().manual_seed(self.seed)
        trt = torch.tensor(tr)
        for _ in range(self.max_epochs):
            net.train()
            perm = trt[torch.randperm(len(trt), generator=gen)]
            for s in range(0, len(perm), self.batch):
                b = perm[s:s + self.batch]
                opt.zero_grad()
                loss = lossf(net(Xt[b]).squeeze(1), yt[b])
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                vl = lossf(net(Xt[va]).squeeze(1), yt[va]).item()
            if vl < best - 1e-5:
                best, wait = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        net.load_state_dict(best_state)
        self.net = net
        return self

    def predict_proba(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            z = self.net(torch.tensor(X, dtype=torch.float32)).squeeze(1).numpy()
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])


def make_estimator(name, params, seed, threads=1):
    if name == "lr":
        # 무벌점 RCS 로지스틱은 우도면이 평평해(Tier B 조건수 ~1e15) 기본 tol=1e-4에서 조기 종료됨.
        # 완전 수렴(tol 1e-10)으로 변경. params로 tol·max_iter를 넘기면 그 값을 쓴다(이전 설정 재현 검증용).
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=np.inf, solver="lbfgs", **({"tol": 1e-10, "max_iter": 50000} | dict(params)))
    if name == "elastic":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(solver="saga", max_iter=5000, tol=1e-4, random_state=seed, **params)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=seed, n_jobs=threads, **params)
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(tree_method="hist", eval_metric="logloss", n_jobs=threads, random_state=seed, **params)
    if name == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(verbosity=-1, n_jobs=threads, random_state=seed, deterministic=True,
                              force_row_wise=True, **params)
    if name == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(verbose=False, allow_writing_files=False, random_seed=seed, thread_count=threads,
                                  loss_function="Logloss", **params)
    if name == "mlp":
        return TorchMLP(seed=seed, **params)
    raise ValueError(name)


class Model:
    """완성(대치) 자료 1개에 대한 예측모형. 인코딩·표준화·스플라인 절점은 훈련 자료에서만 계산."""

    def __init__(self, name, params, features, categorical, structural, seed, threads=1):
        self.name, self.params = name, dict(params)
        self.features = list(features)
        self.levels = {}
        for v in self.features:
            if v in categorical:
                lv = list(categorical[v]) + ([STRUCTURAL] if v in structural else [])
                self.levels[v] = lv
        self.seed, self.threads = seed, threads

    def _matrix(self, x):
        if self.name == "cat":
            frame = pd.DataFrame(x, columns=self.features)
            for v in self.levels:
                frame[v] = frame[v].round().astype(int).astype(str)
            return frame
        cols = []
        for j, v in enumerate(self.features):
            if v in self.levels:
                cols.extend([(x[:, j] == lv).astype(float) for lv in self.levels[v][1:]])
            elif self.name == "lr":
                cols.extend(rcs_basis(x[:, j], self.knots[j]))
            else:
                cols.append(x[:, j])
        return np.column_stack(cols)

    def fit(self, x, y):
        if self.name == "lr":
            # 연속형 4절점 RCS(5·35·65·95 백분위, Harrell 권고)
            self.knots = {j: np.unique(np.quantile(x[:, j], [0.05, 0.35, 0.65, 0.95]))
                          for j, v in enumerate(self.features) if v not in self.levels}
        m = self._matrix(x)
        self.est = make_estimator(self.name, self.params, self.seed, self.threads)
        if self.name == "lr":
            # BLAS 1스레드 고정: 스레드 수에 따라 부동소수점 합 순서가 달라져 해가 흔들리는 것을 막음(재현성)
            from threadpoolctl import threadpool_limits
            self.center, self.scale = m.mean(axis=0), m.std(axis=0)
            self.scale[self.scale == 0] = 1
            with threadpool_limits(limits=1):
                self.est.fit((m - self.center) / self.scale, y)
            self.n_iter = int(self.est.n_iter_[0])
            self.converged = self.n_iter < self.est.max_iter
            return self
        if self.name == "cat":
            self.est.fit(m, y, cat_features=list(self.levels))
            return self
        self.center, self.scale = m.mean(axis=0), m.std(axis=0)
        self.scale[self.scale == 0] = 1
        self.est.fit((m - self.center) / self.scale, y)
        return self

    def predict(self, x):
        m = self._matrix(x)
        if self.name != "cat":
            m = (m - self.center) / self.scale
        return np.clip(self.est.predict_proba(m)[:, 1], 1e-7, 1 - 1e-7)
