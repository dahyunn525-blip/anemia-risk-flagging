"""MICE(연쇄방정식 다중대치) 엔진: 개발 자료 적합 후 새 대상자에게 고정 적용.

프로토콜 §10.2: m=10-20, 개발 자료의 결과변수를 대치 모형에 포함, 대치 모형은 개발 자료에서만 적합,
검증 자료에는 개발 자료에서 적합한 대치 모형을 적용(배포 상황 모사).
10개 체인(체인 수는 pipeline.M_IMPUTATIONS), 개발 훈련 폴드의 관측 빈혈값 사용, 검증에서는 개발 모형·공여자를 고정하고
알 수 없는 빈혈값을 잠재변수로 처리, 관측 예측값·구조적 비해당 유지, 대상자 배치·순서와 무관한 결과.

방법
- 연속형·이진형: 베이지안 선형회귀 계수 추출 + 예측평균매칭(PMM, 공여자 5명, type-1 매칭; R mice 기본과 같은 방식).
- 명목형(3수준 이상): 다항 로지스틱(관측자 전체 적합=공여자 점수, 부트스트랩 적합=수혜자 점수)의
  예측확률 벡터에 대한 최근접 공여자 5명 중 무작위 선택.
- 폐경·출산력의 구조적 비해당은 별도 수준(2)으로 보존하며 대치·공여자 대상에서 제외.
- 새 대상자 적용 시 난수는 (시드, 체인, 반복, 변수, 대상자 ID)의 해시로 생성해 다른 대상자와 독립.
"""
import hashlib

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

STRUCTURAL = 2  # 구조적 비해당 코드
DONORS = 5
_M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
ALWAYS_OBSERVED = ("age", "sex")


def pid_keys(pids):
    return np.array([int.from_bytes(hashlib.sha256(str(p).encode()).digest()[:8], "little") for p in pids],
                    dtype=np.uint64)


def _splitmix(x):
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15)) & _M64
        x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & _M64
        x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & _M64
        return x ^ (x >> np.uint64(31))


def row_uniform(keys, *salt):
    """대상자별 독립 균등난수 (0,1). 같은 대상자·salt는 항상 같은 값."""
    h = keys.copy()
    for s in salt:
        with np.errstate(over="ignore"):
            h = _splitmix(h ^ _splitmix(np.full_like(h, np.uint64(s & 0xFFFFFFFFFFFFFFFF))))
    return ((h >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)


class Spec:
    """변수 구성: continuous, binary, nominal(levels), structural(변수→적용 마스크 열 이름)."""

    def __init__(self, features, categorical, structural):
        self.features = list(features)
        self.categorical = {k: list(v) for k, v in categorical.items() if k in features}
        self.structural = dict(structural)  # var -> applicable column name
        self.kind = {}
        for v in self.features:
            if v not in self.categorical:
                self.kind[v] = "cont"
            elif len(self.categorical[v]) == 2:
                self.kind[v] = "bin"
            else:
                self.kind[v] = "nom"


class Design:
    """대치 모형의 설계행렬: 연속형 표준화(개발 관측 평균·SD), 범주형 one-hot(기준수준 제외), 구조적 비해당 수준 포함."""

    def __init__(self, spec, x):
        self.spec = spec
        self.mu, self.sd = {}, {}
        for j, v in enumerate(spec.features):
            if spec.kind[v] == "cont":
                col = x[:, j]
                self.mu[v] = np.nanmean(col)
                s = np.nanstd(col)
                self.sd[v] = s if s > 0 else 1.0
        self.blocks = []
        for j, v in enumerate(spec.features):
            if spec.kind[v] == "cont":
                self.blocks.append((j, v, None))
            else:
                levels = list(spec.categorical[v])[1:] + ([STRUCTURAL] if v in spec.structural else [])
                self.blocks.append((j, v, levels))

    def matrix(self, x, exclude, y):
        cols = [np.ones(len(x))]
        for j, v, levels in self.blocks:
            if j == exclude:
                continue
            if levels is None:
                cols.append((x[:, j] - self.mu[v]) / self.sd[v])
            else:
                cols.extend([(x[:, j] == lv).astype(float) for lv in levels])
        cols.append(y.astype(float))
        return np.column_stack(cols)


def _bayes_linear(X, t, rng):
    """R mice .norm.draw와 같은 베이지안 선형회귀 추출 (ridge 1e-5)."""
    xtx = X.T @ X
    diag = np.diag(xtx)
    ridge = np.where(diag > 0, 1e-5 * diag, 1.0)  # 표본 내 값이 없는 지시변수 열의 계수는 0으로 수렴
    v = np.linalg.inv(xtx + np.diag(ridge))
    coef = v @ X.T @ t
    resid = t - X @ coef
    df = max(len(t) - X.shape[1], 1)
    sigma = np.sqrt(resid @ resid / rng.chisquare(df))
    chol = np.linalg.cholesky((v + v.T) / 2)
    beta = coef + sigma * chol @ rng.standard_normal(X.shape[1])
    return coef, beta


def _match_1d(donor_score, donor_value, recip_score, u_pick):
    order = np.argsort(donor_score, kind="stable")
    ds, dv = donor_score[order], donor_value[order]
    n = len(ds)
    pos = np.searchsorted(ds, recip_score)
    lo = np.clip(pos - DONORS, 0, max(n - 2 * DONORS, 0))
    k = min(2 * DONORS, n)
    window = lo[:, None] + np.arange(k)[None, :]
    dist = np.abs(ds[window] - recip_score[:, None])
    nearest = np.argsort(dist, axis=1, kind="stable")[:, :min(DONORS, k)]
    pick = np.minimum((u_pick * nearest.shape[1]).astype(int), nearest.shape[1] - 1)
    return dv[window[np.arange(len(window)), nearest[np.arange(len(window)), pick]]]


def _match_nd(donor_score, donor_value, recip_score, u_pick, chunk=128, extra=16):
    """_match_nd_brute와 같은 결과를 내는 빠른 경로.

    KD-tree로 가까운 후보 k+extra명을 찾고, 거리는 전수 탐색과 같은 식으로 다시 계산해 (거리, 공여자 순번)으로 정렬한다.
    다음 두 조건을 모두 만족하는 행만 빠른 경로로 처리하고, 나머지는 전수 탐색으로 넘긴다.
    (1) 후보 밖 공여자가 k번째 거리보다 확실히 멀다.
    (2) k번째와 k+1번째 거리가 다르거나, k번째 거리와 동률인 공여자들의 값이 모두 같다(부트스트랩 복제 대상자).
        이때는 전수 탐색이 동률 중 누구를 고르든 선택 위치의 값이 같다.
    """
    from scipy.spatial import cKDTree
    n = len(donor_score)
    k = min(DONORS, n)
    kk = min(k + extra, n)
    if kk <= k or len(recip_score) == 0:
        return _match_nd_brute(donor_score, donor_value, recip_score, u_pick, chunk)
    tdist, cand = cKDTree(donor_score).query(recip_score, k=kk)
    d2 = ((recip_score[:, None, :] - donor_score[cand]) ** 2).sum(axis=2)  # 전수 탐색과 같은 연산
    o = np.lexsort((cand, d2))  # 행마다 (거리, 공여자 순번) 순
    d2s, cs = np.take_along_axis(d2, o, axis=1), np.take_along_axis(cand, o, axis=1)
    bnd = d2s[:, [k - 1]]
    covered = np.ones(len(d2s), bool) if kk == n else tdist[:, -1] ** 2 > bnd[:, 0] * (1 + 1e-9) + 1e-300
    grp = d2s == bnd
    vals = donor_value[cs]
    same = np.all(np.where(grp, vals == np.where(grp, vals, np.inf).min(axis=1, keepdims=True), True), axis=1)
    safe = covered & ((d2s[:, k - 1] < d2s[:, k]) | same)
    pick = np.minimum((u_pick * k).astype(int), k - 1)
    out = np.empty(len(recip_score))
    out[safe] = vals[safe, pick[safe]]
    if (~safe).any():
        out[~safe] = _match_nd_brute(donor_score, donor_value, recip_score[~safe], u_pick[~safe], chunk)
    return out


def _match_nd_brute(donor_score, donor_value, recip_score, u_pick, chunk=128):
    out = np.empty(len(recip_score))
    k = min(DONORS, len(donor_score))
    for s in range(0, len(recip_score), chunk):
        r = recip_score[s:s + chunk]
        d2 = ((r[:, None, :] - donor_score[None, :, :]) ** 2).sum(axis=2)
        idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
        # 동률에서도 결정적이도록 (거리, 공여자 순번) 순으로 정렬
        dd = np.take_along_axis(d2, idx, axis=1)
        o = np.lexsort((idx, dd))
        idx = np.take_along_axis(idx, o, axis=1)
        pick = np.minimum((u_pick[s:s + chunk] * k).astype(int), k - 1)
        out[s:s + chunk] = donor_value[idx[np.arange(len(idx)), pick]]
    return out


class FittedChain:
    """한 체인의 마지막 반복에서 고정된 조건부 모형·공여자와 잠재 빈혈 보조모형."""

    def __init__(self):
        self.models = {}
        self.outcome_beta = None
        self.init_pool = {}


class MICE:
    def __init__(self, spec, m=20, sweeps=10, seed=0):
        self.spec, self.m, self.sweeps, self.seed = spec, m, sweeps, seed

    # ------------------------------------------------------------------ 개발 자료 적합
    def fit_transform(self, x, y, applicable, chains=None):
        """x: (n,p) float, 결측 NaN, 구조적 비해당은 STRUCTURAL 코드. y: 관측 빈혈(0/1).
        applicable: dict var->bool array. 반환: 대치 완료 배열 리스트(m개)."""
        spec = self.spec
        x = np.asarray(x, dtype=float)
        self.design = Design(spec, x)
        # 항상 관측되는 대상선정 변수(나이·성별)를 제외한 모든 변수에 조건부 모형을 둔다.
        self.order = [j for j, v in enumerate(spec.features) if v not in ALWAYS_OBSERVED]
        if any(np.isnan(x[:, j]).any() for j, v in enumerate(spec.features) if v in ALWAYS_OBSERVED):
            raise ValueError("나이·성별 결측")
        miss = {j: np.isnan(x[:, j]) for j in self.order}
        self.observed_pool = {j: x[~miss[j], j] for j in self.order}
        chains = range(self.m) if chains is None else chains
        self.chains, completed = {}, {}
        for c in chains:
            rng = np.random.default_rng([self.seed, c])
            xc = x.copy()
            for j in self.order:
                pool = self.observed_pool[j]
                pool = pool[pool != STRUCTURAL] if spec.features[j] in spec.structural else pool
                if miss[j].any():
                    xc[miss[j], j] = rng.choice(pool, miss[j].sum())
            fc = FittedChain()
            for sweep in range(self.sweeps):
                last = sweep == self.sweeps - 1
                for j in self.order:
                    v = spec.features[j]
                    if not miss[j].any() and not last:
                        continue
                    obs = ~miss[j]
                    if v in spec.structural:
                        obs = obs & applicable[v]
                    X = self.design.matrix(xc, j, y)
                    imputed, model = self._draw(v, X[obs], x[obs, j], X[miss[j]], rng)
                    xc[miss[j], j] = imputed
                    if last:
                        fc.models[j] = model
            fc.outcome_beta = self._outcome_draw(xc, y, rng)
            self.chains[c] = fc
            completed[c] = xc
        return [completed[c] for c in chains]

    def _draw(self, v, Xo, to, Xm, rng):
        kind = self.spec.kind[v]
        if kind in ("cont", "bin"):
            coef, beta = _bayes_linear(Xo, to, rng)
            donor_score = Xo @ coef
            model = ("pmm", beta, donor_score, to.copy())
            if len(Xm) == 0:
                return np.empty(0), model
            return _match_1d(donor_score, to, Xm @ beta, rng.random(len(Xm))), model
        levels = np.array(self.spec.categorical[v], dtype=float)
        hat = LogisticRegression(C=1e4, max_iter=300).fit(Xo[:, 1:], to)
        boot = rng.integers(0, len(Xo), len(Xo))
        dot = LogisticRegression(C=1e4, max_iter=300).fit(Xo[boot, 1:], to[boot])
        if len(dot.classes_) != len(levels):
            dot = hat
        donor_score = hat.predict_proba(Xo[:, 1:])
        model = ("nom", dot, donor_score, to.copy())
        if len(Xm) == 0:
            return np.empty(0), model
        return _match_nd(donor_score, to, dot.predict_proba(Xm[:, 1:]), rng.random(len(Xm))), model

    def _outcome_draw(self, xc, y, rng):
        """잠재 빈혈 보조모형: 완성 자료에서 로지스틱 적합 후 정규근사 사후분포에서 계수 추출."""
        X = self.design.matrix(xc, -1, np.zeros(len(xc)))[:, :-1]
        lr = LogisticRegression(C=1e4, max_iter=1000).fit(X[:, 1:], y)
        beta = np.concatenate([lr.intercept_, lr.coef_[0]])
        p = expit(X @ beta)
        info = (X * (p * (1 - p))[:, None]).T @ X
        cov = np.linalg.inv(info + 1e-8 * np.eye(len(beta)))
        return beta + np.linalg.cholesky((cov + cov.T) / 2) @ rng.standard_normal(len(beta))

    # ------------------------------------------------------------------ 새 대상자 적용(고정)
    def transform(self, x, keys, applicable, chains=None):
        """결과값을 사용하지 않는 고정 대치. 각 대상자의 결과는 다른 대상자와 독립."""
        spec = self.spec
        x = np.asarray(x, dtype=float)
        chains = sorted(self.chains) if chains is None else chains
        out = []
        for c in chains:
            fc = self.chains[c]
            xc = x.copy()
            miss = {}
            for j in range(len(spec.features)):
                v = spec.features[j]
                mj = np.isnan(x[:, j])
                if v in spec.structural:
                    mj = mj & applicable[v]
                if not mj.any():
                    continue
                if j not in fc.models:
                    raise ValueError(f"개발 자료에 결측이 없던 변수 {v}가 검증 자료에서 결측")
                miss[j] = mj
                pool = self.observed_pool[j]
                pool = np.sort(pool[pool != STRUCTURAL] if v in spec.structural else pool)
                u = row_uniform(keys[mj], self.seed, c, 0, j, 1)
                xc[mj, j] = pool[np.minimum((u * len(pool)).astype(int), len(pool) - 1)]
            ylat = np.zeros(len(x))
            for sweep in range(1, self.sweeps + 1):
                Xo = self.design.matrix(xc, -1, np.zeros(len(xc)))[:, :-1]
                ylat = (row_uniform(keys, self.seed, c, sweep, 999, 2) < expit(Xo @ fc.outcome_beta)).astype(float)
                for j in self.order:
                    if j not in miss:
                        continue
                    mj = miss[j]
                    X = self.design.matrix(xc[mj], j, ylat[mj])
                    u = row_uniform(keys[mj], self.seed, c, sweep, j, 3)
                    kind, model, donor_score, donor_value = fc.models[j]
                    if kind == "pmm":
                        xc[mj, j] = _match_1d(donor_score, donor_value, X @ model, u)
                    else:
                        xc[mj, j] = _match_nd(donor_score, donor_value, model.predict_proba(X[:, 1:]), u)
            out.append(xc)
        return out
