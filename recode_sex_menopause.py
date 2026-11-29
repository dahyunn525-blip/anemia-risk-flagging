"""성별과 폐경 상태를 하나의 3수준 변수(남성 / 폐경 전 여성 / 폐경 후 여성)로 표현한 최종 로지스틱 회귀.

원래 설계에서 폐경의 '해당 없음' 범주는 남성과 같아 성별과 정확히 공선이었다(조건수 약 1e15).
성별 열을 빼면 폐경 변수의 세 수준(0 폐경 전, 1 폐경 후, 해당 없음 = 남성)이 곧 3수준 변수가 되고,
설계행렬이 같은 공간을 표현하므로 예측은 같고 계수는 하나로 정해진다.
같은 개발 대치자료 10개에 다시 적합하고, 저장된 최종 모형의 검증 예측과 비교한다.
출력: runs/<arm>/models_selected_3level.joblib, results/review2/sex_menopause_recode_check.csv
"""
import joblib
import numpy as np
import pandas as pd

import evaluate as ev
import mice_engine as me
import pipeline as pl
import review_analyses as ra
import sensitivity as se

ARMS = ("full_a", "paired_a", "paired_b")
OUT = ev.RES / "review2"


def fit(arm):
    train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
    keep = [j for j, v in enumerate(arm.features) if v != "sex"]
    feats = [arm.features[j] for j in keep]
    mods = [se.fit_lr(feats, np.asarray(train[m])[:, keep], arm.y) for m in range(train.shape[0])]
    return keep, feats, mods, train


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ARMS:
        arm = pl.Arm(name)
        mods_ref, mice, ref = se.reference(arm)
        keep, feats, mods, train = fit(arm)
        saved = {s: pd.read_csv(arm.run / f"{s}_predictions.csv").set_index("pid")["selected"]
                 for s in ("temporal", "external")}
        for split in ("temporal", "external"):
            df = se.holdout(arm, split)
            x, appl = arm.matrix(df)
            xs = mice.transform(x, me.pid_keys(df["pid"]), appl)
            p_new = np.mean([mod.predict(xi[:, keep]) for mod, xi in zip(mods, xs)], axis=0)
            d_saved = np.abs(p_new - saved[split].loc[df["pid"]].to_numpy())
            assert d_saved.max() < 1e-4, (name, split, d_saved.max())
            rows.append({"arm": name, "split": split, "n": len(df),
                         "columns_original": len(mods_ref[0].center), "columns_3level": len(mods[0].center),
                         "condition_number_original": ra.cond_number(mods_ref[0], np.asarray(train[0])),
                         "condition_number_3level": ra.cond_number(mods[0], np.asarray(train[0])[:, keep]),
                         "max_abs_diff_vs_saved": float(d_saved.max()),
                         "p99_abs_diff_vs_saved": float(np.percentile(d_saved, 99))})
        joblib.dump({"features": feats, "models": mods}, arm.run / "models_selected_3level.joblib")
        pl.log(arm.run, "sex-menopause 3-level refit saved")
    pd.DataFrame(rows).to_csv(OUT / "sex_menopause_recode_check.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
