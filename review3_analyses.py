"""조사 방법 변경에 대한 민감도 분석.

R9 혈압계 변경: KNHANES는 2020년에 수은 혈압계를 비수은 청진형(Greenlight300)으로, 2021년부터 성인은 비수은
   진동형(Microlife WatchBP Office)으로 바꿨다. 이용지침서의 2021년 전환식(Microlife → Greenlight)을
   시간검증 2021-2023 혈압에 적용하고 동결 모형을 다시 평가한다(재적합 없음).
R10 콩팥병 문항 변경: KNHANES는 2020년부터 '신부전'을 '콩팥병(신장질환)'으로 바꿔 조사했다.
   콩팥병 병력을 뺀 최종 명세를 같은 개발 대치자료에 다시 적합하고 같은 검증 참가자에서 비교한다.
출력: results/review3/r9_bp_device.csv, r10_kidney_item.csv
"""
import joblib
import numpy as np
import pandas as pd

import evaluate as ev
import mice_engine as me
import pipeline as pl
import review2_analyses as r2
import sensitivity as se

OUT = ev.RES / "review3"
ARMS = ("full_a", "paired_b")


def r9_bp_device():
    rows = []
    for k, name in enumerate(ARMS):
        arm = pl.Arm(name)
        mods = joblib.load(arm.run / "models_selected.joblib")
        mice = joblib.load(arm.run / "final_mice" / "mice.joblib")
        df = se.holdout(arm, "temporal")
        p_main = np.mean([m.predict(x) for m, x in zip(mods, r2.holdout_imputed(arm, df, mice))], axis=0)
        assert np.abs(p_main - df["selected"].to_numpy(float)).max() < 1e-9
        conv = df.copy()
        late = (conv["year"] >= 2021).to_numpy()
        s, d, a = conv["sbp"], conv["dbp"], conv["age"]
        pp = s - d
        conv.loc[late, "sbp"] = (10.773 + 0.771 * s + 0.039 * a + 0.374 * pp)[late]
        conv.loc[late, "dbp"] = (13.480 + 0.952 * d - 0.051 * a - 0.098 * pp)[late]
        p_conv = np.mean([m.predict(x) for m, x in zip(mods, r2.holdout_imputed(arm, conv, mice))], axis=0)
        y = df["anemia"].to_numpy(int)
        rows.append({"arm": name, "split": "temporal", "n": len(df), "events": int(y.sum()),
                     "sbp_mean_raw": float(s[late].mean()), "sbp_mean_converted": float(conv.loc[late, "sbp"].mean()),
                     "dbp_mean_raw": float(d[late].mean()), "dbp_mean_converted": float(conv.loc[late, "dbp"].mean()),
                     **se.summarize(y, p_conv, p_main, None, ev.SEED + 990 + k)})
        pl.log(arm.run, "review3 R9 blood pressure device conversion done")
    return pd.DataFrame(rows)


def r10_kidney_item():
    rows = []
    for k, name in enumerate(ARMS):
        arm = pl.Arm(name)
        mods_ref, mice, ref = se.reference(arm)
        train = np.load(arm.run / "final_mice" / "train.npy", mmap_mode="r")
        keep = [j for j, v in enumerate(arm.features) if v != "kidney_history"]
        feats = [arm.features[j] for j in keep]
        mods = [se.fit_lr(feats, np.asarray(train[m])[:, keep], arm.y) for m in range(train.shape[0])]
        for s, split in enumerate(("temporal", "external")):
            df = se.holdout(arm, split)
            x, appl = arm.matrix(df)
            xs = mice.transform(x, me.pid_keys(df["pid"]), appl)
            p_s = np.mean([mod.predict(xi[:, keep]) for mod, xi in zip(mods, xs)], axis=0)
            p_m = ref[split].loc[df["pid"]].to_numpy()
            y = df["anemia"].to_numpy(int)
            rows.append({"arm": name, "split": split, "n": len(df), "events": int(y.sum()),
                         **se.summarize(y, p_s, p_m, None, ev.SEED + 970 + 10 * k + s)})
        pl.log(arm.run, "review3 R10 kidney item refit done")
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r9_bp_device().to_csv(OUT / "r9_bp_device.csv", index=False)
    print("R9 done", flush=True)
    r10_kidney_item().to_csv(OUT / "r10_kidney_item.csv", index=False)
    print("R10 done", flush=True)


if __name__ == "__main__":
    main()
