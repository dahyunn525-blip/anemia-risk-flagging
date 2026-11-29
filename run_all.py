"""전체 실행: train(3개 분석군) → nested_cv(개발 자료 내부검증 요약) → predict → evaluate.

중단 후 다시 실행하면 완료 지점부터 재개한다.
개발 자료 내부검증은 부트스트랩 낙관도 보정 대신 5×5 중첩 교차검증 성능으로 한다.
외측 폴드마다 선별·튜닝·선택을 다시 하므로 튜닝·선택의 낙관까지 반영된다. pipeline.py bootstrap은 실행하지 않는다.
"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ["full_a", "paired_a", "paired_b"]
JOBS = sys.argv[1] if len(sys.argv) > 1 else "10"
EVAL_DONE = HERE / "results" / "evaluate_done.json"
NESTED_DONE = HERE / "results" / "nested_cv_done.json"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def status(**kw):
    (HERE / "status.json").write_text(json.dumps({"updated": now()} | kw, ensure_ascii=False, indent=1), encoding="utf-8")


def run(cmd, done, **st):
    status(state="running", completed=done, **st)
    r = subprocess.run([sys.executable, "-B", "-u"] + cmd, cwd=HERE)
    if r.returncode != 0:
        status(state="stopped", completed=done, error=f"exit {r.returncode}", **st)
        sys.exit(r.returncode)


def main():
    done = []
    for arm in ARMS:
        run([str(HERE / "pipeline.py"), "train", "--arm", arm, "--jobs", JOBS], done, stage="train", arm=arm)
        done.append(f"train/{arm}")
    if not NESTED_DONE.is_file():
        run([str(HERE / "nested_cv.py")] + ARMS, done, stage="nested_cv")
        NESTED_DONE.write_text(json.dumps({"finished": now()}), encoding="utf-8")
    done.append("nested_cv")
    for arm in ARMS:
        run([str(HERE / "pipeline.py"), "predict", "--arm", arm, "--jobs", JOBS], done, stage="predict", arm=arm)
        done.append(f"predict/{arm}")
    if not EVAL_DONE.is_file():
        run([str(HERE / "evaluate.py")], done, stage="evaluate")
        EVAL_DONE.write_text(json.dumps({"finished": now()}), encoding="utf-8")
    done.append("evaluate")
    status(state="complete", completed=done)


if __name__ == "__main__":
    main()
