import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests._runner import run

if __name__ == "__main__":
    sys.exit(run(["tests.test_associate", "tests.test_violation", "tests.test_mot_metrics", "tests.test_run_dry", "tests.test_evalutils", "tests.test_eval_mot", "tests.test_thresholds", "tests.test_own_frames"]))
