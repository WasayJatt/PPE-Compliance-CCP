"""Tiny fallback runner so tests work with or without pytest: python -m tests.run_all"""
import importlib, sys, traceback


def run(modules):
    failed = 0
    for m in modules:
        mod = importlib.import_module(m)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            try:
                getattr(mod, name)()
                print(f"PASS {m}.{name}")
            except Exception:
                failed += 1
                print(f"FAIL {m}.{name}")
                traceback.print_exc()
    print("ALL PASSED" if not failed else f"{failed} FAILED")
    return failed


if __name__ == "__main__":
    sys.exit(run(["tests.test_associate", "tests.test_violation", "tests.test_mot_metrics", "tests.test_run_dry", "tests.test_evalutils", "tests.test_eval_mot", "tests.test_thresholds", "tests.test_own_frames"]))
