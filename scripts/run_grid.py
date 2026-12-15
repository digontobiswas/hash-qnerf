"""Run every config in configs/grid.py, skipping ones already in runs.csv."""
import argparse, csv, json, os, subprocess, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from configs.grid import all_runs, reduced

def done(path):
    if not os.path.exists(path): return set()
    with open(path) as f:
        return {r["run_id"] for r in csv.DictReader(f) if r.get("steps_trained")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", default="runs.csv")
    ap.add_argument("--only", default=None, help="prefix filter, e.g. A1 or B")
    ap.add_argument("--reduced", action="store_true",
                    help="19-run grid: lego only, for CPU budgets")
    a = ap.parse_args()

    finished = done(a.out)
    pool = reduced() if a.reduced else all_runs()
    runs = [r for r in pool if r["run_id"] not in finished]
    if a.only:
        runs = [r for r in runs if r["run_id"].startswith(a.only)]
    print(f"{len(runs)} run(s) to go ({len(finished)} already in {a.out})\n")

    for i, cfg in enumerate(runs, 1):
        print(f"--- [{i}/{len(runs)}] {cfg['run_id']} ---")
        rc = subprocess.call([sys.executable, os.path.join("scripts", "train.py"),
                              "--config", json.dumps(cfg),
                              "--data_root", a.data_root, "--out", a.out])
        if rc != 0:
            print(f"!! {cfg['run_id']} failed (exit {rc}); continuing")

if __name__ == "__main__":
    main()
