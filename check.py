"""Progress checker: runs every exercise's built-in checks and prints a scoreboard.

    python check.py                 # all parts
    python check.py part1           # only files whose path contains "part1"
    python check.py 05              # a single step
    python check.py --solutions     # run the reference solutions instead (should all pass)
    python check.py --full part3    # full-size runs (slower), not the QUICK ones

PASS = your code passed the asserts · TODO = still raises NotImplementedError · FAIL = wrong answer / crash
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARTS = ["part1_foundations", "part2_mlp_from_scratch", "part3_keras", "part4_cnn", "part5_transfer_learning"]
SLOW = {"26_mobilenet_flowers.py"}          # downloads ~220 MB: run it by hand


def main():
    args = sys.argv[1:]
    base = ROOT / "solutions" if "--solutions" in args else ROOT
    full = "--full" in args
    filters = [a for a in args if not a.startswith("--")]
    files = []
    for part in PARTS:
        for f in sorted((base / part).glob("check_*.py")) + sorted((base / part).glob("[0-9]*.py")):
            rel = str(f.relative_to(base))
            if (not filters or any(x in rel for x in filters)) and (f.name not in SLOW or filters):
                files.append(f)
    env = {**os.environ, "MPLBACKEND": "Agg", "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONWARNINGS": "ignore"}
    if not full:
        env["QUICK"] = "1"
    results = {"PASS": 0, "TODO": 0, "FAIL": 0}
    for f in files:
        t = time.time()
        p = subprocess.run([sys.executable, str(f)], cwd=f.parent, env=env, capture_output=True, text=True)
        out = p.stdout + p.stderr
        status = "PASS" if p.returncode == 0 else ("TODO" if "NotImplementedError" in out else "FAIL")
        results[status] += 1
        print(f"{status:4}  {f.relative_to(base)}  ({time.time() - t:.0f}s)")
        if status != "PASS":
            lines = [l for l in out.strip().splitlines() if l.strip()]
            hint = next((l for l in reversed(lines) if "Error" in l or "assert" in l.lower()), lines[-1] if lines else "")
            print(f"        └─ {hint.strip()[:160]}")
    print(f"\n{results['PASS']} passed · {results['TODO']} to do · {results['FAIL']} failing")
    sys.exit(1 if results["FAIL"] else 0)


if __name__ == "__main__":
    main()
