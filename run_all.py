"""
run_all.py  --  run the whole project with ONE command:   python run_all.py

It runs stage1.py ... stage6.py one after another and saves all figures in
the results/ folder. No windows pop up (the figures are only saved), so it
does not stop and wait for you to close them.

Options:
    python run_all.py          run stages 1-6  (stages 4-6 may take several minutes)
    python run_all.py 3        run only stages 1 to 3
"""

import os
import subprocess
import sys
import time

last = int(sys.argv[1]) if len(sys.argv) > 1 else 6
if not 1 <= last <= 6:
    raise SystemExit("Stage number must be between 1 and 6.")

os.makedirs("results", exist_ok=True)
env = dict(os.environ, MPLBACKEND="Agg")      # save figures, do not open windows

scripts = [f"stage{i}.py" for i in range(1, last + 1)] + ["animate_stage1.py"]
t_all = time.time()
for name in scripts:
    if not os.path.exists(name):
        print(f"--- {name} not found, skipped")
        continue
    print(f"\n=== running {name} ===")
    t0 = time.time()
    # sys.executable = the Python of your venv, so the right packages are used
    r = subprocess.run([sys.executable, name], env=env)
    status = "ok" if r.returncode == 0 else f"FAILED (code {r.returncode})"
    print(f"=== {name}: {status}, {time.time() - t0:.0f} s ===")
    if r.returncode != 0:
        break
print(f"\nAll done in {time.time() - t_all:.0f} s. Figures are in the results/ folder.")