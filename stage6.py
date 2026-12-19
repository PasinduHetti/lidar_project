"""
stage6.py  --  STAGE 6: the paper's TRIGGER step, and the cost of an always-on filter.

Until now the filter was applied to every scene ("always-on"). In the paper
the defense only starts when the detector fails to see a car in front of
the vehicle. This stage compares three policies on the SAME random scenes:

    1. no defense      : just run the detector on the raw dots
    2. always-on       : always filter with T, then run the detector
    3. trigger-based   : run the detector; filter only if it found nothing
                         (this is the paper's design)

We test them on two kinds of scene:
    - CLEAN car   (no attack)   -> a good defense must not hurt it
    - ATTACKED car              -> a good defense must bring it back

Run:    python stage6.py
Output: a table in the terminal and results/fig14_trigger.png
"""

import numpy as np
import matplotlib.pyplot as plt
from lidar_sim import (car_corners, cast_rays, add_attack, estimate_surface,
                       filter_points, detect, defend_with_trigger)

dists = [10, 20, 30, 40, 50]
T = 0.12                      # the fixed threshold from Stage 4 (metres)
N = 1000                      # random scenes per distance
rng = np.random.default_rng(300)   # same seed as Stage 4 -> same style of scenes

def ci95(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n)

names = ["no defense", "always-on filter", "trigger-based"]
res = {"clean": {}, "attacked": {}}     # res[kind][D] = (rates, used_fraction)

for D in dists:
    hits = {k: np.zeros((3, N)) for k in res}
    used = {k: np.zeros(N) for k in res}
    for i in range(N):
        c = car_corners(D, x_center=rng.uniform(-1.5, 1.5))
        veh = cast_rays(c)                    # real car dots
        adv = add_attack(c, rng)              # attacker's dots
        est, _ = estimate_surface(c, D, rng)  # guessed outline
        scenes = {"clean": veh, "attacked": np.vstack([veh, adv])}
        for kind, cloud in scenes.items():
            hits[kind][0, i] = detect(cloud)                          # 1. no defense
            hits[kind][1, i] = detect(filter_points(cloud, est, T))   # 2. always-on
            found, was_used = defend_with_trigger(cloud, est, T)      # 3. trigger
            hits[kind][2, i] = found
            used[kind][i] = was_used
    for kind in res:
        res[kind][D] = (hits[kind].mean(axis=1), used[kind].mean())

# ---------------- table ----------------
for kind in ["clean", "attacked"]:
    print(f"\n{kind.upper()} car, T = {T} m, {N} scenes per distance")
    print(f"{'D':>4} | {'no defense':>12} | {'always-on':>12} | {'trigger':>12} | filter switched on")
    for D in dists:
        r, u = res[kind][D]
        print(f"{D:4d} | " + " | ".join(f"{r[j]:.3f}±{ci95(r[j], N):.3f}" for j in range(3))
              + f" | {u * 100:5.1f}% of scenes")

# ---------------- figure ----------------
colors = ["tab:gray", "tab:orange", "tab:green"]
x = np.arange(len(dists)); w = 0.27
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, kind, title in zip(axs, ["clean", "attacked"],
                           ["Clean car (no attack)", "Attacked car"]):
    for j in range(3):
        m = [res[kind][D][0][j] for D in dists]
        e = [ci95(res[kind][D][0][j], N) for D in dists]
        ax.bar(x + (j - 1) * w, m, w, yerr=e, capsize=3, color=colors[j], label=names[j])
    ax.set_xticks(x); ax.set_xticklabels(dists)
    ax.set_xlabel("distance D (m)"); ax.set_title(title); ax.grid(True, axis="y")
axs[0].set_ylabel("car found (detection rate)")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=10)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig("results/fig14_trigger.png", dpi=150)
plt.show()