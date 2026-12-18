"""
animate_stage3.py  --  animation for STAGE 3 (saved as a GIF).

What you see: the threshold T grows from 0.02 m to 0.40 m on ONE fixed scene.
  Left : the car (red), the attack points (orange) and the estimated surface
         (green x). Points that the filter REMOVES turn into grey x.
         The title says whether the detector still finds the car.
  Right: the detection rate vs T from 300 random scenes. A red marker shows
         where the current T is on that curve.

The story to watch:
  - T too small  : real car points are removed too  -> car NOT found
  - T medium     : attack points removed, car kept  -> car found (the peak)
  - T too large  : attack points survive            -> car NOT found

Run:    python animate_stage3.py
Output: results/stage3_threshold.gif
Needs lidar_sim.py in the same folder.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                          # save to a file, no window opens
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.spatial import cKDTree
from lidar_sim import (car_corners, cast_rays, add_attack,
                       estimate_surface, filter_points, detect)

D = 40                                         # car distance for this animation (m)
Ts = np.round(np.arange(0.02, 0.42, 0.02), 2)  # thresholds: 0.02, 0.04, ..., 0.40 m

# ---------------------------------------------------------------
# Step 1: RIGHT panel = detection rate vs T (Monte Carlo, 300 scenes)
# ---------------------------------------------------------------
rng_dr = np.random.default_rng(11)             # fixed seed -> same result every run
N = 300
DR = np.zeros(len(Ts))                         # counts how often the car is found
for _ in range(N):
    c = car_corners(D, x_center=rng_dr.uniform(-1.5, 1.5))
    cloud = np.vstack([cast_rays(c), add_attack(c, rng_dr)])   # car + attack points
    est, _ = estimate_surface(c, D, rng_dr)                    # noisy estimated surface
    d = cKDTree(est).query(cloud)[0]           # d_i of every point (computed once)
    for j, T in enumerate(Ts):
        DR[j] += detect(cloud[d <= T])         # keep points with d_i <= T, then detect
DR /= N                                        # counts -> detection rate (0 to 1)

# ---------------------------------------------------------------
# Step 2: LEFT panel = pick ONE scene that tells the story
#         (missed at small T, found at medium T, missed at large T)
# ---------------------------------------------------------------
for seed in range(2000):
    rng = np.random.default_rng(seed)
    c = car_corners(D, x_center=rng.uniform(-1.5, 1.5))
    veh = cast_rays(c)                         # car points
    adv = add_attack(c, rng)                   # attack points
    est, _ = estimate_surface(c, D, rng)       # estimated surface
    cloud = np.vstack([veh, adv])
    flags = [detect(filter_points(cloud, est, T)) for T in Ts]
    if (not flags[0]) and (not flags[-1]) and sum(flags) >= 4:
        break                                  # this scene shows the whole story

d_all = cKDTree(est).query(cloud)[0]           # d_i of every point in this scene
is_car = np.arange(len(cloud)) < len(veh)      # True for car points, False for attack
closed = np.vstack([c, c[0]])                  # car outline (closed loop)
cx = c[:, 0].mean()                            # car centre, to centre the view

# ---------------------------------------------------------------
# Step 3: set up the figure
# ---------------------------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(10, 5.2),
                               gridspec_kw={"width_ratios": [1, 1.2]})
fig.subplots_adjust(bottom=0.22, top=0.88, wspace=0.3)

axR.plot(Ts, DR, "o-", c="tab:blue", ms=4)     # the full curve, drawn once
axR.set_xlabel("threshold T (m)")
axR.set_ylabel("detection rate")
axR.set_title(f"Detection rate vs T (D = {D} m, {N} scenes)")
axR.set_ylim(-0.02, 1.05)
axR.grid(True)
marker, = axR.plot([], [], "o", c="red", ms=12)        # moving red dot
vline = axR.axvline(Ts[0], c="red", lw=1, ls="--")     # moving vertical line

# ---------------------------------------------------------------
# Step 4: what is drawn in frame f (one frame per threshold T)
# ---------------------------------------------------------------
def update(f):
    T = Ts[f]
    keep = d_all <= T                          # True = the filter KEEPS this point
    axL.clear()                                # wipe the left panel, redraw it
    axL.plot(closed[:, 0], closed[:, 1], "k-", lw=1)
    axL.scatter(est[:, 0], est[:, 1], marker="x", s=14, c="green",
                label="estimated surface")
    axL.scatter(cloud[keep & is_car, 0], cloud[keep & is_car, 1],
                s=26, c="red", label="car (kept)", zorder=3)
    axL.scatter(cloud[keep & ~is_car, 0], cloud[keep & ~is_car, 1],
                s=26, c="orange", label="attack (kept)", zorder=3)
    axL.scatter(cloud[~keep, 0], cloud[~keep, 1],
                marker="x", s=30, c="gray", label="removed", zorder=3)
    axL.set_xlim(cx - 3.2, cx + 3.2); axL.set_ylim(D - 1.5, D + 6.0)
    axL.set_aspect("equal")
    axL.set_xlabel("x (m)"); axL.set_ylabel("y (m)")

    found = detect(cloud[keep])                # does the detector find the car now?
    n_car_removed = int((~keep & is_car).sum())    # car points wrongly deleted
    n_adv_kept = int((keep & ~is_car).sum())       # attack points not removed
    axL.set_title(f"T = {T:.2f} m   car found: {'YES' if found else 'NO'}\n"
                  f"car points removed: {n_car_removed}   "
                  f"attack points kept: {n_adv_kept}", fontsize=10)
    axL.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)

    marker.set_data([T], [DR[f]])              # move the red dot along the curve
    vline.set_xdata([T, T])
    return []

# ---------------------------------------------------------------
# Step 5: build the animation and save it
# ---------------------------------------------------------------
anim = FuncAnimation(fig, update, frames=len(Ts), interval=400, blit=False)
anim.save("results/stage3_threshold.gif", writer=PillowWriter(fps=2.5), dpi=80)
plt.close(fig)
print("saved results/stage3_threshold.gif")