"""
animate_stage1.py  --  two short animations of STAGE 1 (saved as GIF files).

Animation 1: the LiDAR scans from -60 to +60 degrees. Rays that hit the car
             leave a red dot. You see the "first hit" rule and why only a
             few of the 601 rays touch the car.
Animation 2: the car drives from 50 m to 10 m. The number of hit points grows,
             and the right panel builds the "points vs distance" curve.

Run:  python animate_stage1.py
Output: results/stage1_scan.gif and results/stage1_distance.gif
(Needs only numpy + matplotlib; no extra programs.)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                 # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from lidar_sim import car_corners, ray_segment_hit, cast_rays

RES_DEG = 0.2
WIDTH = 1.8

# ===============================================================
# Animation 1: the scan sweeping across the car
# ===============================================================
corners = car_corners(D=20, x_center=1.5)
closed = np.vstack([corners, corners[0]])

# For every ray angle, find where it ends: at the first car hit, or (if it
# misses) at a fixed drawing length of 27 m.
angles_deg = np.arange(-60, 60 + 1e-9, RES_DEG)
ends, is_hit = [], []
for a in np.deg2rad(angles_deg):
    d = np.array([np.sin(a), np.cos(a)])
    ts = [ray_segment_hit(d, corners[i], corners[(i + 1) % 4]) for i in range(4)]
    ts = [t for t in ts if t is not None]
    if ts:
        ends.append(min(ts) * d)        # smallest t = FIRST surface touched
        is_hit.append(True)
    else:
        ends.append(27 * d)             # miss: just draw a long ray
        is_hit.append(False)
ends, is_hit = np.array(ends), np.array(is_hit)

# Group the rays into frames. Far from the car nothing happens, so we show
# 12 rays per frame there (fast). Near the car (0 to 8 degrees) we show only
# 2 rays per frame (slow), so you can watch the hits appear.
batches, i = [], 0
while i < len(angles_deg):
    step = 2 if -0.5 <= angles_deg[i] <= 8.0 else 12
    batches.append((i, min(i + step, len(angles_deg))))
    i += step
RAYS_PER_FRAME = 12                     # most rays drawn in one frame
n_frames = len(batches)

fig, ax = plt.subplots(figsize=(5, 6))
ax.plot(closed[:, 0], closed[:, 1], "k-", label="car")
ax.scatter([0], [0], marker="^", c="blue", s=80, label="sensor")
ax.set_xlim(-4, 8); ax.set_ylim(-1, 27)
ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
hits_art = ax.scatter([], [], s=25, c="red", label="LiDAR hits", zorder=3)
ray_lines = [ax.plot([], [], color="gray", lw=0.8, alpha=0.7)[0]
             for _ in range(RAYS_PER_FRAME)]
title = ax.set_title("")
ax.legend(loc="lower right")

def update1(f):
    lo, hi = batches[f]
    for k, line in enumerate(ray_lines):          # the rays of this frame
        i = lo + k
        if i < hi:
            line.set_data([0, ends[i, 0]], [0, ends[i, 1]])
        else:
            line.set_data([], [])
    seen = is_hit[:hi]                            # all hits found so far
    hits_art.set_offsets(ends[:hi][seen] if seen.any() else np.empty((0, 2)))
    title.set_text(f"Scanning: angle = {angles_deg[hi - 1]:+.1f}°   "
                   f"hits so far = {int(seen.sum())}")
    return ray_lines + [hits_art, title]

anim1 = FuncAnimation(fig, update1, frames=n_frames, interval=60, blit=False)
anim1.save("results/stage1_scan.gif", writer=PillowWriter(fps=15), dpi=80)
plt.close(fig)
print("saved results/stage1_scan.gif")

# ===============================================================
# Animation 2: the car drives closer, points grow like 1/D
# ===============================================================
dists = np.arange(50, 9, -1)                       # 50, 49, ..., 10 m
counts = [len(cast_rays(car_corners(D), res_deg=RES_DEG)) for D in dists]
theory = WIDTH / (dists * np.deg2rad(RES_DEG))

fig, (axL, axR) = plt.subplots(1, 2, figsize=(10, 5),
                               gridspec_kw={"width_ratios": [1, 1.3]})
axL.set_xlim(-4, 4); axL.set_ylim(-1, 57); axL.set_aspect("equal")
axL.set_xlabel("x (m)"); axL.set_ylabel("y (m)")
axL.scatter([0], [0], marker="^", c="blue", s=80)
car_line, = axL.plot([], [], "k-")
pts_art = axL.scatter([], [], s=20, c="red", zorder=3)
titleL = axL.set_title("")

axR.plot(dists, theory, "--", c="tab:orange", label="theory  W / (D·Δθ)")
sim_line, = axR.plot([], [], "o-", c="tab:blue", label="simulation")
axR.set_xlim(52, 8); axR.set_ylim(0, 58)          # x reversed: car moves closer
axR.set_xlabel("distance D (m)"); axR.set_ylabel("points on car")
axR.grid(True); axR.legend()
axR.set_title("Point density falls with distance")

def update2(f):
    D = dists[f]
    c = car_corners(D)
    cl = np.vstack([c, c[0]])
    car_line.set_data(cl[:, 0], cl[:, 1])
    p = cast_rays(c, res_deg=RES_DEG)
    pts_art.set_offsets(p if len(p) else np.empty((0, 2)))
    titleL.set_text(f"D = {D} m   ->   {len(p)} points")
    sim_line.set_data(dists[:f + 1], counts[:f + 1])
    return car_line, pts_art, sim_line, titleL

anim2 = FuncAnimation(fig, update2, frames=len(dists), interval=150, blit=False)
anim2.save("results/stage1_distance.gif", writer=PillowWriter(fps=6), dpi=80)
plt.close(fig)
print("saved results/stage1_distance.gif")