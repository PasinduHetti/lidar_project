"""
animate_stage2.py  --  animation for STAGE 2 (saved as a GIF).

What you see: the car moves away from the sensor, from 10 m to 50 m.
  Left : the car outline (black), the car's LiDAR hits (red), the attack
         clusters (orange) and the ESTIMATED surface (green x).
         The green x get more scattered as the distance grows, because the
         noise is  sigma = 0.02 + 0.002 * D  (metres).
  Right: the mean distance d_i from the points to the estimated surface.
         Car points (red) stay close to the estimate, attack points (orange)
         stay farther away. This is what the filter in Stage 3 uses.

Run:    python animate_stage2.py
Output: results/stage2_noise.gif
Needs lidar_sim.py in the same folder.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")                          # save to a file, no window opens
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.spatial import cKDTree
from lidar_sim import car_corners, cast_rays, add_attack, estimate_surface

dists = np.arange(10, 51, 2)                   # 10, 12, 14, ..., 50 m = one frame each

# ---------------------------------------------------------------
# Step 1: compute the RIGHT panel (Monte Carlo = many random scenes)
# ---------------------------------------------------------------
rng_mc = np.random.default_rng(1)              # fixed seed -> same result every run
mean_v, mean_a = [], []                        # mean d_i for car / attack points
for D in dists:
    dv, da = [], []
    for _ in range(40):                        # 40 random scenes per distance
        c = car_corners(D, x_center=rng_mc.uniform(-1.5, 1.5))
        v = cast_rays(c)                       # car points
        a = add_attack(c, rng_mc)              # attack points
        e, _ = estimate_surface(c, D, rng_mc)  # noisy estimated surface
        tree = cKDTree(e)                      # fast nearest-point search
        dv.extend(tree.query(v)[0])            # d_i of each car point
        da.extend(tree.query(a)[0])            # d_i of each attack point
    mean_v.append(np.mean(dv))
    mean_a.append(np.mean(da))

# ---------------------------------------------------------------
# Step 2: set up the figure (two panels)
# ---------------------------------------------------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(10, 5.2),
                               gridspec_kw={"width_ratios": [1, 1.2]})
fig.subplots_adjust(bottom=0.22, top=0.9, wspace=0.3)

axR.set_xlim(8, 52); axR.set_ylim(0, 0.4)
axR.set_xlabel("distance D (m)")
axR.set_ylabel("mean distance d_i to estimate (m)")
axR.set_title("Car points vs attack points")
axR.grid(True)
line_car, = axR.plot([], [], "o-", c="red", label="car points")
line_att, = axR.plot([], [], "s-", c="orange", label="attack points")
axR.legend(loc="center right")

# ---------------------------------------------------------------
# Step 3: what is drawn in frame f (one frame per distance)
# ---------------------------------------------------------------
def update(f):
    D = dists[f]
    axL.clear()                                # wipe the left panel, redraw it
    c = car_corners(D, x_center=1.0)
    closed = np.vstack([c, c[0]])              # close the outline

    # The SAME random seed in every frame gives the SAME random pattern, so the
    # only thing that changes is the noise size sigma. You see it simply grow.
    est, sigma = estimate_surface(c, D, np.random.default_rng(5))
    adv = add_attack(c, np.random.default_rng(3))
    veh = cast_rays(c)

    axL.plot(closed[:, 0], closed[:, 1], "k-", lw=1)
    axL.scatter(est[:, 0], est[:, 1], marker="x", s=14, c="green",
                label="estimated surface")
    axL.scatter(veh[:, 0], veh[:, 1], s=22, c="red", label="car hits", zorder=3)
    axL.scatter(adv[:, 0], adv[:, 1], s=22, c="orange", label="attack", zorder=3)
    axL.set_xlim(-2.5, 4.5); axL.set_ylim(D - 2, D + 6.5)   # camera follows the car
    axL.set_aspect("equal")
    axL.set_xlabel("x (m)"); axL.set_ylabel("y (m)")
    axL.set_title(f"D = {D} m    noise σ = {sigma:.2f} m")
    axL.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)

    # right panel: draw the curves up to the current distance
    line_car.set_data(dists[:f + 1], mean_v[:f + 1])
    line_att.set_data(dists[:f + 1], mean_a[:f + 1])
    return []

# ---------------------------------------------------------------
# Step 4: build the animation and save it
# ---------------------------------------------------------------
anim = FuncAnimation(fig, update, frames=len(dists), interval=300, blit=False)
anim.save("results/stage2_noise.gif", writer=PillowWriter(fps=3), dpi=80)
plt.close(fig)
print("saved results/stage2_noise.gif")