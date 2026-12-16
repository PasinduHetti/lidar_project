import numpy as np
import matplotlib.pyplot as plt
from lidar_sim import (car_corners, cast_rays, add_attack,
                       estimate_surface, filter_points, detect)

rng = np.random.default_rng(1)
Ts = np.round(np.arange(0.02, 0.42, 0.02), 2)
dists = [10, 20, 30, 40, 50]
N_SCENES = 300

# Sanity check: a clean car (no attack, no filter) must be detected
for D in dists:
    ok = sum(detect(cast_rays(car_corners(D, x_center=rng.uniform(-1.5, 1.5))))
             for _ in range(N_SCENES))
    print(f"Clean car, D={D} m: DR = {ok / N_SCENES:.2f}")

# Baseline: detection with attack but no defense
print("No defense baseline:")
base = {}
for D in dists:
    ok = 0
    for _ in range(N_SCENES):
        c = car_corners(D, x_center=rng.uniform(-1.5, 1.5))
        cloud = np.vstack([cast_rays(c), add_attack(c, rng)])
        ok += detect(cloud)
    base[D] = ok / N_SCENES
    print(f"  D={D:2d} m: DR = {base[D]:.2f}")

# Sweep T and D
DR = np.zeros((len(dists), len(Ts)))
for i, D in enumerate(dists):
    for _ in range(N_SCENES):
        c = car_corners(D, x_center=rng.uniform(-1.5, 1.5))
        veh = cast_rays(c)
        cloud = np.vstack([veh, add_attack(c, rng)])
        est, _ = estimate_surface(c, D, rng)
        for j, T in enumerate(Ts):
            DR[i, j] += detect(filter_points(cloud, est, T))
    DR[i] /= N_SCENES
    print(f"D={D} m: best T = {Ts[DR[i].argmax()]:.2f}, DR = {DR[i].max():.2f}")

# Figure 5: detection rate vs T
plt.figure(figsize=(7, 4.5))
for i, D in enumerate(dists):
    plt.plot(Ts, DR[i], "o-", label=f"{D} m")
plt.xlabel("threshold T (m)"); plt.ylabel("detection rate")
plt.title("Detection rate vs threshold"); plt.legend(); plt.grid(True)
plt.savefig("results/fig5_dr_vs_T.png", dpi=150)

# Figure 6: heatmap
plt.figure(figsize=(7, 4))
plt.imshow(DR, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1,
           extent=[Ts[0], Ts[-1], 0, len(dists)])
plt.yticks(np.arange(len(dists)) + 0.5, dists)
plt.colorbar(label="detection rate")
plt.xlabel("threshold T (m)"); plt.ylabel("distance D (m)")
plt.title("Detection rate heatmap")
plt.savefig("results/fig6_heatmap.png", dpi=150)
plt.show()