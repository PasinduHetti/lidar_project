import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from lidar_sim import car_corners, cast_rays, add_attack, estimate_surface

rng = np.random.default_rng(42)          # fixed seed = reproducible

# ---------- Figure 3: clean / attacked / estimated surface ----------
D = 20
corners = car_corners(D, x_center=1.5)
veh = cast_rays(corners)
adv = add_attack(corners, rng)
est, sigma = estimate_surface(corners, D, rng)
closed = np.vstack([corners, corners[0]])

fig, axs = plt.subplots(1, 3, figsize=(14, 5), sharex=True, sharey=True)
for ax in axs:
    ax.plot(closed[:, 0], closed[:, 1], "k-")
    ax.scatter([0], [0], marker="^", c="blue", s=60)
    ax.set_aspect("equal")
    ax.set_xlim(-4, 7); ax.set_ylim(D - 5, D + 10)
    ax.set_xlabel("x (m)")
axs[0].scatter(veh[:, 0], veh[:, 1], s=25, c="red")
axs[0].set_title("Clean cloud")
axs[1].scatter(veh[:, 0], veh[:, 1], s=25, c="red", label="vehicle")
axs[1].scatter(adv[:, 0], adv[:, 1], s=25, c="orange", label="adversarial")
axs[1].set_title("Attacked cloud"); axs[1].legend()
axs[2].scatter(veh[:, 0], veh[:, 1], s=25, c="red")
axs[2].scatter(adv[:, 0], adv[:, 1], s=25, c="orange")
axs[2].scatter(est[:, 0], est[:, 1], s=15, c="green", marker="x",
               label=f"estimated surface (σ={sigma:.2f} m)")
axs[2].set_title("With estimated surface"); axs[2].legend()
axs[0].set_ylabel("y (m)")
plt.tight_layout()
plt.savefig("results/fig3_attack_clouds.png", dpi=150)

# ---------- Check: distance d_i to the estimated surface ----------
print(f"{'D':>4} | {'vehicle d_i: mean / max':>26} | {'adversarial d_i: mean / min':>28}")
means_v, means_a, dists = [], [], range(10, 55, 10)
for Dk in dists:
    dv, da = [], []
    for _ in range(200):                       # 200 random scenes per distance
        c = car_corners(Dk, x_center=1.5)
        v = cast_rays(c)
        a = add_attack(c, rng)
        e, _ = estimate_surface(c, Dk, rng)
        tree = cKDTree(e)
        dv.extend(tree.query(v)[0])            # nearest-point distances
        da.extend(tree.query(a)[0])
    dv, da = np.array(dv), np.array(da)
    means_v.append(dv.mean()); means_a.append(da.mean())
    print(f"{Dk:4d} | {dv.mean():10.3f} / {dv.max():8.3f}     | "
          f"{da.mean():10.3f} / {da.min():8.3f}")

plt.figure(figsize=(6, 4))
plt.plot(list(dists), means_v, "o-", c="red", label="vehicle points")
plt.plot(list(dists), means_a, "s-", c="orange", label="adversarial points")
plt.xlabel("distance D (m)"); plt.ylabel("mean distance d_i to estimated surface (m)")
plt.title("Separation between vehicle and attack points")
plt.legend(); plt.grid(True)
plt.savefig("results/fig4_distance_separation.png", dpi=150)
plt.show()