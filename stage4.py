import numpy as np
import matplotlib.pyplot as plt
from lidar_sim import (car_corners, cast_rays, add_attack,
                       estimate_surface, filter_points, detect)

dists = [10, 20, 30, 40, 50]
Ts = np.round(np.arange(0.02, 0.42, 0.02), 2)

def make_scene(D, rng):
    """One random scene: attacked cloud + noisy estimated surface."""
    c = car_corners(D, x_center=rng.uniform(-1.5, 1.5))
    cloud = np.vstack([cast_rays(c), add_attack(c, rng)])
    est, _ = estimate_surface(c, D, rng)
    return cloud, est

def ci95(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n)

# =====================================================
# Part 1: Monte Carlo convergence (hardest case: 50 m)
# =====================================================
rng = np.random.default_rng(100)
N_MAX, T_FIX, D_CONV = 2000, 0.12, 50
hits = np.zeros(N_MAX)
for k in range(N_MAX):
    cloud, est = make_scene(D_CONV, rng)
    hits[k] = detect(filter_points(cloud, est, T_FIX))

ns = np.array([50, 100, 200, 500, 1000, 2000])
est_dr = np.array([hits[:n].mean() for n in ns])
err = np.array([ci95(p, n) for p, n in zip(est_dr, ns)])
print(f"Convergence at D={D_CONV} m, T={T_FIX} m")
for n, p, e in zip(ns, est_dr, err):
    print(f"  N={n:5d}: DR = {p:.3f} +/- {e:.3f}")

plt.figure(figsize=(6, 4))
plt.errorbar(ns, est_dr, yerr=err, fmt="o-", capsize=4)
plt.xscale("log")
plt.xlabel("number of random scenes N"); plt.ylabel("detection rate")
plt.title(f"Monte Carlo convergence (D = {D_CONV} m, T = {T_FIX} m)")
plt.grid(True)
plt.savefig("results/fig7_convergence.png", dpi=150)

# =====================================================
# Part 2: development set -> fit T(D)
# =====================================================
rng_dev = np.random.default_rng(200)
N_DEV = 500
DR_dev = np.zeros((len(dists), len(Ts)))
for i, D in enumerate(dists):
    for _ in range(N_DEV):
        cloud, est = make_scene(D, rng_dev)
        for j, T in enumerate(Ts):
            DR_dev[i, j] += detect(filter_points(cloud, est, T))
    DR_dev[i] /= N_DEV

# best T per distance = centre of the near-optimal window (within 0.02 of max)
T_best = np.array([Ts[DR_dev[i] >= DR_dev[i].max() - 0.02].mean()
                   for i in range(len(dists))])
b, a = np.polyfit(dists, T_best, 1)             # T(D) = a + b*D
T_fixed = Ts[DR_dev.mean(axis=0).argmax()]      # best single T over all distances
print(f"\nBest T per distance (dev): {dict(zip(dists, np.round(T_best, 3)))}")
print(f"Adaptive rule: T(D) = {a:.3f} + {b:.5f} * D")
print(f"Best fixed T (dev): {T_fixed:.2f} m")

plt.figure(figsize=(6, 4))
plt.plot(dists, T_best, "o", label="best T per distance (dev set)")
plt.plot(dists, a + b * np.array(dists), "-", label=f"fit: T = {a:.3f} + {b:.4f}·D")
plt.axhline(T_fixed, ls="--", c="gray", label=f"best fixed T = {T_fixed:.2f}")
plt.xlabel("distance D (m)"); plt.ylabel("threshold T (m)")
plt.title("Distance-adaptive threshold"); plt.legend(); plt.grid(True)
plt.savefig("results/fig8_adaptive_T.png", dpi=150)

# =====================================================
# Part 3: evaluation on NEW scenes (paired comparison)
# =====================================================
rng_eval = np.random.default_rng(300)
N_EVAL = 1000
res = {}
print(f"\nEvaluation on {N_EVAL} new scenes per distance")
print(f"{'D':>4} | {'no defense':>12} | {'fixed T':>12} | {'adaptive T':>12} | adaptive - fixed")
for D in dists:
    T_ad = a + b * D
    h0 = np.zeros(N_EVAL); h1 = np.zeros(N_EVAL); h2 = np.zeros(N_EVAL)
    for k in range(N_EVAL):
        cloud, est = make_scene(D, rng_eval)
        h0[k] = detect(cloud)
        h1[k] = detect(filter_points(cloud, est, T_fixed))
        h2[k] = detect(filter_points(cloud, est, T_ad))
    diff = h2 - h1                               # paired, same scenes
    res[D] = (h0, h1, h2)
    print(f"{D:4d} | {h0.mean():5.3f}±{ci95(h0.mean(), N_EVAL):.3f} | "
          f"{h1.mean():5.3f}±{ci95(h1.mean(), N_EVAL):.3f} | "
          f"{h2.mean():5.3f}±{ci95(h2.mean(), N_EVAL):.3f} | "
          f"{diff.mean():+.3f}±{1.96 * diff.std() / np.sqrt(N_EVAL):.3f}")

x = np.arange(len(dists)); w = 0.27
plt.figure(figsize=(7.5, 4.5))
for off, idx, lab in [(-w, 0, "no defense"), (0, 1, f"fixed T = {T_fixed:.2f}"),
                      (w, 2, "adaptive T(D)")]:
    m = [res[D][idx].mean() for D in dists]
    e = [ci95(res[D][idx].mean(), N_EVAL) for D in dists]
    plt.bar(x + off, m, w, yerr=e, capsize=3, label=lab)
plt.xticks(x, dists)
plt.xlabel("distance D (m)"); plt.ylabel("detection rate")
plt.title("Held-out evaluation (95% CI)"); plt.legend(); plt.grid(True, axis="y")
plt.savefig("results/fig9_comparison.png", dpi=150)
plt.show()