import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from lidar_sim import car_corners, cast_rays, add_attack, estimate_surface, detect

Ts = np.round(np.arange(0.02, 0.42, 0.02), 2)
J12 = int(np.where(Ts == 0.12)[0][0])           # index of T = 0.12 m

def ci95(p, n):
    return 1.96 * np.sqrt(p * (1 - p) / n)

def dr_curve(D, N, seed, sigma0=0.02, k=0.002, n_est=128):
    """Detection rate for every T in Ts. Same seed -> same random scenes."""
    rng = np.random.default_rng(seed)
    hits = np.zeros(len(Ts))
    for _ in range(N):
        c = car_corners(D, x_center=rng.uniform(-1.5, 1.5))
        cloud = np.vstack([cast_rays(c), add_attack(c, rng)])
        est, _ = estimate_surface(c, D, rng, n_est=n_est, sigma0=sigma0, k=k)
        d = cKDTree(est).query(cloud)[0]
        for j, T in enumerate(Ts):
            hits[j] += detect(cloud[d <= T])
    return hits / N

def window_centre(curve):
    """Centre of the near-optimal T window (within 0.02 of the maximum)."""
    return Ts[curve >= curve.max() - 0.02].mean()

D = 50
N = 500

# =========================================================
# Part A: surface-estimate noise at 50 m (sigma0 = sigma, k = 0)
# =========================================================
sigmas = [0.0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20]
curvesA = []
print(f"Part A: noise sensitivity at D={D} m, N={N} scenes per setting")
print(f"{'sigma':>6} | {'best DR':>14} | {'best T':>6} | DR at T=0.12")
for s in sigmas:
    cur = dr_curve(D, N, seed=11, sigma0=s, k=0.0)
    curvesA.append(cur)
    print(f"{s:6.2f} | {cur.max():6.3f}±{ci95(cur.max(), N):.3f} | "
          f"{Ts[cur.argmax()]:6.2f} | {cur[J12]:.3f}")

plt.figure(figsize=(7, 4.5))
for s, cur in zip(sigmas, curvesA):
    plt.plot(Ts, cur, "o-", ms=3, label=f"σ = {s:.2f} m")
plt.xlabel("threshold T (m)"); plt.ylabel("detection rate")
plt.title(f"Effect of estimate noise (D = {D} m)")
plt.legend(); plt.grid(True)
plt.savefig("results/fig10_noise_curves.png", dpi=150)

best = np.array([c.max() for c in curvesA])
plt.figure(figsize=(6, 4))
plt.errorbar(sigmas, best, yerr=[ci95(p, N) for p in best],
             fmt="o-", capsize=4, label="best T")
plt.plot(sigmas, [c[J12] for c in curvesA], "s--", label="fixed T = 0.12 m")
plt.xlabel("estimate noise σ (m)"); plt.ylabel("detection rate")
plt.title(f"Detection ceiling vs noise (D = {D} m)")
plt.legend(); plt.grid(True)
plt.savefig("results/fig11_ceiling_vs_noise.png", dpi=150)

# =========================================================
# Part B: resolution of the estimated surface (n_est)
# =========================================================
print(f"\nPart B: estimate resolution at D={D} m (default noise)")
n_ests = [32, 64, 128, 256, 512]
bestB = []
for n in n_ests:
    cur = dr_curve(D, N, seed=22, n_est=n)
    bestB.append(cur.max())
    print(f"  n_est={n:4d}: best DR = {cur.max():.3f}±{ci95(cur.max(), N):.3f} "
          f"at T = {Ts[cur.argmax()]:.2f}")

plt.figure(figsize=(6, 4))
plt.errorbar(n_ests, bestB, yerr=[ci95(p, N) for p in bestB], fmt="o-", capsize=4)
plt.xscale("log", base=2)
plt.xlabel("points in estimated surface (n_est)"); plt.ylabel("best detection rate")
plt.title(f"Estimate resolution (D = {D} m)")
plt.grid(True)
plt.savefig("results/fig12_resolution.png", dpi=150)

# =========================================================
# Part C: does the best T depend on distance if noise grows faster?
# =========================================================
print("\nPart C: best T per distance for two noise slopes (N=300)")
dists = [10, 20, 30, 40, 50]
plt.figure(figsize=(6, 4))
for k in [0.002, 0.006]:
    tb, mx = [], []
    for Dk in dists:
        cur = dr_curve(Dk, 300, seed=33, sigma0=0.02, k=k)
        tb.append(window_centre(cur)); mx.append(cur.max())
    print(f"  k={k}: best T = {np.round(tb, 3)}, max DR = {np.round(mx, 2)}")
    plt.plot(dists, tb, "o-", label=f"σ = 0.02 + {k}·D")
plt.xlabel("distance D (m)"); plt.ylabel("best threshold T (m)")
plt.title("Does the optimal T shift with distance?")
plt.legend(); plt.grid(True)
plt.savefig("results/fig13_T_vs_noise_slope.png", dpi=150)
plt.show()