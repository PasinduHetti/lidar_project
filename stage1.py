"""
stage1.py  --  STAGE 1: build the virtual LiDAR and VALIDATE it.

Two questions:
  1. What does the point cloud of a car look like?        -> Figure 1
  2. How does the number of points change with distance?  -> Figure 2
     (and does it match the formula N = W / (D * dtheta)?)
"""

import numpy as np
import matplotlib.pyplot as plt
from lidar_sim import car_corners, cast_rays   # the functions from lidar_sim.py

RES_DEG = 0.2    # angle between rays (degrees)
WIDTH = 1.8      # car width (metres), used in the formula

# ---------------------------------------------------------------
# Figure 1: point cloud of ONE scene (car at 20 m, shifted 1.5 m right)
# ---------------------------------------------------------------
corners = car_corners(D=20, x_center=1.5)        # build the car
pts = cast_rays(corners, res_deg=RES_DEG)        # fire the rays, get hit points

plt.figure(figsize=(5, 6))
closed = np.vstack([corners, corners[0]])        # repeat first corner to close outline
plt.plot(closed[:, 0], closed[:, 1], "k-", label="car outline")
plt.scatter(pts[:, 0], pts[:, 1], s=12, c="red", label="LiDAR hits")
plt.scatter([0], [0], marker="^", c="blue", s=80, label="sensor")
plt.xlabel("x (m)"); plt.ylabel("y (m)")
plt.title("Top-down LiDAR view (car at 20 m)")
plt.axis("equal"); plt.legend()
plt.savefig("results/fig1_pointcloud.png", dpi=150)

# ---------------------------------------------------------------
# Figure 2: number of car points vs distance  (the VALIDATION)
# ---------------------------------------------------------------
distances = np.arange(10, 55, 5)                 # 10, 15, ..., 50 m

# Simulation: count the hit points for each distance.
counts = [len(cast_rays(car_corners(D), res_deg=RES_DEG)) for D in distances]

# Theory: neighbouring rays are D * dtheta metres apart at distance D,
# so a car face of width W receives about  W / (D * dtheta)  rays.
theory = WIDTH / (distances * np.deg2rad(RES_DEG))

for D, n in zip(distances, counts):
    print(f"D = {D:2d} m  ->  {n:3d} points")

plt.figure(figsize=(6, 4))
plt.plot(distances, counts, "o-", label="simulation")
plt.plot(distances, theory, "--", label="theory  W / (D·Δθ)")
plt.xlabel("distance D (m)"); plt.ylabel("points on car")
plt.title("Point density falls with distance")
plt.legend(); plt.grid(True)
plt.savefig("results/fig2_points_vs_distance.png", dpi=150)
plt.show()