# 2D LiDAR Simulation and Adversarial Point Defense

This project is a small, two-dimensional LiDAR simulation. It uses mathematics to model rays, a car, a surface estimate, an adversarial attack, and a defense filter.

The project is mainly for learning and experiments. It is not a real physical LiDAR system.

---

## What is a LiDAR?

LiDAR is a sensor that measures distances using laser beams.

In a real LiDAR:

1. The sensor sends laser light.
2. The light hits an object.
3. The sensor measures how long it takes for the light to return.
4. The sensor converts this time into a distance.
5. Many measurements become a **point cloud**.

In this project, there is no physical laser. The ray directions are generated mathematically, and ray/rectangle intersections are calculated by the Python code.

---

## What the Project Does

The project follows these main steps:

1. Create a virtual car.
2. Create virtual LiDAR rays.
3. Calculate the simulated LiDAR point cloud.
4. Add fake points that represent an adversarial attack.
5. Estimate the car surface.
6. Filter points that are far from the estimated surface.
7. Test whether the remaining points are recognized as a car.
8. Study how distance, noise, thresholds, and resolution affect detection.

---

## Coordinate System

The simulation uses a two-dimensional top-down view.

- The sensor is at `(0, 0)`.
- Positive `x` represents right or left sideways position.
- Positive `y` represents forward distance.
- All distances are in metres.
- The car is a rectangle in the horizontal plane.
- The rear face of the car is placed at distance `D`.

For example:

```text
          front of car
       __________________
      |                  |
      |                  |
      |      CAR         |
      |                  |
      |__________________|
           rear face
             y = D

          SENSOR
          (0, 0)
```

The car is 4.5 m long and 1.8 m wide by default.

---

## How the Virtual Rays Work

The rays begin at the sensor.

A ray direction is calculated from an angle `theta`:

```python
d = np.array([np.sin(theta), np.cos(theta)])
```

A ray position is calculated by:

$$
\mathbf{r}(t)=t\mathbf{d}
$$

where:

- `t` is the distance from the sensor
- `d` is the ray direction

A car edge is represented by:

$$
\mathbf{s}(u)=\mathbf{p}_1+u(\mathbf{p}_2-\mathbf{p}_1)
$$

The program finds values of `t` and `u` that solve:

$$
t\mathbf{d}=\mathbf{p}_1+u(\mathbf{p}_2-\mathbf{p}_1)
$$

The ray hits the car only if:

- `t` is positive
- `t` is within the maximum sensor range
- `u` is between 0 and 1
- the intersection is on the actual edge segment

The final hit coordinate is:

$$
(x,y)=t(\sin(\theta),\cos(\theta))
$$

This is exact ray-casting based on geometry. The code does not actually emit or receive light.

---

## Point-Density Formula

The expected number of rays hitting a car face is approximately:

$$
N \approx \frac{W}{D\Delta\theta}
$$

where:

- `N` is the approximate number of hit points
- `W` is the car width, 1.8 m
- `D` is the distance from the sensor
- `Delta theta` is the angle between two neighbouring rays

The ray angle must be converted to radians:

```python
np.deg2rad(res_deg)
```

As the distance `D` increases, the rays spread farther apart and fewer rays hit the car.

---

## Main Project Files

| File | Purpose |
|---|---|
| `lidar_sim.py` | Contains the main simulation functions. |
| `stage1.py` | Builds the virtual LiDAR and validates point density. |
| `stage2.py` | Adds an adversarial attack and estimates the car surface. |
| `stage3.py` | Tests the defense filter and car detector. |
| `stage4.py` | Performs Monte Carlo and statistical experiments. |
| `stage5.py` | Studies sensitivity to noise and surface resolution. |
| `animate_stage1.py` | Creates an animation of the Stage 1 simulation. |
| `run_all.py` | Runs several stage scripts in sequence. |

---

# Project Stages

## Stage 1: Virtual LiDAR

**File:** `stage1.py`

Stage 1 creates a car at 20 m and shifted 1.5 m to the right. It generates LiDAR rays and plots:

- the car outline
- the simulated LiDAR points
- the sensor position

It also counts the number of LiDAR points for cars at:

```text
10, 15, 20, 25, 30, 35, 40, 45, 50 metres
```

The simulated result is compared with the theoretical formula:

$$
N \approx \frac{W}{D\Delta\theta}
$$

Output figures:

- `results/fig1_pointcloud.png`
- `results/fig2_points_vs_distance.png`

---

## Stage 2: Adversarial Attack and Surface Estimate

**File:** `stage2.py`

Stage 2 creates three types of points:

1. **Vehicle points**

   These are calculated where the LiDAR rays hit the real car.

2. **Adversarial points**

   These are fake point clusters placed near the car. They represent a possible adversarial LiDAR attack.

3. **Estimated surface points**

   These represent an estimated model of the car surface.

The estimate includes random Gaussian noise:

$$
\sigma=\sigma_0+kD
$$

where:

- `sigma0` is the basic noise level
- `k` controls how quickly noise grows with distance
- `D` is the distance

The stage compares distances between:

- real vehicle points and the estimated surface
- fake adversarial points and the estimated surface

Output figures:

- `results/fig3_attack_clouds.png`
- `results/fig4_distance_separation.png`

---

## Stage 3: Defense Filter and Detector

**File:** `stage3.py`

Stage 3 tests the defense:

```text
All points
    ->
Calculate distance to estimated surface
    ->
Remove points farther than threshold T
    ->
Run car detector
```

The threshold `T` is tested from 0.02 m to 0.40 m.

The detector checks:

- whether enough points remain
- whether the horizontal width is car-sized
- whether the depth is not too large

The main result is the **detection rate**:

```math
\text{Detection rate}
=
\frac{\text{number of scenes in which a car is detected}}
{\text{total number of scenes}}
```

Output figures:

- `results/fig5_dr_vs_T.png`
- `results/fig6_heatmap.png`

---

## Stage 4: Monte Carlo and Statistical Experiments

**File:** `stage4.py`

Stage 4 repeats random scenes many times.

Monte Carlo simulation means running many random experiments and calculating average results. This makes the results more reliable than testing only one scene.

The stage:

1. Studies convergence at 50 m.
2. Uses 500 development scenes to find the best threshold.
3. Finds a threshold for every test distance.
4. Fits an adaptive threshold:

$$
T(D)=a+bD
$$

5. Tests fixed and adaptive thresholds on 1000 new scenes.
6. Uses 95% confidence intervals to show uncertainty.

It compares:

- no defense
- fixed threshold `T`
- distance-adaptive threshold `T(D)`

Output figures:

- `results/fig7_convergence.png`
- `results/fig8_adaptive_T.png`
- `results/fig9_comparison.png`

---

## Stage 5: Sensitivity Analysis

**File:** `stage5.py`

Stage 5 tests how important different assumptions are.

It studies:

### Surface-estimate noise

How does detection change when the estimated surface is noisy?

### Estimated-surface resolution

How does detection change when the estimated surface contains 32, 64, 128, 256, or 512 points?

### Distance-dependent noise

How does the best threshold change if noise grows faster with distance?

This stage answers questions such as:

- What happens if the estimate is less accurate?
- Is a fixed threshold always enough?
- Does the optimal threshold depend on distance?
- How much does surface resolution affect detection?

Output figures:

- `results/fig10_noise_curves.png`
- `results/fig11_ceiling_vs_noise.png`
- `results/fig12_resolution.png`
- `results/fig13_T_vs_noise_slope.png`

---

## Animation

**File:** `animate_stage1.py`

This script creates an animated Stage 1 visualization. It is only for presentation and helps show how the virtual LiDAR point cloud changes.

---

## How to Run the Project

### 1. Open a terminal in the project folder

```bash
cd "D:\HSRW-Subjects\5th Semester\Advanced simulation and modelling\lidar_project"
```

### 2. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
venv\Scripts\activate.bat
```

### 3. Run every stage

```bash
python run_all.py
```

This runs:

```text
stage1.py
stage2.py
stage3.py
stage4.py
stage5.py
animate_stage1.py
```

### 4. Run only stages 1 to 3

```bash
python run_all.py 3
```

Stages 4 and 5 may take several minutes because they run many random scenes.

### 5. Run one stage directly

```bash
python stage1.py
python stage2.py
python stage3.py
python stage4.py
python stage5.py
```

All saved figures are placed in the `results/` folder.

---

## Required Python Packages

The project mainly uses:

- `numpy`
- `matplotlib`
- `scipy`

Install them in the Python environment with:

```bash
pip install numpy matplotlib scipy
```

---

## Important Functions

### `car_corners()`

Creates the four corners of the car rectangle.

### `ray_segment_hit()`

Tests whether one ray intersects one car edge.

### `cast_rays()`

Generates all rays and collects their intersections with the car.

### `sample_outline()`

Creates evenly distributed points along the true car outline.

### `estimate_surface()`

Creates a noisy estimated surface.

### `add_attack()`

Creates fake clusters of adversarial points near the car.

### `filter_points()`

Keeps points close to the estimated surface and removes distant points.

### `detect()`

Checks whether the remaining points have a car-like shape.

---

## Limitations

This project is a simplified model.

It does not include:

- real laser or sensor hardware
- time-of-flight measurement
- real sensor noise
- weather effects
- reflections
- three-dimensional objects
- vehicle movement
- realistic LiDAR calibration
- real adversarial point-cloud data

It also assumes:

- a perfect rectangular car
- known sensor position
- no measurement noise in Stage 1
- a simple two-dimensional environment

Therefore, the exact numerical values are synthetic. However, the project is useful for understanding ray casting, point density, defense thresholds, and the effect of uncertainty.

---

## Short Summary

The project is an experiment in virtual sensing and defense.

1. A 2D car and LiDAR are mathematically modeled.
2. The rays and their intersections are calculated.
3. A fake point-cloud attack is added.
4. A noisy estimate of the car surface is created.
5. A threshold filter removes suspicious points.
6. A simple detector decides whether a car is present.
7. Random experiments show how distance and noise affect the result.
