"""
lidar_sim.py  --  the MODEL (functions only, nothing is run here)

World: a flat 2D map seen from above, everything in METRES.
  - The LiDAR sensor sits at (0, 0).
  - x = sideways, y = forward (away from the sensor).
  - The car is a rectangle whose rear face is at y = D.

Sections in this file:
  STAGE 1: car_corners, ray_segment_hit, cast_rays   (virtual LiDAR)
  STAGE 2: sample_outline, estimate_surface, add_attack (attack + surface estimate)
  STAGE 3: filter_points, detect                      (defense + detector)
"""

import numpy as np
from scipy.spatial import cKDTree   # fast "nearest point" search (used in Stage 3)


# =====================================================================
# STAGE 1: the virtual LiDAR
# =====================================================================

def car_corners(D, x_center=0.0, length=4.5, width=1.8):
    """Return the 4 corners of the car rectangle.

    D        : distance from the sensor to the car's REAR face (metres)
    x_center : sideways position of the car's middle (0 = straight ahead)
    length   : car length in y direction (4.5 m)
    width    : car width in x direction (1.8 m)
    """
    x0, x1 = x_center - width / 2, x_center + width / 2   # left / right edge
    y0, y1 = D, D + length                                # rear / front edge
    # Corners in order around the rectangle:
    #   rear-left, rear-right, front-right, front-left
    # So the 4 sides are: rear, right, front, left.
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def ray_segment_hit(d, p1, p2):
    """Does a ray from the sensor cross the side p1-p2? If yes, how far?

    d      : direction of the ray, e.g. (0, 1) = straight ahead
    p1, p2 : the two end points of one side of the car

    Idea: a point on the ray is   t * d        (t = distance travelled)
          a point on the side is  p1 + s * e   (s = 0 at p1, s = 1 at p2)
    A hit means both points are the same. Solving gives t and s.

    Returns t (distance along the ray) or None if the ray misses.
    """
    e = p2 - p1                                  # vector along the side
    denom = d[0] * e[1] - d[1] * e[0]            # "cross product" of d and e
    if abs(denom) < 1e-12:                       # ray runs parallel to the side
        return None                              # -> they never cross
    t = (p1[0] * e[1] - p1[1] * e[0]) / denom    # distance along the ray
    s = (p1[0] * d[1] - p1[1] * d[0]) / denom    # position along the side
    if t > 0 and 0 <= s <= 1:                    # in FRONT of sensor and ON the side
        return t
    return None


def cast_rays(corners, res_deg=0.2, fov_deg=120.0, max_range=100.0):
    """Fire rays from the sensor and collect the points where they hit the car.

    res_deg   : angle between neighbouring rays (0.2 degrees)
    fov_deg   : field of view, total opening angle (120 degrees = -60..+60)
    max_range : hits farther than this are ignored (100 m)

    Returns an array of (x, y) hit points = the "point cloud" of the car.
    """
    # All ray angles from -60 to +60 degrees, one every 0.2 degrees.
    # (1e-9 makes sure the last angle, +60, is included.) Then convert to radians.
    angles = np.deg2rad(np.arange(-fov_deg / 2, fov_deg / 2 + 1e-9, res_deg))
    points = []                                  # hit points collected here

    for th in angles:                            # LOOP 1: one ray at a time
        # Direction of this ray. th = 0 gives (0, 1) = straight ahead.
        d = np.array([np.sin(th), np.cos(th)])
        best_t = None                            # "no hit found yet"

        for i in range(4):                       # LOOP 2: test all 4 sides of the car
            # side i goes from corner i to the next corner (% 4 wraps 3 -> 0)
            t = ray_segment_hit(d, corners[i], corners[(i + 1) % 4])
            if t is not None and t <= max_range:
                # Keep the SMALLEST t = the FIRST surface the laser touches.
                # (A real laser cannot pass through the car.)
                if best_t is None or t < best_t:
                    best_t = t

        if best_t is not None:                   # this ray hit the car
            points.append(best_t * d)            # position = distance * direction

    return np.array(points)                      # most rays miss; only a few hit


# =====================================================================
# STAGE 2: the attack and the estimated surface
# =====================================================================

def sample_outline(corners, n=128):
    """Return n evenly spaced points along the car's outline (the TRUE surface)."""
    closed = np.vstack([corners, corners[0]])    # repeat first corner to close the loop
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)   # length of each side
    cum = np.concatenate([[0], np.cumsum(seg)])             # distance walked so far
    s = np.linspace(0, cum[-1], n, endpoint=False)          # n evenly spaced positions
    x = np.interp(s, cum, closed[:, 0])          # convert walked distance -> x, y
    y = np.interp(s, cum, closed[:, 1])
    return np.column_stack([x, y])


def estimate_surface(corners, D, rng, n_est=128, sigma0=0.02, k=0.002):
    """Stand-in for the paper's neural network: true outline + random noise.

    The noise (sigma) grows with distance, because far away the point cloud
    is sparse and the estimate gets worse:   sigma = sigma0 + k * D   (metres)
    """
    sigma = sigma0 + k * D
    est = sample_outline(corners, n_est)
    est = est + rng.normal(0.0, sigma, est.shape)   # add Gaussian noise to every point
    return est, sigma


def add_attack(corners, rng, n_clusters=3, pts_per_cluster=20,
               radius=0.15, margin=0.5, gap=0.0):
    """Create fake 'adversarial' points: small round clusters NEAR (not on) the car.

    n_clusters      : number of clusters (objects)
    pts_per_cluster : points in each cluster
    radius          : size of each cluster (a disk of this radius)
    margin          : clusters are placed at most this far from the car's box
    gap             : minimum free space between cluster and car
    """
    x0, x1 = corners[:, 0].min(), corners[:, 0].max()    # car box edges
    y0, y1 = corners[:, 1].min(), corners[:, 1].max()
    clusters = []
    while len(clusters) < n_clusters:
        # pick a random centre in a box around the car
        c = np.array([rng.uniform(x0 - margin, x1 + margin),
                      rng.uniform(y0 - margin, y1 + margin)])
        # distance from that centre to the car rectangle (0 if inside)
        dx = max(x0 - c[0], 0.0, c[0] - x1)
        dy = max(y0 - c[1], 0.0, c[1] - y1)
        if np.hypot(dx, dy) < radius + gap:      # too close / inside the car: try again
            continue
        # scatter points uniformly inside a disk (sqrt gives an even spread)
        r = radius * np.sqrt(rng.random(pts_per_cluster))
        a = rng.uniform(0, 2 * np.pi, pts_per_cluster)
        clusters.append(c + np.column_stack([r * np.cos(a), r * np.sin(a)]))
    return np.vstack(clusters)


# =====================================================================
# STAGE 3: the defense (filter) and a simple detector
# =====================================================================

def filter_points(cloud, est, T):
    """THE DEFENSE: remove every point farther than T from the estimated surface.

    cloud : all points (car points + attack points)
    est   : estimated surface points
    T     : threshold in metres
    """
    d = cKDTree(est).query(cloud)[0]    # d_i = distance to nearest estimate point
    return cloud[d <= T]                # keep only points with d_i <= T


def detect(cloud, min_pts=8, w_range=(1.5, 2.2), max_depth=5.0):
    """Simple detector: 'car found' if there are enough points and the
    bounding box of the points is car-sized.

    min_pts   : need at least this many points
    w_range   : allowed width of the point group (visible rear face ~1.8 m)
    max_depth : allowed extent in the forward direction
    """
    if len(cloud) < min_pts:
        return False
    w = cloud[:, 0].max() - cloud[:, 0].min()    # width of the group
    h = cloud[:, 1].max() - cloud[:, 1].min()    # depth of the group
    return (w_range[0] <= w <= w_range[1]) and (h <= max_depth)

### This method is used only in stage6.py
def defend_with_trigger(cloud, est, T, **detector_kwargs):
    if detect(cloud, **detector_kwargs):
        return True, False                       # found without defense
    cleaned = filter_points(cloud, est, T)       # not found: filter, look again
    return detect(cleaned, **detector_kwargs), True    