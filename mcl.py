import numpy as np

# ==============================================================================
# 2D MAP (1 = wall, 0 = free) AND LIDAR (8 beams)
# ==============================================================================
MAP = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], #0
    [1, 0, 0, 0, 1, 0, 0, 0, 0, 1], #1
    [1, 0, 0, 0, 1, 0, 0, 1, 0, 1], #2
    [1, 0, 0, 0, 0, 0, 0, 1, 0, 1], #3
    [1, 0, 1, 1, 0, 0, 0, 1, 0, 1], #4
    [1, 0, 0, 0, 0, 0, 1, 1, 0, 1], #5
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 1], #6
    [1, 0, 1, 0, 0, 1, 0, 0, 0, 1], #7
    [1, 0, 0, 0, 0, 1, 0, 0, 0, 1], #8
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1], #9
    #0  1  2  3  4  5  6  7  8  9
])
MAP_SIZE = 10
RAY_STEP = 0.25
ESS_THRESHOLD = 0.5
BEAMS = np.linspace(0, 2 * np.pi, 8, endpoint=False)


def ray_cast(x, y, theta):
    """Casts 8 Lidar beams from each pose until hitting a wall.

    Args:
        x, y, theta: Robot or particle poses (scalars or 1D arrays of length N).
    Returns:
        Array of beam distances with shape (8, N).
    """
    x, y, theta = np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(theta)
    results = []
    for a in BEAMS:
        ca, sa = np.cos(theta + a), np.sin(theta + a)
        d = np.full(len(x), float(MAP_SIZE))
        hit = np.zeros(len(x), dtype=bool)
        for dist in np.arange(0.0, float(MAP_SIZE), RAY_STEP):
            rx = np.clip(np.floor(x + dist * ca).astype(int), 0, MAP_SIZE - 1)
            ry = np.clip(np.floor(y + dist * sa).astype(int), 0, MAP_SIZE - 1)
            wall = MAP[ry, rx] == 1
            d[~hit & wall] = dist
            hit |= wall
        results.append(d)
    return np.array(results)  # shape: (8 beams, N particles)



def get_lidar(rx, ry, rtheta):
    """Returns 8 noisy Lidar distances for the true robot.

    Args:
        rx, ry, rtheta: True robot position and heading (rad).
    Returns:
        1D array of 8 noisy beam distances.
    """
    return ray_cast(rx, ry, rtheta)[:, 0] + np.random.normal(0, 0.1, len(BEAMS))


def move_robot(rx, ry, rtheta, d_rot, d_trans):
    """Moves the true robot with small noise, blocking on walls.

    Args:
        rx, ry, rtheta: Current true robot pose.
        d_rot, d_trans: Commanded rotation (rad) and translation (m).
    Returns:
        Tuple (nx, ny, ntheta, moved) where moved is False if blocked.
    """
    ntheta = (rtheta + d_rot + np.random.normal(0, 0.02) + np.pi) % (2 * np.pi) - np.pi
    step = d_trans + (np.random.normal(0, 0.02) if d_trans != 0 else 0.0)
    nx = rx + step * np.cos(ntheta)
    ny = ry + step * np.sin(ntheta)
    if 0 <= nx < MAP_SIZE and 0 <= ny < MAP_SIZE and MAP[int(ny), int(nx)] == 0:
        return nx, ny, ntheta, True
    return rx, ry, rtheta, False



# ==============================================================================
# MOTION MODEL (noisy particle movement)
# ==============================================================================
def motion_model(px, py, ptheta, d_rot, d_trans):
    """Applies the noisy odometry command to all particles.

    Args:
        px, py, ptheta: 1D arrays of current particle poses.
        d_rot, d_trans: Commanded rotation (rad) and translation (m).
    Returns:
        Tuple (px, py, ptheta) of updated particle poses.
    """
    n = len(px)
    r = d_rot + np.random.normal(0, 0.05 + 0.1 * abs(d_rot), n)
    t = d_trans + np.random.normal(0, 0.05 + 0.1 * abs(d_trans), n)
    ptheta = (ptheta + r + np.pi) % (2 * np.pi) - np.pi
    px = px + t * np.cos(ptheta)
    py = py + t * np.sin(ptheta)
    return px, py, ptheta


# ==============================================================================
# MEASUREMENT MODEL (weights based on Lidar similarity)
# ==============================================================================
def measurement_model(z_robot, px, py, ptheta):
    """Weights particles by Lidar similarity to the robot scan (0 inside walls).

    Args:
        z_robot: 1D array of 8 Lidar distances from the true robot.
        px, py, ptheta: 1D arrays of particle poses.
    Returns:
        1D array of unnormalized particle weights.
    """
    z_particles = ray_cast(px, py, ptheta)
    diff = z_particles - z_robot[:, None]
    weights = np.exp(-0.5 * np.sum((diff / 1.0) ** 2, axis=0))

    # Weight = 0 if the particle is inside a wall
    ix = np.clip(np.floor(px).astype(int), 0, MAP_SIZE - 1)
    iy = np.clip(np.floor(py).astype(int), 0, MAP_SIZE - 1)
    weights[MAP[iy, ix] == 1] = 0.0
    return weights



# ==============================================================================
# RESAMPLING (Multinomial and Systematic)
# ==============================================================================
def resample_multinomial(pw):
    """Draws N particle indices independently from weights pw.

    Args:
        pw: 1D array of normalized particle weights.
    Returns:
        1D array of N resampled indices.
    """
    cumsum = np.cumsum(pw)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, np.random.rand(len(pw)))



def resample_systematic(pw):
    """Draws N particle indices using low-variance systematic resampling.

    Args:
        pw: 1D array of normalized particle weights.
    Returns:
        1D array of N resampled indices.
    """
    n = len(pw)
    cumsum = np.cumsum(pw)
    cumsum[-1] = 1.0
    positions = (np.random.rand() + np.arange(n)) / n
    return np.searchsorted(cumsum, positions)


# ==============================================================================
# MCL ALGORITHM (initialization, 1 step, estimation)
# ==============================================================================
def init_particles(n):
    """Spreads n particles uniformly over free cells with equal weights.

    Args:
        n: Number of particles to create.
    Returns:
        Tuple (px, py, ptheta, pw) of 1D arrays with weights 1/n.
    """
    fy, fx = np.where(MAP == 0)
    i = np.random.randint(0, len(fx), n)
    return (
        fx[i] + np.random.rand(n),
        fy[i] + np.random.rand(n),
        np.random.uniform(-np.pi, np.pi, n),
        np.ones(n) / n,
    )


def estimate_pose(px, py, ptheta, pw):
    """Computes the weighted mean pose from the particle set.

    Args:
        px, py, ptheta, pw: Particle poses and normalized weights.
    Returns:
        Tuple (ex, ey, etheta) using circular mean for heading.
    """
    ex = np.sum(px * pw)
    ey = np.sum(py * pw)
    etheta = np.arctan2(np.sum(np.sin(ptheta) * pw), np.sum(np.cos(ptheta) * pw))
    return ex, ey, etheta


def mcl_step(px, py, ptheta, pw, d_rot, d_trans, z_robot, method="systematic"):
    """Runs one MCL step: motion update, weighting, and conditional ESS resampling.

    Args:
        px, py, ptheta, pw: Current particle poses and normalized weights.
        d_rot, d_trans: Odometry command (rotation in rad, translation in m).
        z_robot: 8 Lidar distances from the true robot.
        method: Resampling strategy ("systematic" or "multinomial").
    Returns:
        Tuple (px, py, ptheta, pw, ess) with updated particles and ESS.
    """
    n = len(px)
    # Step 1: Motion model
    px, py, ptheta = motion_model(px, py, ptheta, d_rot, d_trans)
    # Step 2: Measurement model
    pw = pw * measurement_model(z_robot, px, py, ptheta)
    pw = pw / np.sum(pw) if np.sum(pw) > 0 else np.ones(n) / n
    # Step 3: Resampling only if ESS drops below threshold
    ess = 1.0 / np.sum(pw ** 2)
    if ess < ESS_THRESHOLD * n:
        idx = resample_multinomial(pw) if method == "multinomial" else resample_systematic(pw)
        px, py, ptheta = px[idx], py[idx], ptheta[idx]
        pw = np.ones(n) / n
    return px, py, ptheta, pw, ess
