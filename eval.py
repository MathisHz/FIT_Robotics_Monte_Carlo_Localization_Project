import sys
import time
import numpy as np
from mcl import estimate_pose, get_lidar, init_particles, mcl_step, move_robot


# ==============================================================================
# EVALUATION
# ==============================================================================
def run_eval(n_steps):
    """Evaluates MCL accuracy, convergence time, and runtime over n_steps.

    Args:
        n_steps: Number of simulation steps per configuration.
    """
    print(f"{'Method':<12} | {'N':>6} | {'Pos err':>8} | {'Ang err':>8} | {'Conv':>6} | {'Time':>6}")
    print("-" * 62)

    for method in ["multinomial", "systematic"]:
        for n in [100, 500, 1000, 5000, 10000]:
            np.random.seed(42)
            rx, ry, rt = 1.5, 6.5, 0.0
            px, py, pt, pw = init_particles(n)
            conv_step = None
            t0 = time.time()

            for step in range(1, n_steps + 1):
                d_rot, d_trans = 0.0, 0.5
                nx, ny, nt, moved = move_robot(rx, ry, rt, d_rot, d_trans)
                if not moved:
                    d_rot, d_trans = 0.8, 0.0
                    nx, ny, nt, _ = move_robot(rx, ry, rt, d_rot, d_trans)
                rx, ry, rt = nx, ny, nt

                z = get_lidar(rx, ry, rt)
                px, py, pt, pw, _ = mcl_step(px, py, pt, pw, d_rot, d_trans, z, method)
                ex, ey, et = estimate_pose(px, py, pt, pw)

                pos_err = np.hypot(rx - ex, ry - ey)
                ang_err = np.degrees(abs((rt - et + np.pi) % (2 * np.pi) - np.pi))
                if conv_step is None and pos_err < 1.0 and ang_err < 25:
                    conv_step = step

            dt = time.time() - t0
            conv_str = f"{conv_step} st" if conv_step is not None else "-"
            print(f"{method:<12} | {n:>6} | {pos_err:>6.2f} m | {ang_err:>6.1f} ° | {conv_str:>6} | {dt:>5.2f}s")


if __name__ == "__main__":
    if (sys.argv[1:]) :
        run_eval(int(sys.argv[1]))
    else:
        run_eval(40)
    
