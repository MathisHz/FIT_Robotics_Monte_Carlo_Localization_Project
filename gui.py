import sys
import numpy as np
import matplotlib.pyplot as plt
from mcl import MAP, estimate_pose, get_lidar, init_particles, mcl_step, move_robot



# ==============================================================================
# GRAPHICAL INTERFACE
# ==============================================================================
def run_gui(n_particles):
    """Runs the interactive Matplotlib GUI with keyboard control.

    Args:
        n_particles: Number of particles used by the MCL filter.
    """
    plt.rcParams["keymap.back"] = plt.rcParams["keymap.forward"] = []
    fig, ax = plt.subplots(figsize=(6, 6))

    s = {"rx": 1.5, "ry": 6.5, "rt": 0.0, "method": "systematic", "ess": n_particles}
    s["px"], s["py"], s["pt"], s["pw"] = init_particles(n_particles)

    def draw():
        """Redraws the map, particles, true robot pose, estimated pose, and status title."""
        ax.clear()
        ax.imshow(MAP, origin="lower", cmap="binary", extent=[0, 10, 0, 10])
        ax.scatter(s["px"], s["py"], s=8, c="blue", alpha=0.4, label="Particles")

        ex, ey, et = estimate_pose(s["px"], s["py"], s["pt"], s["pw"])
        rx, ry, rt = s["rx"], s["ry"], s["rt"]

        ax.plot(rx, ry, "go", markersize=9, label="True robot")
        ax.plot([rx, rx + 0.5 * np.cos(rt)], [ry, ry + 0.5 * np.sin(rt)], "g-", lw=2)
        ax.plot(ex, ey, "rX", markersize=9, label="Estimate")
        ax.plot([ex, ex + 0.5 * np.cos(et)], [ey, ey + 0.5 * np.sin(et)], "r-", lw=2)

        err = np.hypot(rx - ex, ry - ey)
        ax.set_title(f"Method: {s['method']} | ESS: {s['ess']:.0f} | Error: {err:.2f}m")
        ax.set_xlabel("Arrows: move | M: change resampling | R: reset")
        ax.legend(loc="upper right", fontsize=8)
        fig.canvas.draw_idle()


    def on_key(event):
        """Handles keyboard events to move the robot, toggle resampling (M), or reset (R).

        Args:
            event: Matplotlib key press event.
        """
        if event.key == "r":
            s["rx"], s["ry"], s["rt"] = 1.5, 6.5, 0.0
            s["px"], s["py"], s["pt"], s["pw"] = init_particles(n_particles)
        elif event.key == "m":
            if s["method"] == "multinomial":
                s["method"] = "systematic"
            else:
                s["method"] = "multinomial"
        else:
            moves = {"up": (0, 0.5), "down": (0, -0.5), "left": (0.4, 0), "right": (-0.4, 0)}
            if event.key not in moves:
                return
            d_rot, d_trans = moves[event.key]
            nx, ny, nt, moved = move_robot(s["rx"], s["ry"], s["rt"], d_rot, d_trans)
            if not moved:
                return
            s["rx"], s["ry"], s["rt"] = nx, ny, nt
            z = get_lidar(nx, ny, nt)
            s["px"], s["py"], s["pt"], s["pw"], s["ess"] = mcl_step(
                s["px"], s["py"], s["pt"], s["pw"], d_rot, d_trans, z, s["method"]
            )
        draw()

    fig.canvas.mpl_connect("key_press_event", on_key)
    draw()
    plt.show()


if __name__ == "__main__":
    if (sys.argv[1:]) :
        run_gui(int(sys.argv[1]))
    else:
        run_gui(400)
