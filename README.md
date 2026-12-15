# VUT FIT - Robotics (ROBa) - Monte Carlo Localization (MCL) Software Project

**Academic Year**: 2026/2027, winter semester  
**Author**: Mathis Hernandez *(xhernam00, 295585)*  
**Github** : https://github.com/MathisHz/FIT_Robotics_Monte_Carlo_Localization_Project

2D particle filter localization for a mobile robot in a known $10 \times 10$ occupancy grid map, using a noisy odometry motion model and a simulated 8-beam Lidar (ray casting).

<p align="center"> <img src=gui.png alt="GUI Screenshot" width="60%"> </p>

---

## How MCL Works

Monte Carlo Localization estimates the robot's pose $(x, y, \theta)$ *(horizontal position, vertical position, orientation)* in a known map by maintaining a set of $N$ weighted hypotheses called **particles**:

1. **Initialization (Global Localization)**: $N$ particles are uniformly distributed across all free cells of the map with equal weights $w_i = 1/N$.
2. **Prediction (Motion Model)**: When the robot moves, each particle applies the same odometry command (rotation and translation) plus random Gaussian noise to account for wheel slip and drift.
3. **Correction (Measurement Model)**: An 8-beam Lidar scan is simulated for every particle via ray casting and compared to the robot's actual Lidar scan. Particles whose simulated measurements closely match the robot's scan receive higher Gaussian likelihood weights (particles inside walls get weight $0$), and weights are normalized to sum to $1$.
4. **Adaptive Resampling**: Whenever the Effective Sample Size ($\text{ESS} = 1 / \sum w_i^2$) drops below $0.5 N$, a new generation of $N$ particles is drawn proportionally to the cumulative weight distribution, discarding unlikely poses and concentrating particles around the true pose:
   - **Multinomial Resampling**: Draws $N$ independent uniform random numbers in $[0, 1)$. Simple, but introduces higher sampling variance (good particles can occasionally be lost by chance).
   - **Systematic Resampling (Low-Variance)**: Draws a single random offset $u \in [0, 1/N)$ and selects $N$ evenly spaced positions $u + k/N$ ($k = 0, \dots, N-1$). Guarantees that any particle with weight $> 1/N$ is selected at least once, preserving diversity and stability.
5. **Pose Estimation**: The estimated robot pose is obtained from the weighted average of particle positions and the circular weighted mean of particle headings.

---


## Requirements

- Python 3
- `numpy`
- `matplotlib`

```bash
pip install numpy matplotlib
```

---

## Project Structure & Algorithm Mapping

- **`mcl.py`** - Core simulation and MCL algorithm:
  - **Map & Robot Simulation**: `MAP`, `BEAMS`, `ray_cast`, `get_lidar`, `move_robot`
  - **Motion Model**: `motion_model` (noisy odometry sampling)
  - **Measurement Model**: `measurement_model` (Gaussian beam likelihood + zero weight inside walls)
  - **Resampling**: `resample_multinomial` and `resample_systematic` (low-variance)
  - **MCL Loop & Estimation**: `init_particles`, `estimate_pose` (weighted position and circular mean heading), `mcl_step` (resamples only when $\text{ESS} < 0.5 N$)
- **`gui.py`** - Interactive visualization of particles, true pose, and estimated pose with keyboard control.
- **`eval.py`** - Quantitative evaluation of global localization ($N = 100$ to $10\,000$ particles), comparing position/heading error, convergence speed, and runtime between multinomial and systematic resampling.
- **`Makefile`** - Helper commands to run the GUI, evaluation, and cleanup.


---

## Usage

### 1. Interactive GUI

Run *(with the default 400 particles)*:

```bash
make gui
```
or
```bash
python3 gui.py
```

Or specify a custom number of particles:

```bash
make gui 1000
```
or
```bash
python3 gui.py 1000
```

**Keyboard controls:**
- **Up / Down arrows**: Move forward / backward
- **Left / Right arrows**: Rotate left / right
- **`M`**: Toggle resampling method (`systematic` / `multinomial`)
- **`R`**: Reset robot pose and reinitialize global localization


### 2. Quantitative Evaluation

Evaluates global localization accuracy, convergence speed, and runtime from 100 to 10,000 particles over a specified number of steps steps for both multinomial and systematic resampling

Run the benchmark without GUI *(with the default 40 steps)*:

```bash
make eval
```
or
```bash
python3 eval.py
```

Or specify a custom number of steps:
```bash
make eval 100
```
or
```bash
python3 eval.py 100
```


### 3. Clean temporary files

```bash
make clean
```
