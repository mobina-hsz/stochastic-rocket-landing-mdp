# Stochastic Rocket Landing Control via Markov Decision Processes (MDP)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vectorized-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Sparse_Linear_Algebra-8CAAE6?logo=scipy&logoColor=white)
![Course](https://img.shields.io/badge/IUST-Artificial_Intelligence_(Fall_2026)-success)

A vectorized **Dynamic Programming** and **Markov Decision Process (MDP)** flight controller designed to autonomously land an orbital-class booster (modeled after the SpaceX Falcon 9) on an autonomous spaceport drone ship (*Of Course I Still Love You* — OCISLY) under stochastic atmospheric crosswinds.

> **Academic Context:** Developed as part of the **Artificial Intelligence** course at **Iran University of Science and Technology (IUST)**, Fall 2026 (پاییز ۱۴۰۵), instructed by **Dr. Mohammadi**.

---

## Overview

Deterministic, hardcoded landing trajectories fail in the presence of unpredictable lateral wind gusts. This project formulates the powered descent and landing problem as a finite-state, discrete-time **MDP**, computing mathematically optimal policies ($\pi^*$) that balance **fuel efficiency** against **crash risk**.

Key highlights of this implementation:
* **Fully Vectorized Operations:** Built with NumPy and SciPy for fast Bellman updates over the full state-action space.
* **Exact & Iterative Solvers:** Implements and benchmarks **Value Iteration** and **Policy Iteration** (using both iterative evaluation and exact sparse linear system solvers).
* **Sensitivity & Trade-off Analysis:** Evaluates optimal policy behavior across 6 physical and reward configurations.
* **Rich Visualizations:** Includes spatial policy heatmaps, vertical braking curves, and interactive landing animations.

---

## MDP Formulation

### 1. State Space ($\mathcal{S}$)
Each non-terminal state is represented as a 5-tuple:

$$s = \langle x, y, v_x, v_y, f \rangle$$

| Variable | Domain | Description |
| :--- | :--- | :--- |
| $x$ | $\{0, 1, \dots, 8\}$ | Horizontal position on the grid (drone ship deck spans $x \in \{3, 4, 5\}$) |
| $y$ | $\{1, 2, \dots, 9\}$ | Altitude above sea/deck ($y = 0$ triggers landing or crash evaluation) |
| $v_x$ | $\{-2, -1, 0, +1, +2\}$ | Horizontal velocity |
| $v_y$ | $\{-3, -2, -1, 0, +1\}$ | Vertical velocity (negative values indicate downward descent) |
| $f$ | $\{0, 1, \dots, 8\}$ | Remaining fuel units |

Additionally, there are three absorbing terminal states with $V(s_{\text{term}}) = 0$: `LANDED`, `CRASHED`, and `OUT_OF_BOUNDS`.

### 2. Action Space ($\mathcal{A}$)
At each time step, the controller selects one of five thruster actions:

$$a \in \{\text{COAST},\ \text{MAIN\_LOW},\ \text{MAIN\_HIGH},\ \text{THRUST\_LEFT},\ \text{THRUST\_RIGHT}\}$$

If remaining fuel is insufficient for the chosen action, the system automatically defaults to `COAST`.

### 3. Transition Dynamics & Stochasticity
State transitions are governed by downward gravity ($g = -1$) and stochastic lateral crosswinds $w \in \{-1, 0, +1\}$ occurring with probabilities:

$$P(w) = \left(\frac{p_{\text{eff}}}{2},\ 1 - p_{\text{eff}},\ \frac{p_{\text{eff}}}{2}\right)$$

### 4. Reward Function
* **Safe Touchdown:** $+100 + \beta f'$
* **Out of Bounds (Safe Ocean Abort):** $-60$
* **Hard Crash (Deck or Ocean):** $-120$
* **Step Reward (In-flight):** $`r_{\text{living}} - \alpha \cdot c_{\text{fuel}}`$

### 5. Optimality Objective
The optimal value function $V^*(s)$ and action-value function $Q^*(s, a)$ satisfy the Bellman optimality equations:

$$Q^*(s, a) = \sum_{s'} T(s, a, s')\Big[R(s, a, s') + \gamma V^*(s')\Big]$$

$$V^*(s) = \max_{a \in \mathcal{A}} Q^*(s, a), \qquad \pi^*(s) = \arg\max_{a \in \mathcal{A}} Q^*(s, a)$$

---

## Implemented Algorithms

All core solvers are implemented inside `SpaceX_MDP_Lander.ipynb` using vectorized NumPy/SciPy operations:

1. **Vectorized Q-Value Computation (`compute_q_values`):** Computes the full $(\vert{}\mathcal{S}\vert{}, \vert{}\mathcal{A}\vert{})$ action-value matrix using precomputed transition arrays (`next_state_idx`, `trans_probs`, `trans_rewards`).
2. **Value Iteration (`value_iteration`):** Performs synchronous Bellman updates $`V_{k+1}(s) \leftarrow \max_a Q_k(s, a)`$ until convergence ($`\max_s \vert{}V_{k+1}(s) - V_k(s)\vert{} < \theta`$), tracking Bellman residual history ($\Delta_k$) and policy stability per iteration.
3. **Optimal Policy Extraction (`extract_policy`):** Extracts the deterministic greedy policy via one-step lookahead, setting terminal state actions to zero.
4. **Policy Evaluation (`policy_evaluation_iterative` & `policy_evaluation_linear`):**
   * *Iterative:* Repeatedly applies the Bellman expectation operator until $V^\pi$ converges.
   * *Exact Sparse Linear Solver:* Constructs and solves $(I - \gamma P^\pi)V^\pi = R^\pi$ using `scipy.sparse.linalg.spsolve` via `mdp.get_policy_matrices(policy)`.
5. **Policy Iteration (`policy_iteration`):** Alternates between exact policy evaluation and policy improvement until policy convergence ($`\pi_{i+1} = \pi_i`$).

---

## Experiments & Visualizations

Physical and reward parameters are centralized in the `EnvConfig` class (`lander_env.py`). The notebook evaluates the optimal controller across **6 experimental scenarios**, analyzing sensitivity to:
* Discount factor ($\gamma$) and fuel cost penalty ($\alpha$)
* Altitude-dependent wind scaling (`wind_altitude_scaling`)
* Remaining fuel bonus (`fuel_bonus_beta`)
* Strict zero horizontal velocity touchdown constraints (`strict_horizontal_touchdown`)

Using the `LanderVisualizer` module, the project generates:
* **Spatial Policy Maps:** Heatmaps illustrating optimal thruster decisions across the $(x, y)$ grid.
* **Vertical Braking Curves:** Analysis of optimal deceleration profiles vs. altitude and velocity.
* **Interactive Landing Animations:** Real-time trajectory playback of the booster descending onto OCISLY.

---

## Project Structure

```text
.
├── SpaceX_MDP_Lander.ipynb   # Core MDP algorithms, unit tests, experiments & plots
├── lander_env.py             # Environment dynamics, EnvConfig, and transition builder
├── requirement.txt           # Python dependencies
└── README.md                 # Project documentation
```

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/mobina-hsz/stochastic-rocket-landing-mdp.git](https://github.com/mobina-hsz/stochastic-rocket-landing-mdp.git)
   cd stochastic-rocket-landing-mdp
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Linux / macOS
   source .venv/bin/activate
   # Windows
   .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirement.txt
   ```

4. **Run the notebook:**
   Open `SpaceX_MDP_Lander.ipynb` in Jupyter or VS Code and **select the `.venv` Python interpreter as your notebook kernel** to ensure `numpy`, `scipy`, and `matplotlib` are properly resolved.
