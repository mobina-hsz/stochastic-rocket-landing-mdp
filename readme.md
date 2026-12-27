# Stochastic Rocket Landing Control via Markov Decision Processes (MDP)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Vectorized-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-Sparse_Linear_Algebra-8CAAE6?logo=scipy&logoColor=white)
![Course](https://img.shields.io/badge/IUST-Artificial_Intelligence_(Fall_2026)-success)

A vectorized **Dynamic Programming** and **Markov Decision Process (MDP)** flight controller designed to autonomously land an orbital-class booster (modeled after the SpaceX Falcon 9) on an autonomous spaceport drone ship (*Of Course I Still Love You* — OCISLY) under stochastic atmospheric crosswinds.

> **Academic Context:** Developed as part of the **Artificial Intelligence** course at **Iran University of Science and Technology (IUST)**, Fall 2026 (پاییز ۱۴۰۵), instructed by **Dr. Mohammadi**.

---

## Overview

Deterministic, hardcoded landing trajectories fail in the presence of unpredictable lateral wind gusts. This project formulates the powered descent and landing problem as a finite-state, discrete-time **MDP**, computing mathematically optimal policies ($`\pi^*`$) that balance **fuel efficiency** against **crash risk**.

Key highlights of this implementation:
* **Fully Vectorized Operations:** Built with NumPy and SciPy for fast Bellman updates over the full state-action space.
* **Exact & Iterative Solvers:** Implements and benchmarks **Value Iteration** and **Policy Iteration** (using both iterative evaluation and exact sparse linear system solvers).
* **Sensitivity & Trade-off Analysis:** Evaluates optimal policy behavior across 6 physical and reward configurations.
* **Rich Visualizations:** Includes spatial policy heatmaps, vertical braking curves, and interactive landing animations.

---

## MDP Formulation

### 1. State Space ($`\mathcal{S}`$)
Each non-terminal state is represented as a 5-tuple:

```math
s = \langle x, y, v_x, v_y, f \rangle
```

| Variable | Domain | Description |
| :--- | :--- | :--- |
| $`x`$ | $`\{0, 1, \dots, 8\}`$ | Horizontal position on the grid (drone ship deck spans $`x \in \{3, 4, 5\}`$) |
| $`y`$ | $`\{1, 2, \dots, 9\}`$ | Altitude above sea/deck ($`y = 0`$ triggers landing or crash evaluation) |
| $`v_x`$ | $`\{-2, -1, 0, +1, +2\}`$ | Horizontal velocity |
| $`v_y`$ | $`\{-3, -2, -1, 0, +1\}`$ | Vertical velocity (negative values indicate downward descent) |
| $`f`$ | $`\{0, 1, \dots, 8\}`$ | Remaining fuel units |

Additionally, there are three absorbing terminal states with $`V(s_{\text{term}}) = 0`$: `LANDED`, `CRASHED`, and `OUT_OF_BOUNDS`.

### 2. Action Space ($`\mathcal{A}`$)
At each time step, the controller selects one of five thruster actions:

```math
a \in \{\text{COAST},\ \text{MAIN\_LOW},\ \text{MAIN\_HIGH},\ \text{THRUST\_LEFT},\ \text{THRUST\_RIGHT}\}
```

If remaining fuel is insufficient for the chosen action, the system automatically defaults to
