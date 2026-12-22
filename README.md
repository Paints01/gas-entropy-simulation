# Gas Entropy Simulation

A molecular-dynamics simulation of an ideal gas expanding through a 2D container, built for the **Physics for Software Engineers** summary exercise at JCE (Lecture 8: entropy). The submitted version scored **92**, with full marks (20/20) for code quality and output products.

120 molecules start concentrated in the left quarter of a square box. Through elastic collisions they spread throughout the container, and the entropy of the gas rises toward its theoretical maximum — a direct numerical demonstration of the Second Law of Thermodynamics.

![Gas molecules expanding through the container](assets/snapshots.svg)

![Entropy of the gas as a function of time](assets/entropy.svg)

## Results

| Quantity | Value |
|---|---|
| Initial entropy S(0) | 2.71 |
| Theoretical maximum S_max = ln(8²) | 4.159 |
| Time to reach 90% of S_max | t ≈ 6.8 |
| Time to reach 95% of S_max | t ≈ 9.2 |
| Equilibrium entropy (t ≥ 15) | 3.92 ± 0.05 |

The equilibrium value sits slightly below S_max and fluctuates around its mean. That is expected physics, not a defect: with only 120 molecules, the distribution over 64 cells is never perfectly uniform, so the entropy fluctuates below the theoretical ceiling instead of resting exactly on it.

> **Note on the time window:** the originally submitted version ran to t = 75. Grader feedback pointed out that the entropy reaches near-maximum relatively early, so most of that plot was a flat plateau. This version tightens the window to t = 22.5 and spaces the snapshots (t = 0, 2, 5, 10, 22.5) so the rise to equilibrium — the actual phenomenon — fills the graphs, with just enough plateau to show the entropy stays there.

## The physics

Entropy is computed with the Gibbs formula from the lecture:

```
S = -k_B · Σ p_i · ln(p_i)        (k_B = 1)
```

The container is divided into an 8×8 grid of cells. If `n_i` molecules are in cell `i`, then `p_i = n_i / N`. When all molecules are crammed into the left quarter, only about 16 of the 64 cells are occupied and there are relatively few ways to arrange the system, so entropy is low. As the gas spreads uniformly, the number of possible arrangements grows enormously and entropy approaches `ln(64) ≈ 4.159`.

Entropy only goes up because there are astronomically more spread-out configurations than bunched-up ones. The gas does not "want" to spread — a random walk through configuration space simply almost never returns to the tiny fraction of states where everything is concentrated in one corner.

## Design decisions

| Question | Choice | Why |
|---|---|---|
| Molecule representation | Hard disks, radius R = 1.2 | Collision detection reduces to a distance check (`dist < 2R`), simple and vectorisable |
| Time | Fixed step, DT = 0.15 | Simple loop; a molecule moves ~0.9 units/step vs. diameter 2.4, so no tunnelling |
| Motion between collisions | Ballistic (`pos += vel · DT`) | Ideal gas: no external forces, energy conserved between collisions |
| Collision detection | Overlap-based, vectorised pairwise distances | Robust and fast with NumPy; exact trajectory intersection is overkill here |
| Wall behaviour | Elastic (specular) reflection | Conserves kinetic energy exactly; entropy grows from spreading, not energy input |
| Entropy calculation | Cell-based Gibbs entropy, 8×8 grid | Matches the lecture definition; S_max = ln(64) is known analytically |
| Initial conditions | Left quarter, Gaussian velocities (σ = 6) | Maxwell-Boltzmann-like speeds guarantee non-trivial, heterogeneous collisions |
| Output | Two separate figures | Snapshots need square axes; the entropy plot is wide — each gets the right aspect ratio |

Collision resolution exchanges the velocity components along the line connecting the two centres (equal-mass elastic collision), leaving perpendicular components untouched, so both momentum and kinetic energy are conserved.

## How to run

```bash
pip install -r requirements.txt
python3 simulation.py
```

This regenerates `snapshots.png` and `entropy.png` in the current directory and prints the initial/final entropy to the terminal. Runtime is a few seconds.

## Parameters

Defined at the top of `simulation.py`: `N = 120` molecules, container side `L = 100`, radius `R = 1.2`, time step `DT = 0.15`, `150` steps, entropy grid `8×8`, Gaussian speed σ = 6, fixed seed for reproducibility.

## Known limitations

- Initial positions are random without an overlap check; a rare initial overlap is resolved by the collision separator in the first steps and does not affect the entropy curve.
- The entropy value depends on grid resolution: coarser grids saturate faster, finer grids need more molecules for statistical reliability. 8×8 with 120 molecules gives ~1.9 molecules per cell at equilibrium, a reasonable balance.
- Fixed-step integration can miss collisions if DT is made much larger; the chosen DT keeps per-step movement well below the molecular diameter.
