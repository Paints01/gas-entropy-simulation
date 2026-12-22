"""
Gas Entropy Simulation
======================
Physics for Software Engineers – Summary Exercise (Lecture 8)

Simulates N molecules of an ideal gas in a 2-D square container.
Molecules start concentrated in the LEFT QUARTER of the box.
Over time, elastic collisions spread them throughout the container,
illustrating the irreversible growth of thermodynamic entropy.

Usage:
    python simulation.py

Output files:
    snapshots.png   – molecule positions at 5 time-steps
    entropy.png     – entropy S(t) as a function of time
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────────────────────────────────────
# Simulation parameters
# ─────────────────────────────────────────────────────────────────────────────
N            = 120       # number of molecules
L            = 100.0     # container side length (arbitrary units)
R            = 1.2       # molecule radius (used for collision detection)
DT           = 0.15      # time step
N_STEPS      = 150       # total number of time steps  (~22.5 units of sim-time)
GRID_N       = 8         # grid resolution: GRID_N × GRID_N cells for entropy
SPEED        = 6.0       # typical initial speed (Gaussian std-dev)
SEED         = 7

# Steps at which molecule positions are recorded for the snapshot plot
SNAPSHOT_STEPS = [0, 13, 33, 67, 150]  # t = 0, ~2, ~5, ~10, 22.5


# ─────────────────────────────────────────────────────────────────────────────
# Initialisation
# ─────────────────────────────────────────────────────────────────────────────
def initialise(rng: np.random.Generator):
    """
    Place all molecules randomly in the left quarter of the container.
    Velocities are drawn from a Gaussian (Maxwell-Boltzmann-like) distribution
    so that no two molecules move in lock-step – guaranteeing non-trivial
    collisions from the very first step.
    """
    pos = np.empty((N, 2))
    # x: confined to [R, L/4 - R]  (left quarter, away from walls)
    pos[:, 0] = rng.uniform(R, L / 4.0 - R, N)
    # y: full height
    pos[:, 1] = rng.uniform(R, L - R, N)

    # Gaussian velocity components – zero mean, std = SPEED
    vel = rng.normal(0.0, SPEED, (N, 2))
    return pos, vel


# ─────────────────────────────────────────────────────────────────────────────
# Physics
# ─────────────────────────────────────────────────────────────────────────────
def wall_bounce(pos: np.ndarray, vel: np.ndarray) -> None:
    """Reflect molecules elastically off all four container walls (in-place)."""
    for dim in range(2):
        hit_lo = pos[:, dim] < R
        hit_hi = pos[:, dim] > L - R
        vel[hit_lo, dim] = np.abs(vel[hit_lo, dim])
        vel[hit_hi, dim] = -np.abs(vel[hit_hi, dim])
        pos[hit_lo, dim] = R
        pos[hit_hi, dim] = L - R


def molecule_collisions(pos: np.ndarray, vel: np.ndarray) -> None:
    """
    Detect and resolve elastic hard-disk collisions between every pair
    of molecules (in-place).

    Physics: for two equal-mass particles the velocity components along
    the line connecting their centres are exchanged (1-D elastic collision).
    The perpendicular components are unaffected.
    """
    # Vectorised pairwise difference: diff[i, j] = pos[i] - pos[j]
    diff  = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]   # (N, N, 2)
    dist2 = np.einsum('ijk,ijk->ij', diff, diff)             # (N, N)

    diameter2 = (2.0 * R) ** 2
    # Upper-triangle only – avoid double-counting pairs
    colliding = np.triu((dist2 < diameter2) & (dist2 > 1e-14), k=1)
    i_arr, j_arr = np.where(colliding)

    for i, j in zip(i_arr, j_arr):
        d    = diff[i, j]                     # pos[i] - pos[j]
        dist = np.sqrt(dist2[i, j])
        n    = d / dist                       # unit normal (i→j direction)

        dv  = vel[i] - vel[j]
        dot = float(np.dot(dv, n))

        # Only resolve if molecules are approaching (dot < 0 means converging)
        if dot < 0:
            # Exchange the normal-direction velocity components
            vel[i] -= dot * n
            vel[j] += dot * n

        # Separate overlapping molecules so they don't stick
        overlap  = 2.0 * R - dist
        pos[i]  += 0.5 * overlap * n
        pos[j]  -= 0.5 * overlap * n


def advance(pos: np.ndarray, vel: np.ndarray) -> None:
    """Advance simulation by one time step DT (in-place)."""
    pos += vel * DT
    wall_bounce(pos, vel)
    molecule_collisions(pos, vel)


# ─────────────────────────────────────────────────────────────────────────────
# Entropy
# ─────────────────────────────────────────────────────────────────────────────
def compute_entropy(pos: np.ndarray) -> float:
    """
    Boltzmann / Gibbs entropy  S = -k_B Σ p_i ln(p_i),  with k_B = 1.

    The 2-D container is divided into GRID_N × GRID_N equal cells.
    p_i = (number of molecules in cell i) / N.
    Only occupied cells contribute (0·ln0 ≡ 0 by convention).

    Maximum possible value: ln(GRID_N²)  (uniform distribution over all cells).
    """
    cx = np.clip((pos[:, 0] / L * GRID_N).astype(int), 0, GRID_N - 1)
    cy = np.clip((pos[:, 1] / L * GRID_N).astype(int), 0, GRID_N - 1)
    linear_idx = cx * GRID_N + cy

    counts = np.bincount(linear_idx, minlength=GRID_N * GRID_N).astype(float)
    probs  = counts[counts > 0] / N
    return float(-np.sum(probs * np.log(probs)))


# ─────────────────────────────────────────────────────────────────────────────
# Main simulation loop
# ─────────────────────────────────────────────────────────────────────────────
def run_simulation():
    rng = np.random.default_rng(SEED)
    pos, vel = initialise(rng)

    times      = []
    entropies  = []
    snapshots  = {}   # step → position array copy

    for step in range(N_STEPS + 1):
        if step in SNAPSHOT_STEPS:
            snapshots[step] = pos.copy()

        times.append(step * DT)
        entropies.append(compute_entropy(pos))

        if step < N_STEPS:
            advance(pos, vel)

    return np.array(times), np.array(entropies), snapshots


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────
COLORS = {
    'molecule': '#2563EB',
    'wall':     '#1e293b',
    'bg':       '#f8fafc',
    'entropy':  '#dc2626',
    'maxline':  '#64748b',
    'initial':  '#fbbf24',
}

def plot_snapshots(snapshots: dict, filename: str = 'snapshots.png') -> None:
    """Plot molecule positions at each recorded snapshot step."""
    ordered = sorted(snapshots.items())
    n       = len(ordered)

    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 4.0),
                              facecolor='white')
    fig.suptitle('Gas molecules expanding through the container',
                 fontsize=14, fontweight='bold', y=1.02)

    for ax, (step, pos) in zip(axes, ordered):
        t = step * DT
        # Draw container background
        rect = mpatches.FancyBboxPatch(
            (0, 0), L, L,
            boxstyle='square,pad=0',
            linewidth=2, edgecolor=COLORS['wall'],
            facecolor=COLORS['bg'], zorder=0)
        ax.add_patch(rect)

        # Draw initial-region boundary (left quarter)
        init_region = mpatches.Rectangle(
            (0, 0), L / 4, L,
            linewidth=1, edgecolor=COLORS['initial'],
            facecolor=COLORS['initial'], alpha=0.12, zorder=1,
            linestyle='--')
        ax.add_patch(init_region)

        ax.scatter(pos[:, 0], pos[:, 1],
                   s=12, color=COLORS['molecule'],
                   alpha=0.80, linewidths=0, zorder=2)

        ax.set_xlim(-3, L + 3)
        ax.set_ylim(-3, L + 3)
        ax.set_aspect('equal')
        ax.set_title(f't = {t:.1f}', fontsize=11, fontweight='bold')
        ax.set_xlabel('x', fontsize=9)
        ax.set_ylabel('y', fontsize=9)
        ax.tick_params(labelsize=8)

    plt.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print(f'Saved {filename}')
    plt.close(fig)


def plot_entropy(times: np.ndarray, entropies: np.ndarray,
                 filename: str = 'entropy.png') -> None:
    """Plot entropy S(t) versus time, with a reference line for S_max."""
    s_max = np.log(GRID_N ** 2)

    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor='white')

    ax.plot(times, entropies,
            color=COLORS['entropy'], linewidth=1.8,
            label='S(t)  [simulation]')
    ax.axhline(s_max,
               color=COLORS['maxline'], linestyle='--', linewidth=1.2,
               label=f'S_max = ln({GRID_N}²) = {s_max:.3f}')

    # Annotate initial and maximum entropy
    ax.annotate(f'S(0) = {entropies[0]:.2f}',
                xy=(times[0], entropies[0]),
                xytext=(times[-1] * 0.12, entropies[0] - 0.25),
                fontsize=9, color=COLORS['entropy'],
                arrowprops=dict(arrowstyle='->', color=COLORS['entropy'],
                                lw=1))
    ax.annotate(f'S_max = {s_max:.2f}',
                xy=(times[-1] * 0.95, s_max),
                xytext=(times[-1] * 0.60, s_max - 0.35),
                fontsize=9, color=COLORS['maxline'])

    ax.set_xlabel('Time  (arbitrary units)', fontsize=12)
    ax.set_ylabel('Entropy  S  (k_B = 1)', fontsize=12)
    ax.set_title('Entropy of the gas as a function of time', fontsize=13,
                 fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches='tight')
    print(f'Saved {filename}')
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('Running gas entropy simulation …')
    print(f'  N={N} molecules, L={L}, R={R}, dt={DT}, steps={N_STEPS}')
    times, entropies, snapshots = run_simulation()
    print(f'  Initial entropy : {entropies[0]:.3f}')
    print(f'  Final entropy   : {entropies[-1]:.3f}')
    print(f'  S_max (uniform) : {np.log(GRID_N**2):.3f}')
    print('Generating plots …')
    plot_snapshots(snapshots)
    plot_entropy(times, entropies)
    print('Done. Run time well under 10 minutes on any modern machine.')
