"""
tsp_qubo.py
===========
Builds the real MP district road distance matrix and encodes
the TSP as a QUBO (Quadratic Unconstrained Binary Optimization)
problem ready for QAOA.

H_TSP = H_A (row constraint)
      + H_B (column constraint)
      + H_C (distance objective)

NOTE (hardware-inclined update):
  Added `repair_bitstring()` — a greedy projection of an INVALID
  measured bitstring onto the nearest valid permutation matrix /
  tour. This is the single biggest lever for improving *effective*
  feasibility on real hardware, where readout + gate noise means
  the fraction of bitstrings that are already perfect permutation
  matrices is small. Repairing turns "noisy near-misses" into usable
  tours instead of discarding them, which is standard practice in
  QAOA-for-combinatorial-optimization pipelines (Hadfield et al.,
  Egger et al. 2021).
"""

import numpy as np
import pandas as pd
import os

# ── City definitions ────────────────────────────────────────────────────────
         # 4 cities (current active configuration)
CITIES = ['BPL', 'IND', 'UJN', 'GWL']
CITY_NAMES = {
    'BPL': 'Bhopal',
    'IND': 'Indore',
    'UJN': 'Ujjain',
    'GWL': 'Gwalior',
}
N = len(CITIES)  # 4

# ── Real MP road distances (km) ─────────────────────────────────────────────


      # 8 cities
CITIES = ['BPL', 'IND', 'UJN', 'GWL', 'JBP', 'SAG', 'SAT', 'REW']
CITY_NAMES = {
    'BPL': 'Bhopal',
    'IND': 'Indore',
    'UJN': 'Ujjain',
    'GWL': 'Gwalior',
    'JBP': 'Jabalpur',
    'SAG': 'Sagar',
    'SAT': 'Satna',
    'REW': 'Rewa',
}
N = len(CITIES)  # 8

         # 4 cities
# CITIES = ['BPL', 'IND', 'UJN', 'GWL']
# CITY_NAMES = {
#     'BPL': 'Bhopal',
#     'IND': 'Indore',
#     'UJN': 'Ujjain',
#     'GWL': 'Gwalior',
#   }
# N = len(CITIES)  # 4

             # 5 cities
# CITIES = ['BPL', 'IND', 'UJN', 'GWL', 'JBP']
# CITY_NAMES = {
#     'BPL': 'Bhopal',
#     'IND': 'Indore',
#     'UJN': 'Ujjain',
#     'GWL': 'Gwalior',
#     'JBP': 'Jabalpur',
# }
# N = len(CITIES)  # 5

# ── Real MP road distances (km) ─────────────────────────────────────────────
# Symmetric matrix: D[i][j] == D[j][i]
        # 8*8 
DISTANCE_KM = np.array([
    #BPL  IND  UJN  GWL  JBP  SAG  SAT  REW
    [  0, 189, 183, 423, 312, 178, 445, 499],  # BPL
    [189,   0,  56, 540, 490, 341, 615, 663],  # IND
    [183,  56,   0, 505, 468, 325, 596, 640],  # UJN
    [423, 540, 505,   0, 500, 370, 290, 330],  # GWL
    [312, 490, 468, 500,   0, 170, 178, 220],  # JBP
    [178, 341, 325, 370, 170,   0, 300, 356],  # SAG
    [445, 615, 596, 290, 178, 300,   0,  90],  # SAT
    [499, 663, 640, 330, 220, 356,  90,   0],  # REW
], dtype=float)

# DISTANCE_KM = np.array([
#     #BPL  IND  UJN  GWL
#     [  0, 189, 183, 423],  # BPL
#     [189,   0,  56, 540],  # IND
#     [183,  56,   0, 505],  # UJN
#     [423, 540, 505,   0],  # GWL
# ], dtype=float)

# LAMBDA must exceed the maximum possible tour length.
LAMBDA = 6000.0


def build_distance_matrix(save_csv=True, output_dir='data') -> np.ndarray:
    """Return the N×N symmetric distance matrix and optionally save as CSV."""
    assert DISTANCE_KM.shape == (N, N), "Distance matrix must be N×N"
    assert np.allclose(DISTANCE_KM, DISTANCE_KM.T), "Matrix must be symmetric"

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)
        df = pd.DataFrame(DISTANCE_KM, index=CITIES, columns=CITIES)
        df.to_csv(os.path.join(output_dir, 'distance_matrix_mp.csv'))
        print(f"[tsp_qubo] Distance matrix saved → {output_dir}/distance_matrix_mp.csv")

    return DISTANCE_KM


def _var_index(city: int, position: int) -> int:
    """Flatten 2-D (city, position) index to 1-D qubit index."""
    return city * N + position


def build_qubo(D: np.ndarray = None,
               lam: float = LAMBDA,
               save: bool = True,
               output_dir: str = 'data') -> np.ndarray:
    """Build the (N²×N²) QUBO matrix Q for the TSP. E = x^T Q x."""
    if D is None:
        D = DISTANCE_KM

    n_vars = N * N
    Q = np.zeros((n_vars, n_vars))

    # H_A: row constraint (each city visited exactly once)
    for i in range(N):
        for t in range(N):
            k = _var_index(i, t)
            Q[k][k] -= lam
            for s in range(t + 1, N):
                l = _var_index(i, s)
                Q[k][l] += 2 * lam

    # H_B: column constraint (one city per time slot)
    for t in range(N):
        for i in range(N):
            k = _var_index(i, t)
            Q[k][k] -= lam
            for j in range(i + 1, N):
                l = _var_index(j, t)
                Q[k][l] += 2 * lam

    # H_C: distance objective
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            for t in range(N):
                k = _var_index(i, t)
                l = _var_index(j, (t + 1) % N)
                if k <= l:
                    Q[k][l] += D[i][j]
                else:
                    Q[l][k] += D[i][j]

    if save:
        os.makedirs(output_dir, exist_ok=True)
        np.save(os.path.join(output_dir, 'qubo_matrix_Q.npy'), Q)
        print(f"[tsp_qubo] QUBO matrix saved → {output_dir}/qubo_matrix_Q.npy  shape={Q.shape}")

    return Q


def qubo_energy(Q: np.ndarray, bitstring: np.ndarray) -> float:
    """Compute E = x^T Q x for a given binary vector x."""
    x = bitstring.astype(float)
    return float(x @ Q @ x)


def decode_bitstring(bits: np.ndarray) -> list:
    """
    Convert a length-N² bitstring to a tour (list of city indices).
    Returns None if the bitstring is not a valid permutation matrix.
    """
    matrix = bits.reshape(N, N)
    row_sums = matrix.sum(axis=1)
    col_sums = matrix.sum(axis=0)
    if not (np.all(row_sums == 1) and np.all(col_sums == 1)):
        return None
    tour = [int(np.argmax(matrix[i])) for i in range(N)]
    return tour


def repair_bitstring(bits: np.ndarray) -> list:
    """
    Greedily project a possibly-INVALID measured bitstring onto the
    nearest valid permutation matrix (a legal tour), using a
    Hungarian-style greedy assignment on the "vote strength" x[i][t].

    This is the key feasibility-boosting step for hardware data:
    instead of discarding ~95% of noisy shots as 'invalid', we repair
    them into legal tours and let the distance objective separate
    good repairs from bad ones. Returns a tour (list of city indices),
    always valid, never None.
    """
    matrix = bits.reshape(N, N).astype(float)
    assigned_city = [-1] * N      # assigned_city[t] = city at position t
    used_cities = set()
    used_positions = set()

    # Rank all (city, position) cells by their bit value, ties broken by
    # original row/col marginal strength so "confident" votes win first.
    cells = [(matrix[i, t], i, t) for i in range(N) for t in range(N)]
    cells.sort(key=lambda c: -c[0])

    for val, i, t in cells:
        if i in used_cities or t in used_positions:
            continue
        assigned_city[t] = i
        used_cities.add(i)
        used_positions.add(t)
        if len(used_cities) == N:
            break

    # Fill any remaining (degenerate / all-zero rows) slots arbitrarily
    remaining_cities = [c for c in range(N) if c not in used_cities]
    for t in range(N):
        if assigned_city[t] == -1:
            assigned_city[t] = remaining_cities.pop()

    return assigned_city


def tour_distance(tour: list, D: np.ndarray = None) -> float:
    """Sum road distances along the tour (Hamiltonian cycle)."""
    if D is None:
        D = DISTANCE_KM
    total = 0.0
    for t in range(N):
        total += D[tour[t]][tour[(t + 1) % N]]
    return total


def verify_qubo(Q: np.ndarray):
    """Sanity-check: a valid permutation matrix should give energy = H_C only."""
    identity = np.eye(N, dtype=int).flatten()
    e_identity = qubo_energy(Q, identity)
    hc_identity = tour_distance(list(range(N)))
    print(f"[verify] Identity tour energy from Q = {e_identity:.1f}")
    print(f"[verify] H_C computed directly        = {hc_identity:.1f}")
    print(f"[verify] H_A + H_B should be 0        → diff = {e_identity - hc_identity:.1f}")


if __name__ == '__main__':
    print("=" * 55)
    print("  TSP QUBO — Madhya Pradesh Distribution Network")
    print("=" * 55)
    D = build_distance_matrix()
    Q = build_qubo(D)
    verify_qubo(Q)
    print(f"\nQ matrix shape   : {Q.shape}")
    print(f"Non-zero entries : {np.count_nonzero(Q)}")
    print(f"Lambda (penalty) : {LAMBDA}")