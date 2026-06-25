"""
classical_tsp.py
================
Three classical TSP solvers used as performance baselines:
  1. Brute Force        — optimal, O(n!)
  2. Nearest Neighbour  — greedy heuristic, O(n²)
  3. NN + 2-opt         — local search refinement, O(n³)

All methods work on the same DISTANCE_KM matrix from tsp_qubo.py.
"""

import time
import itertools
import csv
import os
import numpy as np
from tsp_qubo import CITIES, CITY_NAMES, DISTANCE_KM, N, tour_distance


# ── Helper ───────────────────────────────────────────────────────────────────

def _tour_cost(tour: list, D: np.ndarray) -> float:
    """Compute total distance of a closed tour."""
    return sum(D[tour[t]][tour[(t + 1) % len(tour)]] for t in range(len(tour)))


def _tour_str(tour: list) -> str:
    """Format tour as readable city names: BPL → SAG → ... → BPL"""
    names = [CITIES[i] for i in tour]
    return ' → '.join(names) + ' → ' + CITIES[tour[0]]


# ── 1. Brute Force ───────────────────────────────────────────────────────────

def brute_force(D: np.ndarray = None, start: int = 0):
    """
    Enumerate all (N-1)!/2 distinct Hamiltonian cycles starting from `start`.
    Returns (best_tour, best_cost, elapsed_seconds).

    Only feasible for N ≤ 11.  For N=8: 7!/2 = 2520 tours.
    """
    if D is None:
        D = DISTANCE_KM

    other_cities = [i for i in range(N) if i != start]
    best_cost = float('inf')
    best_tour = None

    t0 = time.perf_counter()
    for perm in itertools.permutations(other_cities):
        tour = [start] + list(perm)
        cost = _tour_cost(tour, D)
        if cost < best_cost:
            best_cost = cost
            best_tour = tour[:]
    elapsed = time.perf_counter() - t0

    return best_tour, best_cost, elapsed


# ── 2. Nearest Neighbour ─────────────────────────────────────────────────────

def nearest_neighbour(D: np.ndarray = None, start: int = 0):
    """
    Greedy nearest-neighbour heuristic.
    At each step, move to the closest unvisited city.
    Typically ~20-25% above optimal.
    """
    if D is None:
        D = DISTANCE_KM

    t0 = time.perf_counter()
    unvisited = set(range(N))
    tour = [start]
    unvisited.remove(start)
    current = start

    while unvisited:
        nearest = min(unvisited, key=lambda j: D[current][j])
        tour.append(nearest)
        unvisited.remove(nearest)
        current = nearest

    cost = _tour_cost(tour, D)
    elapsed = time.perf_counter() - t0

    return tour, cost, elapsed


# ── 3. NN + 2-opt ────────────────────────────────────────────────────────────

def two_opt(tour: list, D: np.ndarray = None):
    """
    Improve an existing tour using 2-opt local search.
    Reverse sub-sequences whenever it reduces total cost.
    Typically ~5% above optimal when seeded from NN.
    """
    if D is None:
        D = DISTANCE_KM

    best = tour[:]
    improved = True
    swaps = 0

    while improved:
        improved = False
        for i in range(1, N - 1):
            for k in range(i + 1, N):
                # Reverse the segment between i and k
                candidate = best[:i] + best[i:k + 1][::-1] + best[k + 1:]
                if _tour_cost(candidate, D) < _tour_cost(best, D):
                    best = candidate
                    improved = True
                    swaps += 1

    return best, _tour_cost(best, D), swaps


def nn_two_opt(D: np.ndarray = None, start: int = 0):
    """Run NN then refine with 2-opt. Returns (tour, cost, elapsed, swaps)."""
    if D is None:
        D = DISTANCE_KM

    t0 = time.perf_counter()
    nn_tour, _, _ = nearest_neighbour(D, start)
    refined_tour, refined_cost, swaps = two_opt(nn_tour, D)
    elapsed = time.perf_counter() - t0

    return refined_tour, refined_cost, elapsed, swaps


# ── Run all benchmarks ───────────────────────────────────────────────────────

def run_all_benchmarks(D: np.ndarray = None,
                       save_csv: bool = True,
                       output_dir: str = 'data') -> dict:
    """
    Run Brute Force, Nearest Neighbour, and NN+2-opt.
    Print results table and optionally save to CSV.
    Returns dict with all results.
    """
    if D is None:
        D = DISTANCE_KM

    print("\n" + "=" * 65)
    print("  CLASSICAL BENCHMARKS — MP TSP (8 cities)")
    print("=" * 65)

    # ── Brute Force
    print("\n[1] Brute Force (enumerating 2520 tours)...")
    bf_tour, bf_cost, bf_time = brute_force(D)
    print(f"    Tour   : {_tour_str(bf_tour)}")
    print(f"    Cost   : {bf_cost:.1f} km")
    print(f"    Time   : {bf_time*1000:.2f} ms")

    # ── Nearest Neighbour
    print("\n[2] Nearest Neighbour...")
    nn_tour, nn_cost, nn_time = nearest_neighbour(D)
    nn_ar = nn_cost / bf_cost
    print(f"    Tour   : {_tour_str(nn_tour)}")
    print(f"    Cost   : {nn_cost:.1f} km  (AR = {nn_ar:.3f})")
    print(f"    Time   : {nn_time*1000:.3f} ms")

    # ── NN + 2-opt
    print("\n[3] NN + 2-opt...")
    opt_tour, opt_cost, opt_time, swaps = nn_two_opt(D)
    opt_ar = opt_cost / bf_cost
    print(f"    Tour   : {_tour_str(opt_tour)}")
    print(f"    Cost   : {opt_cost:.1f} km  (AR = {opt_ar:.3f})")
    print(f"    Swaps  : {swaps}")
    print(f"    Time   : {opt_time*1000:.3f} ms")

    print("\n" + "-" * 65)
    print(f"  Optimal (BF)  : {bf_cost:.1f} km  [baseline AR = 1.000]")
    print(f"  NN gap        : {(nn_ar-1)*100:.1f}%  above optimal")
    print(f"  NN+2opt gap   : {(opt_ar-1)*100:.1f}%  above optimal")
    print("-" * 65)

    results = {
        'brute_force': {
            'tour': bf_tour, 'tour_str': _tour_str(bf_tour),
            'cost': bf_cost, 'time_ms': bf_time * 1000, 'ar': 1.0,
        },
        'nearest_neighbour': {
            'tour': nn_tour, 'tour_str': _tour_str(nn_tour),
            'cost': nn_cost, 'time_ms': nn_time * 1000, 'ar': nn_ar,
        },
        'nn_two_opt': {
            'tour': opt_tour, 'tour_str': _tour_str(opt_tour),
            'cost': opt_cost, 'time_ms': opt_time * 1000, 'ar': opt_ar,
            'swaps': swaps,
        },
        'optimal_cost': bf_cost,
    }

    if save_csv:
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, 'classical_results.csv')
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['method', 'tour', 'cost_km',
                             'approximation_ratio', 'time_ms'])
            for method, r in results.items():
                if method == 'optimal_cost':
                    continue
                writer.writerow([
                    method,
                    r['tour_str'],
                    f"{r['cost']:.1f}",
                    f"{r['ar']:.4f}",
                    f"{r['time_ms']:.3f}",
                ])
        print(f"\n[saved] {path}")

    return results


if __name__ == '__main__':
    run_all_benchmarks()