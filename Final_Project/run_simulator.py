
"""
run_simulator.py
================
OPTIONAL refinement step. Runs QAOA on the Qiskit Aer shot simulator
to polish gamma/beta before sending them to hardware.

Hardware-inclined change: this module is no longer required for the
pipeline to produce results. `qaoa_circuit.classical_informed_init()`
supplies usable angles directly. Call `run_simulator_all_layers()`
only if you want a (slower, classically-free) refinement pass.
"""

import os
import csv
import time
import numpy as np
from scipy.optimize import minimize

try:
    from qiskit_aer import AerSimulator
    AER_AVAILABLE = True
except ImportError:
    AER_AVAILABLE = False
    print("[run_simulator] WARNING: qiskit-aer not installed (this is fine — "
          "simulator refinement is optional).")

from tsp_qubo import build_qubo, decode_bitstring, repair_bitstring, tour_distance, N, CITIES
from qaoa_circuit import (
    build_qaoa_circuit, pack_params, unpack_params,
    classical_informed_init, interp_init, circuit_info
)

SHOTS_OPT = 1024
SHOTS_FINAL = 8192
OUTPUT_DIR = 'data'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def expected_energy_from_counts(counts: dict, Q: np.ndarray) -> float:
    total = sum(counts.values())
    energy = 0.0
    for bitstring, count in counts.items():
        bits = np.array([int(b) for b in reversed(bitstring)], dtype=float)
        e = float(bits @ Q @ bits)
        energy += (count / total) * e
    return energy


def evaluate_circuit(qc_template, param_dict: dict, backend, shots: int) -> dict:
    bound_qc = qc_template.assign_parameters(param_dict)
    job = backend.run(bound_qc, shots=shots)
    return job.result().get_counts()


def run_cobyla(Q, p, init_gamma, init_beta, backend, maxiter=150,
               output_dir=OUTPUT_DIR):
    qc, gamma_params, beta_params = build_qaoa_circuit(Q, p)
    iteration_log = []
    iter_count = [0]

    def cost_fn(flat_params):
        gamma, beta = unpack_params(flat_params, p)
        param_dict = dict(zip(gamma_params, gamma))
        param_dict.update(dict(zip(beta_params, beta)))
        counts = evaluate_circuit(qc, param_dict, backend, SHOTS_OPT)
        energy = expected_energy_from_counts(counts, Q)
        iter_count[0] += 1
        iteration_log.append({'iteration': iter_count[0], 'energy': energy,
                               'gamma': gamma.tolist(), 'beta': beta.tolist()})
        return energy

    x0 = pack_params(init_gamma, init_beta)
    print(f"\n  [optional refinement] COBYLA p={p} ({maxiter} iters max)...")
    t0 = time.perf_counter()
    result = minimize(cost_fn, x0, method='COBYLA',
                      options={'maxiter': maxiter, 'rhobeg': 0.5})
    elapsed = time.perf_counter() - t0
    opt_gamma, opt_beta = unpack_params(result.x, p)
    print(f"  Done in {elapsed:.1f}s  |  final <H> = {result.fun:.2f}")

    conv_path = os.path.join(output_dir, f'qaoa_convergence_p{p}.csv')
    with open(conv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['iteration', 'energy', 'gamma', 'beta'])
        writer.writeheader()
        writer.writerows(iteration_log)

    return {'p': p, 'opt_gamma': opt_gamma, 'opt_beta': opt_beta,
            'final_energy': result.fun, 'n_iters': iter_count[0],
            'elapsed_s': elapsed, 'conv_log': iteration_log}


def sample_optimal_circuit(Q, p, opt_gamma, opt_beta, backend, shots=SHOTS_FINAL,
                            optimal_cost=None, output_dir=OUTPUT_DIR):
    qc, gamma_params, beta_params = build_qaoa_circuit(Q, p)
    param_dict = dict(zip(gamma_params, opt_gamma))
    param_dict.update(dict(zip(beta_params, opt_beta)))
    counts = evaluate_circuit(qc, param_dict, backend, shots)
    total = sum(counts.values())

    rows, valid_count = [], 0
    best_cost, best_tour = float('inf'), None
    for bitstring, count in sorted(counts.items(), key=lambda x: -x[1]):
        bits = np.array([int(b) for b in reversed(bitstring)], dtype=float)
        tour = decode_bitstring(bits.astype(int))
        is_valid = tour is not None
        cost = tour_distance(tour) if is_valid else None
        if is_valid:
            valid_count += 1
            if cost < best_cost:
                best_cost, best_tour = cost, tour
        rows.append({'bitstring': bitstring, 'count': count,
                     'probability': f"{count/total:.5f}", 'valid': is_valid,
                     'cost_km': f"{cost:.1f}" if cost else '',
                     'tour': (' → '.join(CITIES[i] for i in tour) + ' → ' + CITIES[tour[0]]) if is_valid else 'INVALID'})

    feasibility_rate = valid_count / total * 100
    ar = (best_cost / optimal_cost) if optimal_cost and best_cost < float('inf') else None

    shot_path = os.path.join(output_dir, f'qaoa_shots_sim_p{p}.csv')
    with open(shot_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['bitstring', 'count', 'probability', 'valid', 'cost_km', 'tour'])
        writer.writeheader()
        writer.writerows(rows)

    return {'p': p, 'counts': counts, 'valid_count': valid_count,
            'feasibility_rate': feasibility_rate, 'best_tour': best_tour,
            'best_cost': best_cost, 'approximation_ratio': ar}


def run_simulator_all_layers(p_max=2, optimal_cost=None, output_dir=OUTPUT_DIR):
    """OPTIONAL. Returns list of result dicts, used only to seed hardware params."""
    if not AER_AVAILABLE:
        print("[run_simulator] Aer not available — skipping optional refinement.")
        return None

    print("\n[OPTIONAL] QAOA simulator refinement pass (Aer)")
    backend = AerSimulator(method='automatic')
    Q = build_qubo(save=False)

    all_results = []
    prev_gamma = prev_beta = None
    for p in range(1, p_max + 1):
        if p == 1:
            gamma0, beta0 = classical_informed_init(Q, p)
        else:
            gamma0, beta0 = interp_init(prev_gamma, prev_beta)
        cobyla_result = run_cobyla(Q, p, gamma0, beta0, backend, output_dir=output_dir)
        opt_gamma, opt_beta = cobyla_result['opt_gamma'], cobyla_result['opt_beta']
        sample_result = sample_optimal_circuit(Q, p, opt_gamma, opt_beta, backend,
                                                optimal_cost=optimal_cost, output_dir=output_dir)
        all_results.append({**cobyla_result, **sample_result})
        prev_gamma, prev_beta = opt_gamma, opt_beta

    return all_results


if __name__ == '__main__':
    from classical_tsp import run_all_benchmarks
    classical = run_all_benchmarks(save_csv=True)
    results = run_simulator_all_layers(p_max=2, optimal_cost=classical['optimal_cost'])