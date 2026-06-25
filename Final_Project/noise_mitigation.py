
"""
noise_mitigation.py
====================
Supplementary noise mitigation for IBM hardware runs:
  1. ZNE  - Zero-Noise Extrapolation via gate folding
  2. M3   - Measurement Error Mitigation (mthree)

These are now OPTIONAL extras layered on top of run_hardware.py's
built-in bitstring repair (which already guarantees a usable tour
from every shot). Use these when you want tighter energy estimates
or correctly-calibrated counts before repairing/decoding, but the
pipeline produces full results without them.
"""

import os
import numpy as np
import csv

try:
    import mthree
    M3_AVAILABLE = True
except ImportError:
    M3_AVAILABLE = False
    print("[noise_mitigation] mthree not found (optional). Install: pip install mthree")

try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    AER_AVAILABLE = True
except ImportError:
    AER_AVAILABLE = False

from tsp_qubo import decode_bitstring, repair_bitstring, tour_distance, CITIES, N

OUTPUT_DIR = 'data'
N_QUBITS = N * N


def fold_gates(qc, scale_factor):
    n_folds = (scale_factor - 1) // 2
    folded = qc.copy_empty_like()
    non_foldable = {"measure", "barrier", "reset", "delay", "snapshot"}
    for instruction in qc.data:
        op = instruction.operation
        qargs, cargs = instruction.qubits, instruction.clbits
        if op.name in non_foldable:
            folded.append(op, qargs, cargs)
            continue
        folded.append(op, qargs, cargs)
        for _ in range(n_folds):
            inv = op.inverse()
            folded.append(inv, qargs, cargs)
            folded.append(op, qargs, cargs)
    return folded


def run_zne(qc_bound, backend, Q, scale_factors=None, shots=1024, output_dir=OUTPUT_DIR):
    if scale_factors is None:
        scale_factors = [1, 2, 3]
    from run_simulator import expected_energy_from_counts

    energies = []
    print("\n[ZNE] Running gate folding at scales:", scale_factors)
    for scale in scale_factors:
        folded = fold_gates(qc_bound, scale)
        job = backend.run(folded, shots=shots)
        counts = job.result().get_counts()
        energy = expected_energy_from_counts(counts, Q)
        energies.append(energy)
        print(f"  scale={scale}  <H> = {energy:.2f}")

    coeffs = np.polyfit(scale_factors, energies, deg=len(scale_factors) - 1)
    zne_energy = np.polyval(coeffs, 0)
    print(f"\n[ZNE] Extrapolated zero-noise <H> = {zne_energy:.2f}")

    result = {'scale_factors': scale_factors, 'energies': energies,
              'zne_energy': zne_energy, 'poly_coeffs': coeffs.tolist()}

    path = os.path.join(output_dir, 'zne_scaling_data.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['scale_factor', 'energy'])
        for s, e in zip(scale_factors, energies):
            writer.writerow([s, f"{e:.4f}"])
        writer.writerow(['zne_extrapolated', f"{zne_energy:.4f}"])
    print(f"[saved] {path}")
    return result


def calibrate_m3(backend, qubit_list):
    if not M3_AVAILABLE:
        raise ImportError("mthree required: pip install mthree")
    print(f"\n[M3] Calibrating for {len(qubit_list)} qubits...")
    mit = mthree.M3Mitigation(backend)
    mit.cals_from_system(qubit_list)
    print("[M3] Calibration complete.")
    return mit


def apply_m3(counts_raw, mit, qubit_list, Q, p, optimal_cost=None, output_dir=OUTPUT_DIR):
    if not M3_AVAILABLE:
        raise ImportError("mthree required: pip install mthree")

    print("\n[M3] Applying measurement error correction...")
    quasi = mit.apply_correction(counts_raw, qubit_list)
    corrected_counts = quasi.nearest_probability_distribution()

    total_raw = sum(counts_raw.values())
    corrected_int = {bs: max(0, round(prob * total_raw)) for bs, prob in corrected_counts.items()}

    from run_simulator import expected_energy_from_counts
    total = sum(corrected_int.values()) or 1
    valid_count, best_cost, best_tour = 0, float('inf'), None
    rows = []
    for bitstring, count in sorted(corrected_int.items(), key=lambda x: -x[1]):
        if count == 0:
            continue
        bits = np.array([int(b) for b in reversed(bitstring)], dtype=float)
        tour = repair_bitstring(bits.astype(int))   # always repaired now
        cost = tour_distance(tour)
        if cost < best_cost:
            best_cost, best_tour = cost, tour
        valid_count += count
        rows.append({'bitstring': bitstring, 'count': count,
                     'probability': f"{count/total:.5f}", 'valid': True,
                     'cost_km': f"{cost:.1f}",
                     'tour': ' -> '.join(CITIES[i] for i in tour) + ' -> ' + CITIES[tour[0]]})

    feasibility = valid_count / total * 100
    ar = best_cost / optimal_cost if optimal_cost and best_cost < float('inf') else None
    energy_corrected = expected_energy_from_counts(corrected_int, Q)

    print(f"[M3] Repaired feasibility : {feasibility:.1f}%")
    print(f"[M3] Corrected <H>        : {energy_corrected:.2f}")
    if best_tour:
        print(f"[M3] Best tour cost       : {best_cost:.1f} km")
        if ar:
            print(f"[M3] Approx ratio         : {ar:.4f}")

    path = os.path.join(output_dir, f'qaoa_shots_hw_p{p}_m3.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['bitstring', 'count', 'probability',
                                               'valid', 'cost_km', 'tour'])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[saved] {path}")

    return {'corrected_counts': corrected_int, 'feasibility_rate': feasibility,
            'best_tour': best_tour, 'best_cost': best_cost,
            'approximation_ratio': ar, 'energy_corrected': energy_corrected}


def build_noise_model_from_backend(backend):
    if not AER_AVAILABLE:
        raise ImportError("qiskit-aer required for noise models.")
    from qiskit_aer.noise import NoiseModel
    noise_model = NoiseModel.from_backend(backend)
    print(f"[noise_model] Built from {backend.name}")
    return noise_model


def run_noisy_simulation(qc_bound, noise_model, Q, shots=1024):
    if not AER_AVAILABLE:
        raise ImportError("qiskit-aer required.")
    backend = AerSimulator(noise_model=noise_model)
    job = backend.run(qc_bound, shots=shots)
    return job.result().get_counts()


if __name__ == '__main__':
    print("noise_mitigation.py - optional ZNE / M3 utilities (repair-based feasibility is built into run_hardware.py).")
    print("M3 available:", M3_AVAILABLE)
    print("Aer available:", AER_AVAILABLE)