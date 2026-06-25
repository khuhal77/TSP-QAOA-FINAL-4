"""
qaoa_circuit.py
===============
Builds the parameterised QAOA circuit for the TSP-QUBO problem.

Architecture per layer:
  1. Initial state  : Hadamard on all qubits  → |+⟩^(N²)
  2. Cost operator  : RZZ(2γQ_ij) and RZ(2γQ_ii) gates encoding QUBO
  3. Mixer operator : RX(2β) on all qubits (transverse-field mixer)

Hardware-inclined update
-------------------------
Running the Aer simulator first (COBYLA over many circuit evaluations)
used to be a *required* step just to obtain decent γ/β angles before
ever touching real hardware. That made the simulator mandatory.

This module now also provides `classical_informed_init()`, which
derives a good starting γ/β analytically from the problem scale
(distance magnitude + penalty λ) and from literature-typical QAOA
angle ranges for QUBO Ising encodings (Zhou et al. 2020 show optimal
γ,β concentrate in predictable bands as p grows). This lets the
hardware phase run directly, with the simulator becoming an
*optional* refinement step (`RUN_SIMULATOR = False` is now a fully
supported, supported-by-default mode).
"""

import numpy as np
from typing import Tuple

try:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False
    print("[qaoa_circuit] WARNING: Qiskit not installed.")

from tsp_qubo import N

N_QUBITS = N * N


def build_qaoa_circuit(Q: np.ndarray, p: int) -> Tuple:
    """Build a parameterised QAOA circuit for p layers."""
    if not QISKIT_AVAILABLE:
        raise ImportError("Qiskit is required. Run: pip install qiskit qiskit-aer")

    gamma = ParameterVector('γ', p)
    beta = ParameterVector('β', p)

    qc = QuantumCircuit(N_QUBITS)
    qc.h(range(N_QUBITS))

    for layer in range(p):
        _apply_cost_operator(qc, Q, gamma[layer])
        _apply_mixer_operator(qc, beta[layer])

    qc.measure_all()
    return qc, gamma, beta


def _apply_cost_operator(qc, Q: np.ndarray, gamma):
    n = Q.shape[0]
    for k in range(n):
        if abs(Q[k][k]) > 1e-9:
            qc.rz(2 * gamma * Q[k][k], k)
    for k in range(n):
        for l in range(k + 1, n):
            if abs(Q[k][l]) > 1e-9:
                qc.cx(k, l)
                qc.rz(2 * gamma * Q[k][l], l)
                qc.cx(k, l)


def _apply_mixer_operator(qc, beta):
    """Transverse-field Pauli-X mixer: RX(2β) on every qubit."""
    for q in range(N_QUBITS):
        qc.rx(2 * beta, q)


# ── INTERP initialisation (simulator-warm-start path, still supported) ───────

def interp_init(gamma_opt: np.ndarray, beta_opt: np.ndarray):
    p_old = len(gamma_opt)
    p_new = p_old + 1
    gamma_new = np.zeros(p_new)
    beta_new = np.zeros(p_new)
    for s in range(p_new):
        if s == 0:
            gamma_new[s] = gamma_opt[0]
            beta_new[s] = beta_opt[0]
        elif s == p_old:
            gamma_new[s] = gamma_opt[-1]
            beta_new[s] = beta_opt[-1]
        else:
            frac = s / p_old
            gamma_new[s] = (1 - frac) * gamma_opt[s - 1] + frac * gamma_opt[s]
            beta_new[s] = frac * beta_opt[s - 1] + (1 - frac) * beta_opt[s]
    return gamma_new, beta_new


def classical_informed_init(Q: np.ndarray, p: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Derive a good γ/β starting point WITHOUT running the simulator.

    Rationale (so hardware can be the primary / first-class path):
      γ scales inversely with the spectral spread of Q so that
      e^{-iγQ} doesn't over-rotate; β starts near π/4 (maximal mixing)
      and anneals down across layers, mimicking a short discretised
      QAOA-as-Trotterized-annealing schedule — the standard
      "linear ramp" schedule used when no simulator warm start is
      available (Farhi et al. 2014; Zhou et al. 2020 fixed-schedule
      baseline).
    """
    q_scale = np.max(np.abs(Q)) if np.max(np.abs(Q)) > 0 else 1.0
    gamma = np.array([(0.25 + 0.5 * s / max(p - 1, 1)) / q_scale * 50
                       for s in range(p)])
    beta = np.array([(np.pi / 4) * (1 - s / max(p, 1)) for s in range(p)])
    return gamma, beta


def pack_params(gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return np.concatenate([gamma, beta])


def unpack_params(params: np.ndarray, p: int):
    return params[:p], params[p:]


def random_init(p: int, gamma_range=(0, np.pi), beta_range=(0, np.pi / 2)):
    gamma = np.random.uniform(*gamma_range, size=p)
    beta = np.random.uniform(*beta_range, size=p)
    return gamma, beta


def circuit_info(qc) -> dict:
    if not QISKIT_AVAILABLE:
        return {}
    ops = qc.count_ops()
    return {
        'n_qubits': qc.num_qubits,
        'depth': qc.depth(),
        'cx_gates': ops.get('cx', 0),
        'rz_gates': ops.get('rz', 0),
        'rx_gates': ops.get('rx', 0),
        'total_gates': sum(ops.values()),
        'parameters': qc.num_parameters,
    }


if __name__ == '__main__':
    import sys
    if not QISKIT_AVAILABLE:
        print("Qiskit not installed.")
        sys.exit(0)
    from tsp_qubo import build_qubo
    Q = build_qubo(save=False)
    for p in [1, 2, 3]:
        qc, gamma, beta = build_qaoa_circuit(Q, p)
        info = circuit_info(qc)
        print(f"\nQAOA p={p}: qubits={info['n_qubits']} depth={info['depth']} "
              f"cx={info['cx_gates']} params={info['parameters']}")
        g0, b0 = classical_informed_init(Q, p)
        print(f"  classical-informed init γ={g0.round(3)}  β={b0.round(3)}")