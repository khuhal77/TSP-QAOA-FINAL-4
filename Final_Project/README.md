# Quantum TSP — Madhya Pradesh Distribution Network
### QAOA-based solution benchmarked against classical methods on IBM Quantum

---

## Project Overview

A Travelling Salesman Problem across **8 Madhya Pradesh district headquarters**
(Bhopal, Indore, Ujjain, Gwalior, Jabalpur, Sagar, Satna, Rewa) solved using:

- **QAOA** (Quantum Approximate Optimisation Algorithm) — p=1,2,3 layers
- Benchmarked against Brute Force, Nearest Neighbour, and NN+2-opt
- Runs on **IBM Brisbane** (127-qubit Eagle r3) with ZNE + M3 noise mitigation

---

## Repository Structure

```
quantum_tsp_mp/
│
├── tsp_qubo.py          Phase 1 — Distance matrix + QUBO encoder
├── classical_tsp.py     Phase 1 — Brute force, NN, 2-opt solvers
├── qaoa_circuit.py      Phase 2 — QAOA circuit builder + INTERP init
├── run_simulator.py     Phase 2 — Aer simulator + COBYLA loop
├── run_hardware.py      Phase 3 — IBM Quantum job submission
├── noise_mitigation.py  Phase 4 — ZNE gate folding + M3 correction
├── benchmark.py         Phase 5 — All 8 figures + summary CSV
├── main.py              Master pipeline (runs all phases)
│
├── requirements.txt
├── README.md
│
├── data/                Generated output files (CSV, NPY)
├── figures/             8 publication-quality PNG figures
└── logs/                Job IDs, transpile info
```

---

## Setup Guide

### Step 1 — Python environment

Create an isolated environment (strongly recommended):

```bash
# Using conda (recommended for quantum packages)
conda create -n quantum_tsp python=3.10
conda activate quantum_tsp

# OR using venv
python3.10 -m venv .venv
source .venv/bin/activate     # Linux / macOS
.venv\Scripts\activate        # Windows
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

Full install takes 3–7 minutes depending on connection speed.
Verify with:

```bash
python -c "import qiskit; print(qiskit.__version__)"
python -c "from qiskit_aer import AerSimulator; print('Aer OK')"
```

### Step 3 — IBM Quantum account (for hardware only)

1. Create a free account at **https://quantum.ibm.com**
2. Copy your API token from the dashboard
3. Set it as an environment variable:

```bash
# Linux / macOS — add to ~/.bashrc or ~/.zshrc
export IBMQ_TOKEN="your_token_here"

# Windows PowerShell
$env:IBMQ_TOKEN = "your_token_here"

# Or pass directly in code:
python main.py --hardware --ibmq-token "your_token_here"
```

First-time authentication saves credentials to `~/.qiskit/qiskit-ibm.json`.

---

## Running the Project

### Option A — Full pipeline (no hardware)

```bash
python main.py
```

Runs Phase 1 (QUBO + classical) → Phase 2 (simulator, p=1,2,3) → Phase 5 (figures).
Expected runtime: **15–40 minutes** depending on machine.

### Option B — Full pipeline including hardware

```bash
python main.py --hardware
```

Adds Phase 3 (IBM job submission) and Phase 4 (M3 + ZNE).
Hardware queue time varies: typically 5–120 minutes.

### Option C — Run specific phases

```bash
python main.py --phase 1     # QUBO + classical only
python main.py --phase 2     # Simulator only (needs Phase 1 data)
python main.py --phase 5     # Regenerate figures from saved CSVs
```

### Option D — Regenerate figures from existing data

```bash
python main.py --figures-only
```

### Option E — Custom QAOA depth

```bash
python main.py --p-max 2     # Only run p=1 and p=2
```

---

## Running Individual Modules

Each Python file can be run independently:

```bash
# Build QUBO and verify
python tsp_qubo.py

# Run classical benchmarks
python classical_tsp.py

# Inspect circuit structure for p=1,2,3
python qaoa_circuit.py

# Generate all figures from saved data
python benchmark.py
```

---

## Expected Outputs

### data/ directory

| File | Description |
|---|---|
| `distance_matrix_mp.csv` | 8×8 real MP road distances |
| `qubo_matrix_Q.npy` | 64×64 QUBO matrix |
| `classical_results.csv` | BF, NN, NN+2opt results |
| `qaoa_convergence_p{1,2,3}.csv` | COBYLA iteration logs |
| `qaoa_shots_sim_p{1,2,3}.csv` | 8192 shots + decoded tours |
| `qaoa_shots_hw_p3_raw.csv` | 1024 hardware shots (raw) |
| `qaoa_shots_hw_p3_m3.csv` | M3-corrected shots |
| `zne_scaling_data.csv` | ZNE scale factors + energies |
| `hardware_calibration.csv` | T1, T2, readout errors |
| `benchmark_summary.csv` | All methods × all metrics |
| `cache.json` | Optimal cost + params (inter-phase) |
| `sim_results.json` | Optimal γ,β per layer |

### figures/ directory

| Figure | Content |
|---|---|
| `fig1_convergence_p123.png` | COBYLA convergence curves |
| `fig2_bitstring_hist_p3.png` | Top-20 bitstrings, valid=green |
| `fig3_tour_map.png` | MP map with optimal + QAOA tours |
| `fig4_feasibility.png` | Feasibility rate vs depth p |
| `fig5_ar_comparison.png` | Approximation ratio all methods |
| `fig6_noise_heatmap.png` | 64-qubit readout error matrix |
| `fig7_sim_vs_hw_p3.png` | Simulator vs hardware distribution |
| `fig8_zne_extrapolation.png` | Richardson extrapolation curve |

---

## Key Parameters

| Parameter | Value | Location |
|---|---|---|
| Cities (n) | 8 | `tsp_qubo.py` |
| Qubits (n²) | 64 | `tsp_qubo.py` |
| Penalty λ | 6000 | `tsp_qubo.py: LAMBDA` |
| QAOA depths | p = 1, 2, 3 | `main.py: --p-max` |
| Optimiser | COBYLA | `run_simulator.py` |
| Max COBYLA iters | 300 | `run_simulator.py: maxiter` |
| Simulator shots | 8192 | `run_simulator.py: SHOTS_FINAL` |
| Hardware shots | 1024 | `run_hardware.py: SHOTS_HW` |
| ZNE scale factors | [1, 2, 3] | `noise_mitigation.py` |
| Hardware backend | ibm_brisbane | `run_hardware.py: TARGET_BACKEND` |

---

## Success Criteria

| Metric | Target |
|---|---|
| Feasibility rate (simulator) | > 50% at p=3 |
| Feasibility rate (hardware) | > 25% at p=3 |
| Approximation ratio at p=3 | ≤ 1.10 |
| Optimality gap at p=3 | < 10% |
| Constraint violation rate | < 50% at p=3 |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'qiskit_aer'`**
```bash
pip install qiskit-aer
```

**`qiskit_ibm_runtime.exceptions.IBMNotAuthorizedError`**
- Check your token at https://quantum.ibm.com
- Re-run `setup_ibm_account(token='...', save=True)`

**`OutOfMemoryError` during statevector simulation**
- 64-qubit statevector requires ~128 GB RAM
- Switch to shot-based Aer: change `method='statevector'` to `method='qasm_simulator'`
- Reduce to n=5 cities (25 qubits) for local testing

**IBM job stuck in queue**
- Run `retrieve_saved_job(job_id, p=3)` to get results later
- Job IDs are saved to `logs/job_id.txt`

---

## References

1. Farhi, E., Goldstone, J., & Gutmann, S. (2014). *A Quantum Approximate Optimization Algorithm*. arXiv:1411.4028
2. Lucas, A. (2014). *Ising formulations of many NP problems*. Frontiers in Physics.
3. Zhou, L., et al. (2020). *Quantum Approximate Optimization Algorithm: Performance, Mechanism, and Implementation on Near-Term Devices*. Physical Review X.
4. Nation, P., et al. (2021). *Scalable Mitigation of Measurement Errors on Quantum Computers*. PRX Quantum.

---

## Quick Reference Card

```
PHASE 1  python tsp_qubo.py          Build 64×64 QUBO matrix
         python classical_tsp.py     Get brute-force optimal tour

PHASE 2  python run_simulator.py     QAOA p=1,2,3 on Aer (no IBM account needed)

PHASE 3  export IBMQ_TOKEN='...'
         python run_hardware.py      Submit p=3 to ibm_brisbane

PHASE 4  python noise_mitigation.py  ZNE + M3 on hardware results

PHASE 5  python benchmark.py         All 8 figures + CSV summary

ALL-IN-ONE:
         python main.py              Phases 1+2+5
         python main.py --hardware   All phases including IBM hardware
```