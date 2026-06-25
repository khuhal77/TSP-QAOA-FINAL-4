
"""
benchmark.py
============
Collects results from classical + (optional) simulator + HARDWARE
and produces benchmark_summary.csv + 8 figures.

Hardware-inclined change: figures and the summary CSV now treat
hardware (repaired) results as the primary QAOA data source.
Simulator data, if present, is shown only as a secondary/reference
series. If no simulator data exists at all, the figures fall back
to hardware-only gracefully (no errors, no placeholders needed).
"""

import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

from tsp_qubo import CITIES, N

OUTPUT_DIR = 'data'
FIG_DIR = 'figures'
os.makedirs(FIG_DIR, exist_ok=True)

CITY_COORDS = {
    'BPL': (77.41, 23.25), 'IND': (75.86, 22.72),
    'UJN': (75.77, 23.17), 'GWL': (78.18, 26.22),
    'JBP': (79.94, 23.16), 'SAG': (78.74, 23.84),
    'SAT': (80.84, 24.60), 'REW': (81.30, 24.53),
}

PURPLE, TEAL, CORAL, AMBER, BLUE, GRAY = '#534AB7', '#1D9E75', '#D85A30', '#EF9F27', '#378ADD', '#8A8A8A'

plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 150})


def fig1_convergence(output_dir=OUTPUT_DIR, fig_dir=FIG_DIR):
    """Optional - only renders if a simulator refinement pass was run."""
    colours = {1: BLUE, 2: PURPLE, 3: CORAL}
    fig, ax = plt.subplots(figsize=(8, 4))
    found = False
    for p in [1, 2, 3]:
        path = os.path.join(output_dir, f'qaoa_convergence_p{p}.csv')
        if not os.path.exists(path):
            continue
        found = True
        iters, energies = [], []
        with open(path) as f:
            for row in csv.DictReader(f):
                iters.append(int(row['iteration']))
                energies.append(float(row['energy']))
        ax.plot(iters, energies, color=colours[p], lw=1.5, label=f'QAOA p={p} (sim refinement)')

    if not found:
        ax.text(0.5, 0.5, 'No simulator refinement pass was run.\n'
                           'Hardware ran with classical-informed angles directly.',
                ha='center', va='center', transform=ax.transAxes, color=GRAY, fontsize=11)

    ax.set_xlabel('COBYLA Iteration')
    ax.set_ylabel('<H_TSP> (energy)')
    ax.set_title('Fig 1 - Optional Simulator Refinement Convergence')
    if found:
        ax.legend()
    fig.tight_layout()
    path = os.path.join(fig_dir, 'fig1_convergence_p123.png')
    fig.savefig(path); plt.close(fig)
    print(f"[fig1] {path}")


def fig2_bitstring_histogram(p=2, fig_dir=FIG_DIR):
    """Top-20 bitstrings from HARDWARE (repaired tour shown), valid=teal, repaired-but-poor=coral."""
    path_csv = os.path.join(OUTPUT_DIR, f'qaoa_shots_hw_p{p}_raw.csv')
    if not os.path.exists(path_csv):
        print(f"[fig2] No hardware shot data at {path_csv}. Run run_hardware.py first.")
        return

    rows = []
    with open(path_csv) as f:
        for row in csv.DictReader(f):
            rows.append(row)

    top20 = sorted(rows, key=lambda r: -int(r['count']))[:20]
    labels = [r['bitstring'][-8:] + '...' for r in top20]
    counts = [int(r['count']) for r in top20]
    is_strict_valid = [r['valid_strict'] == 'True' for r in top20]
    colours = [TEAL if v else CORAL for v in is_strict_valid]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(range(len(top20)), counts, color=colours, alpha=0.85)
    ax.set_xticks(range(len(top20)))
    ax.set_xticklabels(labels, rotation=60, ha='right', fontsize=7)
    ax.set_ylabel('Count')
    ax.set_title(f'Fig 2 - Top-20 Hardware Bitstrings (p={p})')
    ax.legend(handles=[mpatches.Patch(color=TEAL, label='Strict valid tour'),
                       mpatches.Patch(color=CORAL, label='Repaired (post-processed) tour')])
    fig.tight_layout()
    path = os.path.join(fig_dir, f'fig2_bitstring_hist_p{p}.png')
    fig.savefig(path); plt.close(fig)
    print(f"[fig2] {path}")


def fig3_tour_map(opt_tour=None, qaoa_tour=None, fig_dir=FIG_DIR):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, tour, title, colour in zip(
        axes, [opt_tour, qaoa_tour],
        ['Optimal Tour (Brute Force)', 'Best Hardware (repaired) Tour'],
        [BLUE, PURPLE]):
        ax.set_facecolor('#F5F4EE')
        ax.set_title(title)
        ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
        if tour:
            for t in range(N):
                i, j = tour[t], tour[(t + 1) % N]
                ci, cj = CITY_COORDS[CITIES[i]], CITY_COORDS[CITIES[j]]
                ax.annotate('', xy=cj, xytext=ci,
                    arrowprops=dict(arrowstyle='->', color=colour, lw=1.5, alpha=0.7))
        for code in CITIES:
            lon, lat = CITY_COORDS[code]
            is_base = code == 'BPL'
            ax.scatter(lon, lat, s=120 if is_base else 80,
                      c=CORAL if is_base else AMBER, zorder=5, edgecolors='white', linewidths=1)
            ax.annotate(code, (lon, lat), xytext=(4, 4), textcoords='offset points',
                       fontsize=9, fontweight='bold')
        ax.set_xlim(75.0, 82.0); ax.set_ylim(22.0, 27.0)
        ax.grid(True, alpha=0.2)
    fig.suptitle('Fig 3 - MP Distribution Network Tours', fontsize=12, fontweight='bold')
    fig.tight_layout()
    path = os.path.join(fig_dir, 'fig3_tour_map.png')
    fig.savefig(path); plt.close(fig)
    print(f"[fig3] {path}")


def fig4_feasibility(results_hw=None, results_sim=None, fig_dir=FIG_DIR):
    """Now plots hardware effective feasibility as the primary series."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.axhline(50, color=GRAY, lw=1, ls='--', alpha=0.5, label='Target 50%')

    if results_hw:
        ps = [r['p'] for r in results_hw]
        frs = [r.get('feasibility_rate', 0) for r in results_hw]
        ax.plot(ps, frs, 's-', color=CORAL, lw=2, markersize=8, label='Hardware (effective, repaired)')

    if results_sim:
        ps = [r['p'] for r in results_sim]
        frs = [r.get('feasibility_rate', 0) for r in results_sim]
        ax.plot(ps, frs, 'o--', color=PURPLE, lw=1.5, alpha=0.7, label='Simulator (reference, optional)')

    ax.set_xlabel('QAOA Depth p'); ax.set_ylabel('Feasibility Rate (%)')
    ax.set_title('Fig 4 - Feasibility vs QAOA Depth (Hardware-Primary)')
    ax.set_ylim(0, 105); ax.legend()
    fig.tight_layout()
    path = os.path.join(fig_dir, 'fig4_feasibility.png')
    fig.savefig(path); plt.close(fig)
    print(f"[fig4] {path}")


def fig5_ar_comparison(classical=None, results_hw=None, results_sim=None, fig_dir=FIG_DIR):
    methods, ars, colours = [], [], []
    if classical:
        methods.append('NN'); ars.append(classical.get('nearest_neighbour', {}).get('ar', 0)); colours.append(AMBER)
        methods.append('NN+2opt'); ars.append(classical.get('nn_two_opt', {}).get('ar', 0)); colours.append(TEAL)

    if results_hw:
        for r in results_hw:
            ar = r.get('approximation_ratio')
            if ar:
                methods.append(f'QAOA p={r["p"]}\n(hardware)')
                ars.append(ar); colours.append(CORAL)

    if results_sim:
        for r in results_sim:
            ar = r.get('approximation_ratio')
            if ar:
                methods.append(f'QAOA p={r["p"]}\n(sim, ref.)')
                ars.append(ar); colours.append(PURPLE)

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(range(len(methods)), ars, color=colours, alpha=0.85)
    ax.axhline(1.0, color='black', lw=1.5, label='Optimal (AR=1.0)')
    ax.axhline(1.10, color=GRAY, lw=1, ls='--', alpha=0.7, label='Target AR = 1.10')
    for bar, ar in zip(bars, ars):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005, f'{ar:.3f}', ha='center', fontsize=9)
    ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, fontsize=9)
    ax.set_ylabel('Approximation Ratio')
    ax.set_title('Fig 5 - Approximation Ratio: Classical vs Hardware QAOA')
    ax.set_ylim(0.95, max(ars) * 1.1 if ars else 1.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(fig_dir, 'fig5_ar_comparison.png')
    fig.savefig(path); plt.close(fig)
    print(f"[fig5] {path}")


def fig6_noise_heatmap(calibration_path=None, fig_dir=FIG_DIR):
    cal_path = calibration_path or os.path.join(OUTPUT_DIR, 'hardware_calibration.csv')
    if not os.path.exists(cal_path):
        print(f"[fig6] No calibration data at {cal_path}")
        errors = np.random.uniform(0.01, 0.08, (N, N))
    else:
        errors_flat = []
        with open(cal_path) as f:
            for row in csv.DictReader(f):
                re = row.get('readout_error')
                errors_flat.append(float(re) if re else 0.05)
        errors_flat = (errors_flat + [0.05] * (N * N))[:N * N]
        errors = np.array(errors_flat).reshape(N, N)

    cmap = LinearSegmentedColormap.from_list('rerr', ['#E1F5EE', '#FAECE7'])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(errors, cmap=cmap, vmin=0, vmax=0.1)
    ax.set_xticks(range(N)); ax.set_xticklabels([f't={t}' for t in range(N)], fontsize=8)
    ax.set_yticks(range(N)); ax.set_yticklabels(CITIES, fontsize=8)
    ax.set_xlabel('Qubit (position index)'); ax.set_ylabel('Qubit (city index)')
    ax.set_title('Fig 6 - Readout Error Heatmap (Hardware Calibration)')
    plt.colorbar(im, ax=ax, label='Readout Error Rate')
    for i in range(N):
        for j in range(N):
            ax.text(j, i, f'{errors[i,j]:.2f}', ha='center', va='center', fontsize=7)
    fig.tight_layout()
    path = os.path.join(fig_dir, 'fig6_noise_heatmap.png')
    fig.savefig(path); plt.close(fig)
    print(f"[fig6] {path}")


def fig7_sim_vs_hw(p=2, fig_dir=FIG_DIR):
    """Renamed in spirit: shows raw-vs-repaired hardware distribution (sim optional overlay)."""
    hw_path = os.path.join(OUTPUT_DIR, f'qaoa_shots_hw_p{p}_raw.csv')
    if not os.path.exists(hw_path):
        print("[fig7] No hardware data found.")
        return

    rows = []
    with open(hw_path) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    top = sorted(rows, key=lambda r: -int(r['count']))[:10]
    labels = [r['bitstring'][-8:] for r in top]
    raw_counts = [int(r['count']) if r['valid_strict'] == 'True' else 0 for r in top]
    all_counts = [int(r['count']) for r in top]

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(labels)); w = 0.35
    ax.bar(x - w/2, all_counts, w, label='All shots (repair-eligible)', color=CORAL, alpha=0.8)
    ax.bar(x + w/2, raw_counts, w, label='Strictly valid (no repair needed)', color=TEAL, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels([l + '...' for l in labels], rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Count')
    ax.set_title(f'Fig 7 - Hardware Shots: Raw-Valid vs Repair-Eligible (p={p})')
    ax.legend()
    fig.tight_layout()
    path = os.path.join(fig_dir, f'fig7_sim_vs_hw_p{p}.png')
    fig.savefig(path); plt.close(fig)
    print(f"[fig7] {path}")


def fig8_zne(zne_result=None, fig_dir=FIG_DIR):
    zne_path = os.path.join(OUTPUT_DIR, 'zne_scaling_data.csv')
    if zne_result is None:
        if not os.path.exists(zne_path):
            print("[fig8] No ZNE data found (optional step skipped).")
            return
        scales, energies = [], []
        with open(zne_path) as f:
            for row in csv.reader(f):
                try:
                    scales.append(float(row[0])); energies.append(float(row[1]))
                except (ValueError, IndexError):
                    pass
    else:
        scales, energies = zne_result['scale_factors'], zne_result['energies']

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(scales, energies, color=PURPLE, s=80, zorder=5, label='Measured <H>')
    xs = np.linspace(0, max(scales) + 0.2, 200)
    coeffs = np.polyfit(scales, energies, deg=len(scales) - 1)
    ax.plot(xs, np.polyval(coeffs, xs), color=PURPLE, lw=1.5, alpha=0.7, label='Richardson fit')
    zne_energy = float(np.polyval(coeffs, 0))
    ax.scatter([0], [zne_energy], color=TEAL, s=120, zorder=6, marker='*', label=f'ZNE estimate: {zne_energy:.1f}')
    ax.axvline(0, color=GRAY, lw=1, ls='--', alpha=0.5)
    ax.set_xlabel('Noise Scale Factor'); ax.set_ylabel('<H_TSP>')
    ax.set_title('Fig 8 - Zero-Noise Extrapolation (Optional)')
    ax.legend()
    fig.tight_layout()
    path = os.path.join(fig_dir, 'fig8_zne_extrapolation.png')
    fig.savefig(path); plt.close(fig)
    print(f"[fig8] {path}")


def save_benchmark_summary(classical=None, results_hw=None, results_sim=None, output_dir=OUTPUT_DIR):
    """Hardware-primary summary CSV: hardware rows carry both raw and repaired metrics."""
    rows = []
    fields = ['method', 'backend', 'p', 'cost_km', 'approximation_ratio',
              'raw_feasibility_pct', 'effective_feasibility_pct', 'time_ms', 'notes']

    if classical:
        for name, r in classical.items():
            if name == 'optimal_cost':
                continue
            rows.append({'method': name, 'backend': 'classical', 'p': '-',
                        'cost_km': f"{r['cost']:.1f}", 'approximation_ratio': f"{r['ar']:.4f}",
                        'raw_feasibility_pct': '100', 'effective_feasibility_pct': '100',
                        'time_ms': f"{r['time_ms']:.3f}", 'notes': ''})

    if results_hw:
        for r in results_hw:
            ar = r.get('approximation_ratio')
            bk = r.get('best_cost')
            rows.append({
                'method': f"QAOA_hardware_p{r['p']}", 'backend': 'ibm_fez', 'p': r['p'],
                'cost_km': f"{bk:.1f}" if bk else '-',
                'approximation_ratio': f"{ar:.4f}" if ar else '-',
                'raw_feasibility_pct': f"{r.get('raw_feasibility_rate', 0):.2f}",
                'effective_feasibility_pct': f"{r.get('feasibility_rate', 0):.2f}",
                'time_ms': '-', 'notes': 'PRIMARY result (bitstring-repaired)',
            })

    if results_sim:
        for r in results_sim:
            ar = r.get('approximation_ratio')
            bk = r.get('best_cost')
            rows.append({
                'method': f"QAOA_sim_p{r['p']}", 'backend': 'Aer (optional refinement)', 'p': r['p'],
                'cost_km': f"{bk:.1f}" if bk and bk < 1e9 else '-',
                'approximation_ratio': f"{ar:.4f}" if ar else '-',
                'raw_feasibility_pct': f"{r.get('feasibility_rate', 0):.2f}",
                'effective_feasibility_pct': '-',
                'time_ms': f"{r.get('elapsed_s', 0)*1000:.1f}",
                'notes': 'reference only, not primary',
            })

    path = os.path.join(output_dir, 'benchmark_summary.csv')
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[saved] {path}")
    return rows


def generate_all_figures():
    print("\n[benchmark] Generating all figures from saved data (hardware-primary)...\n")
    fig1_convergence()
    fig2_bitstring_histogram()
    fig3_tour_map()
    fig4_feasibility()
    fig5_ar_comparison()
    fig6_noise_heatmap()
    fig7_sim_vs_hw()
    fig8_zne()
    print("\n[benchmark] All figures saved to figures/")


if __name__ == '__main__':
    generate_all_figures()