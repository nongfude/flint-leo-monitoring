# Flint: Simulation Code and Results

This repository contains the simulation code and experiment results for the paper:

> **Flint: A Lightweight Monitoring Method for LEO Mega-Constellation Networks Based on Flow Label and In-Band Network Telemetry**

## Repository Structure

```
├── flint_sim.py          # Core simulator (Walker-Delta topology, Flint + baselines)
├── topology.py           # Constellation topology modeling
├── run_experiments.py    # Main entry point — reproduces all paper experiments
├── e_ctrl_disconnect.py  # Ground-link disconnection resilience experiment
├── e_pareto.py           # Pareto sensitivity sweep (IOAM/PINT parameter space)
├── e_scale_ext.py        # Extended scaling experiment (N=3200)
├── make_figures.py       # Generate all paper figures from results/
├── results/              # Pre-computed experiment outputs (JSON)
│   ├── e_main.json           # Main comparison (Table I & II)
│   ├── e_scale.json          # Scaling study (Table III)
│   ├── e_abl.json            # Component ablation (Table IV)
│   ├── e_load.json           # Load sensitivity (Table V)
│   ├── e_ctrl_disconnect.json# Ground-link resilience (Table VI)
│   ├── e_pareto.json         # Pareto sweep (Fig. 8)
│   ├── e_scale_ext.json      # N=3200 extended scaling
│   └── summary.txt           # Human-readable results summary
```

## Requirements

```
Python >= 3.9
numpy
scipy
matplotlib
```

Install dependencies:

```bash
pip install numpy scipy matplotlib
```

## Reproducing All Experiments

To reproduce all experiments from scratch (takes ~30–60 minutes depending on hardware):

```bash
python run_experiments.py
```

This will overwrite the JSON files in `results/` with freshly computed results.

To reproduce individual experiments:

```bash
python e_ctrl_disconnect.py   # Ground-link disconnection scenario
python e_pareto.py            # Pareto sensitivity sweep
python e_scale_ext.py         # N=3200 scaling point
```

## Regenerating Figures

After running experiments (or using the pre-computed results):

```bash
python make_figures.py
```

Output figures are written to `figures/`.

## Simulation Overview

The simulator models a Walker-Delta LEO constellation with the following default configuration:

| Parameter | Value |
|-----------|-------|
| Satellites | 128 (8 planes × 16) |
| Altitude | 550 km |
| Inclination | 53° |
| ISL topology | 4-ISL grid |
| Ground stations | 6 |
| Monitored flows | 90 concurrent |
| Flint sampling period | 100 ms |
| Random seeds (main) | 30 |

Three anomaly classes are injected: node **congestion**, link **degradation**, and route **oscillation**.

Five methods are compared: **Flint**, **IOAM**, **PINT**, **Active probing**, and **SNMP**.

## Pre-computed Results

The `results/` directory contains pre-computed JSON outputs matching all tables and figures in the paper. Reviewers can inspect these directly without re-running the simulation.

Key results summary (`results/summary.txt`):

- Flint F1 = 0.960 [0.949, 0.971] at 0.027% overhead (N=128, 30 seeds)
- Flint F1 stable across N ∈ {128, 512, 1584, 3200} at 0.026–0.027% overhead
- Flint retains 94.6% F1 during 60-second ground-link outage vs. 6.8% for SNMP
