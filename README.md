# Cost-Minimizing Lot-Sizing and Perishable Inventory Management under Refrigeration and Shelf-Life Constraints (Bunny's Burgers MILP)

**Author:** Iván Alexis Chávez Ramírez  
**Course:** Técnicas de Optimización (`026-DSI5042-1`)  
**Institution:** Universidad de las Américas Puebla (UDLAP)  
*Date:** December 4, 2026  

# Cost-Minimizing Lot-Sizing and Perishable Inventory Management under Refrigeration and Shelf-Life Constraints

This repository contains the complete computational package, mathematical verification scripts, and reproducible experimental benchmarks accompanying the research study **"Cost-Minimizing Lot-Sizing and Perishable Inventory Management under Refrigeration and Shelf-Life Constraints: A Mixed-Integer Linear Programming Study"** (*Universidad de las Américas Puebla*, December 2026).

## Overview

The model optimizes daily procurement quantities ($x_{i,t}$), end-of-day refrigerated inventory ($y_{i,t}$), spoilage allowances ($w_{i,t}$), and binary supplier trip schedules ($z_{j,t} \in \{0,1\}$) for **Bunny's Burgers** over a $T = 180$-day planning horizon across $|I| = 17$ ingredients and $|J| = 3$ supplier routes: Wholesale ($W$), Drinks ($D$), and Vegetables ($V$).

The repository reproduces:
1. **Three-Tier Post-Solve Verification (Table 1):** Independent primal feasibility audit across all $9,360$ constraints, fixed-schedule LP strong duality verification, and global Branch-and-Cut dual bounds ($1,500\text{ s}$ convergence run).
2. **Methodological & Structural Benchmark (Table 3):** Comparison of daily Just-in-Time (JIT), periodic-review $(R=7)$ FIFO heuristics, the $9,720$-variable aggregate rolling-window MILP (`presolve=True` vs. `presolve=False`), and an $82,652$-variable exact age-indexed FIFO MILP.
3. **Multi-Scenario Sensitivity Analysis (Table 4 & Figure 1):** Controlled one-factor-at-a-time perturbations across fuel prices ($K_W$), refrigeration capacity ($V$), and tenth-day peak demand amplitude ($S_0$–$S_4$).

---

## Software Environment & Installation

All experiments were executed on a **Windows 11 workstation (Intel/AMD x86\_64 architecture, 16 GB RAM)** using **Python 3.11** and the open-source **HiGHS** MILP solver via `scipy.optimize.milp`.

### 1. Clone the Repository
```bash
git clone https://github.com/IvanAlexis1220/BunnysBurgers-Optimization.git
cd BunnysBurguers-Optimization
```

### 2. Install Dependencies
Create a virtual environment (optional) and install the exact library versions:
```bash
pip install numpy==1.26.4 scipy==1.18.1 matplotlib==3.8.4
```
*(Or via `pip install -r requirements.txt`)*

---

## Data Provenance & Parameter Generation Rules

No external `.csv` or `.xlsx` files are required; the complete $17$-ingredient, $3$-supplier parameter matrix is self-contained inside the `DATA` array in each script:

* **Observed Operational Inputs:** Ingredient unit procurement prices ($c_i$, MXN), unit refrigerated volumes ($v_i$, L; $0.00\text{ L}$ for ambient items), shelf-life limits ($S_i \in [7, 180]$ days), retail fuel price ($\$23.60\text{ MXN/L}$ at $0.09\text{ L/km} = \$2.124\text{ MXN/km}$), and round-trip Wholesale distance ($10.8\text{ km} \Rightarrow K_W = \$22.94\text{ MXN/trip}$; commute routes $K_D = K_V = \$0.00\text{ MXN}$).
* **Calibrated Engineering Estimates:** Daily holding costs ($h_i$, combining a $\$30.00\text{ MXN/day}$ refrigeration electricity allocation proportional to $v_i$ and a $0.1\%$ daily capital rate), salvage-adjusted spoilage penalties ($p_i$), and initial stock levels ($y_{i,0}$).
* **Synthetic Demand Generation Rule:** Daily demand $d_{i,t}$ follows a deterministic $10$-day cyclic pattern: nine consecutive normal days ($d_i^{\text{norm}}$) followed by a peak demand spike ($d_i^{\text{peak}}$) on every tenth day ($t \in \{10, 20, \dots, 180\}$, i.e., `t % 10 == 0`).

---

## Solver Configuration & Reproducibility Protocol

* **Solver Engine:** HiGHS (Branch-and-Cut with Dual Simplex node relaxations).
* **Tolerances:** Relative MIP optimality gap tolerance `mip_rel_gap = 1e-6`, primal feasibility tolerance `1e-7`, and integrality tolerance `1e-6`.
* **Time Limits:** `1500.0 s` for the nominal baseline convergence and strong-duality certification script; `120.0 s` per instance for all multi-model and multi-scenario benchmarks.
* **Determinism:** All scenarios and heuristics are strictly deterministic; no stochastic random seeds are required.

---

## Execution Instructions

Run the scripts from the root directory in the following order:

### 1. Nominal Baseline & Three-Tier Mathematical Verification (Table 1)
```bash
python src/bunnys_baseline_verification.py
```
* **Runtime:** ~25 minutes (`time_limit = 1500 s`).
* **Outputs:** `resultados_resumen.json`, `vector_decision_x.csv`, `inventario_y.csv`, and `viajes_z.csv`. Certifies primal feasibility ($\le 1.25 \times 10^{-10}$), fixed-$z$ LP strong duality ($1.0 \times 10^{-9}$ difference), and the $\$201,168.92\text{ MXN}$ ($21$-trip) incumbent within $0.0191\%$ of the global dual lower bound ($\$201,130.41\text{ MXN}$).

### 2. Methodological & Exact Age-Indexed FIFO Benchmark (Table 3)
```bash
python src/Bunnysparte2.py
```
* **Runtime:** ~6 minutes (three MILP runs at `120.0 s` each + two instant FIFO heuristics).
* **Outputs:** `resultados_parte2_comparacion.json`. Reproduces the comparison between Daily JIT ($\$204,230.17\text{ MXN}$), Periodic Review $R=7$ ($\$201,467.33\text{ MXN}$), Aggregate MILP (`presolve=True`: $\$201,190.66\text{ MXN}$; `presolve=False`: $\$201,173.50\text{ MXN}$), and the $82,652$-variable Exact Age-Indexed FIFO MILP ($\$201,370.68\text{ MXN}$).

### 3. Multi-Scenario Sensitivity & Figure Generation (Table 4 & Figure 1)
```bash
python src/bunnysparte3.py
```
* **Runtime:** ~10 minutes (five scenarios $S_0$–$S_4$ at `120.0 s` each).
* **Outputs:** `resultados_parte3_escenarios.json` and `figura_parte3_escenarios.png` (300 DPI dual-panel comparison chart).

---

## Declaration on the Use of Artificial Intelligence

In accordance with academic integrity guidelines, **Gemini 3.1** was used solely as a supporting tool during the preparation of this project for grammatical proofreading, improving clarity and flow in the manuscript, minor code syntax debugging, and conceptual verification of Branch-and-Cut duality properties. All mathematical formulations, modeling assumptions, solver configurations, numerical verifications, and interpretations of results were independently designed, executed, and validated by the author.