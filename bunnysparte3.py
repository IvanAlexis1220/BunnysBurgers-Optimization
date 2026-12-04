import json
import time
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds


# 1. DATOS BASE 
# (nombre, c, h, p, v, S, y0, d_normal, d_pico, proveedor)
DATA = [
    ("Pan de Hamburguesa",      9.00, 0.013,  10.00, 0.30,  10, 30.0, 5.00, 15.0, "W"),
    ("Carne de Res",           14.04, 0.015,  16.00, 0.10,  60, 80.0, 5.00, 15.0, "W"),
    ("Queso",                 140.23, 0.187, 145.83, 3.50,  14,  2.4, 0.15, 0.65, "W"),
    ("Champinones",           120.00, 0.133, 123.00, 0.00, 120,  1.0, 0.01, 0.15, "V"),
    ("Lechuga",                25.00, 0.052,  26.00, 0.00,   7,  1.0, 0.10, 0.30, "V"),
    ("Jitomate",               30.00, 0.050,  31.00, 0.00,   7,  1.0, 0.40, 0.70, "V"),
    ("Mayonesa/Mostaza/Catsup",100.00,0.100, 110.00, 0.00, 180,  3.0, 0.10, 0.30, "W"),
    ("Papas a la francesa",    48.75, 0.062,  52.75, 1.00, 180, 13.6, 2.00,  6.5, "W"),
    ("Cebolla",                10.00, 0.017,  11.00, 0.00,  20,  1.0, 0.20, 0.60, "V"),
    ("Dedos de queso",        200.00, 0.220, 203.00, 1.50, 180,  2.0, 0.50,  2.5, "W"),
    ("Salchicha",             150.00, 0.163, 153.00, 1.00, 180,  1.0, 0.25,  0.75, "W"),
    ("Pan de Hot Dog",          8.00, 0.011,   9.00, 0.20,  10, 15.0, 3.00,  9.0, "W"),
    ("Aguacate",               20.00, 0.024,  21.00, 0.00,   7,  3.0, 1.00,  3.0, "V"),
    ("Refrescos",              12.00, 0.017,  15.00, 0.40, 180, 60.0, 6.00, 18.0, "D"),
    ("Cerveza",                20.00, 0.025,  26.00, 0.40, 180, 90.0, 8.00, 30.0, "D"),
    ("Alitas",                160.00, 0.180, 164.00, 1.50, 180,  4.0, 1.50,  4.5, "W"),
    ("Aceite para freir",      50.00, 0.050,   0.00, 0.00, 180, 20.0, 0.30,  1.2, "W"),
]

SUPPLIERS = ["W", "D", "V"]
T = 180
names = [r[0] for r in DATA]
c = np.array([r[1] for r in DATA])
h = np.array([r[2] for r in DATA])
pen = np.array([r[3] for r in DATA])
vol = np.array([r[4] for r in DATA])
S = np.array([r[5] for r in DATA], dtype=int)
y0 = np.array([r[6] for r in DATA])
sup = [SUPPLIERS.index(r[9]) for r in DATA]
nI, nJ = len(DATA), len(SUPPLIERS)


def build_demand(peak_mult=1.0):
    d = np.zeros((nI, T))
    for t in range(1, T + 1):
        for i, r in enumerate(DATA):
            d[i, t - 1] = (r[8] * peak_mult) if t % 10 == 0 else r[7]
    return d



# 2. SOLVER PARAMETRIZADO DEL MODELO PRINCIPAL (MILP AGREGADO, presolve=False)
# ==============================================================================
def run_milp_scenario(K_w=22.94, V_cap=2250.0, peak_mult=1.0, time_limit=120.0):
    K = {"W": K_w, "D": 0.0, "V": 0.0}
    d = build_demand(peak_mult)

    M = np.zeros((nI, T))
    for i in range(nI):
        M[i] = np.cumsum(d[i][::-1])[::-1]
        if vol[i] > 0:
            M[i] = np.minimum(M[i], V_cap / vol[i] + d[i])

    N = nI * T
    def X(i, t): return i * T + (t - 1)
    def Y(i, t): return N + i * T + (t - 1)
    def W(i, t): return 2 * N + i * T + (t - 1)
    def Z(j, t): return 3 * N + j * T + (t - 1)
    nvar = 3 * N + nJ * T

    cost = np.zeros(nvar)
    for i in range(nI):
        for t in range(1, T + 1):
            cost[X(i, t)] = c[i]
            cost[Y(i, t)] = h[i]
            cost[W(i, t)] = pen[i]
    for j, s in enumerate(SUPPLIERS):
        for t in range(1, T + 1):
            cost[Z(j, t)] = K[s]

    er, ec, ev, eb = [], [], [], []
    r = 0
    for i in range(nI):
        for t in range(1, T + 1):
            er += [r, r, r]
            ec += [Y(i, t), X(i, t), W(i, t)]
            ev += [1.0, -1.0, 1.0]
            if t == 1:
                eb.append(y0[i] - d[i, 0])
            else:
                er.append(r); ec.append(Y(i, t - 1)); ev.append(-1.0)
                eb.append(-d[i, t - 1])
            r += 1
    A_eq = sp.csr_matrix((ev, (er, ec)), shape=(r, nvar))
    b_eq = np.array(eb)

    ur, uc, uv, ub = [], [], [], []
    r = 0
    for t in range(1, T + 1):
        for i in range(nI):
            if vol[i] > 0:
                ur.append(r); uc.append(Y(i, t)); uv.append(vol[i])
        ub.append(V_cap); r += 1

    for i in range(nI):
        for t in range(1, T + 1):
            ur.append(r); uc.append(Y(i, t)); uv.append(1.0)
            for k in range(max(1, t - S[i] + 1), t + 1):
                ur.append(r); uc.append(X(i, k)); uv.append(-1.0)
            ub.append(y0[i] if t <= S[i] else 0.0); r += 1

    for i in range(nI):
        for t in range(1, T + 1):
            ur += [r, r]
            uc += [X(i, t), Z(sup[i], t)]
            uv += [1.0, -M[i, t - 1]]
            ub.append(0.0); r += 1

    A_ub = sp.csr_matrix((uv, (ur, uc)), shape=(r, nvar))
    b_ub = np.array(ub)

    lb = np.zeros(nvar)
    ubd = np.full(nvar, np.inf)
    ubd[3 * N:] = 1.0
    integrality = np.zeros(nvar)
    integrality[3 * N:] = 1

    cons = [LinearConstraint(A_eq, b_eq, b_eq), LinearConstraint(A_ub, -np.inf, b_ub)]
    t0 = time.time()
    res = milp(
        cost,
        constraints=cons,
        integrality=integrality,
        bounds=Bounds(lb, ubd),
        options={"disp": False, "time_limit": time_limit, "mip_rel_gap": 1e-6, "presolve": False},
    )
    elapsed = time.time() - t0

    xs = res.x[:N].reshape(nI, T)
    ys = res.x[N:2 * N].reshape(nI, T)
    ws = res.x[2 * N:3 * N].reshape(nI, T)
    zs = np.round(res.x[3 * N:].reshape(nJ, T))

    x_chk = res.x.copy()
    x_chk[3 * N:] = zs.ravel()
    max_viol = max(
        float(np.abs(A_eq @ x_chk - b_eq).max()),
        float(max(0.0, (A_ub @ x_chk - b_ub).max())),
    )

    cap_series = vol @ ys
    max_cap_used = float(np.max(cap_series))
    days_cap_active = int(np.sum(cap_series >= V_cap - 1e-3))

    return {
        "costo_total_MXN": round(float(res.fun), 2),
        "compra_MXN": round(float((c[:, None] * xs).sum()), 2),
        "mantenimiento_MXN": round(float((h[:, None] * ys).sum()), 2),
        "merma_MXN": round(float((pen[:, None] * ws).sum()), 2),
        "transporte_MXN": round(float(sum(K[s] * zs[j].sum() for j, s in enumerate(SUPPLIERS))), 2),
        "viajes_W": int(zs[0].sum()),
        "merma_unidades": round(float(ws.sum()), 4),
        "uso_max_refri_L": round(max_cap_used, 2),
        "dias_refri_activa": days_cap_active,
        "cota_dual_MXN": round(float(getattr(res, "mip_dual_bound", np.nan)), 2),
        "gap_relativo_%": round(float(getattr(res, "mip_gap", np.nan)) * 100, 4),
        "max_violacion_primal": max_viol,
        "tiempo_s": round(elapsed, 2),
    }



# 3. SIMULADOR DE POLÍTICAS BASE (JIT Y PERIÓDICA R=7) POR ESCENARIO
# ==============================================================================
def run_heuristics_scenario(K_w=22.94, V_cap=2250.0, peak_mult=1.0):
    K = {"W": K_w, "D": 0.0, "V": 0.0}
    d = build_demand(peak_mult)
    out = {}

    for mode, R in [("JIT", 1), ("Periodic_R7", 7)]:
        xs = np.zeros((nI, T))
        ys = np.zeros((nI, T))
        ws = np.zeros((nI, T))
        zs = np.zeros((nJ, T))

        for i in range(nI):
            batches = [y0[i]]
            for t in range(1, T + 1):
                buy = 0.0
                if mode == "JIT":
                    buy = max(0.0, d[i, t - 1] - sum(batches))
                elif (t - 1) % R == 0:
                    horizon = min(R, S[i], T - t + 1)
                    target = float(d[i, t - 1 : t - 1 + horizon].sum())
                    usable = sum(batches[: max(0, S[i] - 1)])
                    buy = max(0.0, target - usable)

                xs[i, t - 1] = buy
                if buy > 1e-12:
                    zs[sup[i], t - 1] = 1.0
                batches.insert(0, buy)

                rem_d = d[i, t - 1]
                for age in range(len(batches) - 1, -1, -1):
                    used = min(batches[age], rem_d)
                    batches[age] -= used
                    rem_d -= used

                if len(batches) >= S[i]:
                    ws[i, t - 1] = batches.pop()
                ys[i, t - 1] = sum(batches)

        max_cap = float(np.max(vol @ ys))
        total = float(
            (c[:, None] * xs).sum()
            + (h[:, None] * ys).sum()
            + (pen[:, None] * ws).sum()
            + sum(K[s] * zs[j].sum() for j, s in enumerate(SUPPLIERS))
        )
        out[mode] = {
            "costo_total_MXN": round(total, 2),
            "viajes_W": int(zs[0].sum()),
            "uso_max_refri_L": round(max_cap, 2),
            "factible_refri": bool(max_cap <= V_cap + 1e-6),
        }
    return out


# 4. DEFINICIÓN Y EJECUCIÓN DE LOS 5 ESCENARIOS
# ==============================================================================
if __name__ == "__main__":
    SCENARIOS = [
        {"id": "S0_Baseline",       "label": "S0: Baseline\n(Kw=$22.94, V=2250L)", "K_w": 22.94, "V_cap": 2250.0, "peak_mult": 1.0},
        {"id": "S1_High_Fuel",      "label": "S1: High Fuel\n(Kw=$50.00)",          "K_w": 50.00, "V_cap": 2250.0, "peak_mult": 1.0},
        {"id": "S2_Threshold_Cap",  "label": "S2: Cap. Threshold\n(V=100L)",        "K_w": 22.94, "V_cap": 100.0,  "peak_mult": 1.0},
        {"id": "S3_Severe_Cap",     "label": "S3: Severe Cap.\n(V=40L)",            "K_w": 22.94, "V_cap": 40.0,   "peak_mult": 1.0},
        {"id": "S4_Peak_Demand_30", "label": "S4: Peak Demand\n(+30% spikes)",      "K_w": 22.94, "V_cap": 2250.0, "peak_mult": 1.3},
    ]

    resultados_p3 = []
    for sc in SCENARIOS:
        print(f"Resolviendo {sc['id']}...")
        milp_res = run_milp_scenario(K_w=sc["K_w"], V_cap=sc["V_cap"], peak_mult=sc["peak_mult"], time_limit=120.0)
        heur_res = run_heuristics_scenario(K_w=sc["K_w"], V_cap=sc["V_cap"], peak_mult=sc["peak_mult"])
        resultados_p3.append({
            "escenario": sc["id"],
            "parametros": {"K_w": sc["K_w"], "V_cap": sc["V_cap"], "peak_mult": sc["peak_mult"]},
            "MILP": milp_res,
            "Heuristics": heur_res,
        })

    print("\n=== RESUMEN RESULTADOS PARTE III & IV ===")
    print(json.dumps(resultados_p3, indent=2, ensure_ascii=False))

    with open("resultados_parte3_escenarios.json", "w", encoding="utf-8") as f:
        json.dump(resultados_p3, f, indent=2, ensure_ascii=False)


    # 5. GENERACIÓN DE FIGURA COMPARATIVA PARA EL REPORTE
    # ==========================================================================
    labels = [sc["label"] for sc in SCENARIOS]
    x = np.arange(len(labels))
    width = 0.26

    cost_milp = [r["MILP"]["costo_total_MXN"] / 1000.0 for r in resultados_p3]
    cost_per  = [r["Heuristics"]["Periodic_R7"]["costo_total_MXN"] / 1000.0 for r in resultados_p3]
    cost_jit  = [r["Heuristics"]["JIT"]["costo_total_MXN"] / 1000.0 for r in resultados_p3]

    trips_milp = [r["MILP"]["viajes_W"] for r in resultados_p3]
    cap_milp   = [r["MILP"]["uso_max_refri_L"] for r in resultados_p3]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    # Panel A: Costo Total Comparativo (en miles de MXN)
    b1 = ax1.bar(x - width, cost_jit,  width, label="Daily JIT Baseline", color="#95a5a6")
    b2 = ax1.bar(x,         cost_per,  width, label="Periodic Review (R=7)", color="#3498db")
    b3 = ax1.bar(x + width, cost_milp, width, label="Proposed MILP", color="#2ecc71")

    ax1.set_title("A. Total 180-Day Operational Cost by Policy", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Total Cost (Thousands MXN)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(198, max(cost_jit + cost_milp) * 1.015)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Marcar con 'X' cuando una heurística viola capacidad de refrigeración
    for idx, r in enumerate(resultados_p3):
        if not r["Heuristics"]["JIT"]["factible_refri"]:
            ax1.text(x[idx] - width, cost_jit[idx] + 0.15, "Infeas.", ha="center", fontsize=7, color="#c0392b", fontweight="bold")
        if not r["Heuristics"]["Periodic_R7"]["factible_refri"]:
            ax1.text(x[idx], cost_per[idx] + 0.15, "Infeas.", ha="center", fontsize=7, color="#c0392b", fontweight="bold")

    # Panel B: Trade-off Logístico y Uso de Refrigeración en el MILP
    color_trips = "#1f618d"
    color_cap = "#d35400"
    ax2_twin = ax2.twinx()

    p1 = ax2.bar(x - 0.17, trips_milp, width=0.34, color=color_trips, label="Wholesale Trips (W)")
    p2 = ax2_twin.bar(x + 0.17, cap_milp, width=0.34, color=color_cap, alpha=0.85, label="Peak Refrigeration (L)")

    ax2.set_title("B. MILP Wholesale Trips vs. Peak Refrigeration Usage", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Number of Wholesale Trips", color=color_trips, fontsize=10)
    ax2_twin.set_ylabel("Max Refrigeration Volume (L)", color=color_cap, fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in p1:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.6, f"{int(bar.get_height())}", ha="center", fontsize=8, color=color_trips, fontweight="bold")
    for bar in p2:
        ax2_twin.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{bar.get_height():.1f}L", ha="center", fontsize=8, color=color_cap, fontweight="bold")

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("figura_parte3_escenarios.png", dpi=300)
    print("\nFigura guardada exitosamente como 'figura_parte3_escenarios.png'")