

import json
import time
import numpy as np
import scipy.sparse as sp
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
    ("Salchicha",             150.00, 0.163, 153.00, 1.00, 180,  1.0, 0.25, 0.75, "W"),
    ("Pan de Hot Dog",          8.00, 0.011,   9.00, 0.20,  10, 15.0, 3.00,  9.0, "W"),
    ("Aguacate",               20.00, 0.024,  21.00, 0.00,   7,  3.0, 1.00,  3.0, "V"),
    ("Refrescos",              12.00, 0.017,  15.00, 0.40, 180, 60.0, 6.00, 18.0, "D"),
    ("Cerveza",                20.00, 0.025,  26.00, 0.40, 180, 90.0, 8.00, 30.0, "D"),
    ("Alitas",                160.00, 0.180, 164.00, 1.50, 180,  4.0, 1.50,  4.5, "W"),
    ("Aceite para freir",      50.00, 0.050,   0.00, 0.00, 180, 20.0, 0.30,  1.2, "W"),
]

SUPPLIERS = ["W", "D", "V"]
K = {"W": 22.94, "D": 0.0, "V": 0.0}
V_CAP = 2250.0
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

# Demanda: pico cada 10 días (t = 10, 20, ..., 180)
d = np.zeros((nI, T))
for t in range(1, T + 1):
    for i, r in enumerate(DATA):
        d[i, t - 1] = r[8] if t % 10 == 0 else r[7]

# Big-M dinámico ajustado
M = np.zeros((nI, T))
for i in range(nI):
    M[i] = np.cumsum(d[i][::-1])[::-1]
    if vol[i] > 0:
        M[i] = np.minimum(M[i], V_CAP / vol[i] + d[i])

# 2. MILP CON VIDA ÚTIL AGREGADA 
# ==============================================================================
def solve_aggregate_milp(time_limit=300.0, presolve=True):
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
        ub.append(V_CAP); r += 1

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
        options={"disp": False, "time_limit": time_limit, "mip_rel_gap": 1e-6, "presolve": presolve},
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

    return {
        "metodo": f"MILP Agregado (HiGHS, presolve={presolve})",
        "costo_total_MXN": round(float(res.fun), 2),
        "desglose": {
            "compra": round(float((c[:, None] * xs).sum()), 2),
            "mantenimiento": round(float((h[:, None] * ys).sum()), 2),
            "merma": round(float((pen[:, None] * ws).sum()), 2),
            "transporte": round(float(sum(K[s] * zs[j].sum() for j, s in enumerate(SUPPLIERS))), 2),
        },
        "viajes_mayoreo_W": int(zs[0].sum()),
        "merma_unidades": round(float(ws.sum()), 4),
        "uso_max_refri_L": round(float(np.max(vol @ ys)), 2),
        "cota_dual_MXN": round(float(getattr(res, "mip_dual_bound", np.nan)), 2),
        "gap_relativo_%": round(float(getattr(res, "mip_gap", np.nan)) * 100, 4),
        "tiempo_s": round(elapsed, 2),
        "max_violacion_primal": max_viol,
    }

# 3. ALTERNATIVA ESTRUCTURAL: MILP CON FIFO EXACTO DESAGREGADO POR EDAD y_{i,t,a}
# ==============================================================================
def solve_exact_fifo_milp(time_limit=300.0):
    """
    Rastrea exactamente la edad a in {0, ..., S_i - 1} de cada lote al final del día t.
    Si un lote alcanza edad S_i - 1 al final del día t-1 y no se consume, caduca en w_{i,t}.
    """
    var_idx = {}
    nvar = 0

    def add_var(key):
        nonlocal nvar
        var_idx[key] = nvar
        nvar += 1
        return var_idx[key]

    # Variables de compra x_{i,t}, merma w_{i,t}, viajes z_{j,t}
    for i in range(nI):
        for t in range(1, T + 1):
            add_var(("x", i, t))
            add_var(("w", i, t))
    for j in range(nJ):
        for t in range(1, T + 1):
            add_var(("z", j, t))

    # Variables de inventario por edad y_{i,t,a} y consumo por edad cons_{i,t,a}
    # Para S_i >= T (180 días), nunca caduca dentro del horizonte -> a = 0 único bucket
    max_age = [1 if S[i] >= T else S[i] for i in range(nI)]
    for i in range(nI):
        for t in range(1, T + 1):
            A_lim = 1 if S[i] >= T else min(S[i], t)
            for a in range(A_lim):
                add_var(("y", i, t, a))
                add_var(("c", i, t, a))

    cost = np.zeros(nvar)
    for i in range(nI):
        for t in range(1, T + 1):
            cost[var_idx[("x", i, t)]] = c[i]
            cost[var_idx[("w", i, t)]] = pen[i]
            A_lim = 1 if S[i] >= T else min(S[i], t)
            for a in range(A_lim):
                cost[var_idx[("y", i, t, a)]] = h[i]
    for j, s in enumerate(SUPPLIERS):
        for t in range(1, T + 1):
            cost[var_idx[("z", j, t)]] = K[s]

    er, ec, ev, eb = [], [], [], []
    r = 0

    for i in range(nI):
        if S[i] >= T:
            
            for t in range(1, T + 1):
                er += [r, r, r]
                ec += [var_idx[("y", i, t, 0)], var_idx[("x", i, t)], var_idx[("w", i, t)]]
                ev += [1.0, -1.0, 1.0]
                if t == 1:
                    eb.append(y0[i] - d[i, 0])
                else:
                    er.append(r); ec.append(var_idx[("y", i, t - 1, 0)]); ev.append(-1.0)
                    eb.append(-d[i, t - 1])
                r += 1
        else:
            
            for t in range(1, T + 1):
                A_lim = min(S[i], t)
                
                for a in range(A_lim):
                    er.append(r); ec.append(var_idx[("c", i, t, a)]); ev.append(1.0)
                eb.append(d[i, t - 1]); r += 1

                
                er += [r, r, r]
                ec += [var_idx[("c", i, t, 0)], var_idx[("y", i, t, 0)], var_idx[("x", i, t)]]
                ev += [1.0, 1.0, -1.0]
                eb.append(y0[i] if t == 1 else 0.0); r += 1

               
                for a in range(1, A_lim):
                    er += [r, r, r]
                    ec += [var_idx[("c", i, t, a)], var_idx[("y", i, t, a)], var_idx[("y", i, t - 1, a - 1)]]
                    ev += [1.0, 1.0, -1.0]
                    eb.append(0.0); r += 1

                
                er.append(r); ec.append(var_idx[("w", i, t)]); ev.append(1.0)
                if t > S[i]:
                    er.append(r); ec.append(var_idx[("y", i, t - 1, S[i] - 1)]); ev.append(-1.0)
                eb.append(0.0); r += 1

    A_eq = sp.csr_matrix((ev, (er, ec)), shape=(r, nvar))
    b_eq = np.array(eb)

    # Desigualdades: capacidad de refrigeración y Big-M
    ur, uc, uv, ub = [], [], [], []
    r = 0
    for t in range(1, T + 1):
        for i in range(nI):
            if vol[i] > 0:
                A_lim = 1 if S[i] >= T else min(S[i], t)
                for a in range(A_lim):
                    ur.append(r); uc.append(var_idx[("y", i, t, a)]); uv.append(vol[i])
        ub.append(V_CAP); r += 1

    for i in range(nI):
        for t in range(1, T + 1):
            ur += [r, r]
            uc += [var_idx[("x", i, t)], var_idx[("z", sup[i], t)]]
            uv += [1.0, -M[i, t - 1]]
            ub.append(0.0); r += 1

    A_ub = sp.csr_matrix((uv, (ur, uc)), shape=(r, nvar))
    b_ub = np.array(ub)

    lb = np.zeros(nvar)
    ubd = np.full(nvar, np.inf)
    integrality = np.zeros(nvar)
    for j in range(nJ):
        for t in range(1, T + 1):
            idx = var_idx[("z", j, t)]
            ubd[idx] = 1.0
            integrality[idx] = 1

    cons = [LinearConstraint(A_eq, b_eq, b_eq), LinearConstraint(A_ub, -np.inf, b_ub)]
    t0 = time.time()
    res = milp(
        cost,
        constraints=cons,
        integrality=integrality,
        bounds=Bounds(lb, ubd),
        options={"disp": False, "time_limit": time_limit, "mip_rel_gap": 1e-6},
    )
    elapsed = time.time() - t0

    xs = np.array([[res.x[var_idx[("x", i, t)]] for t in range(1, T + 1)] for i in range(nI)])
    ws = np.array([[res.x[var_idx[("w", i, t)]] for t in range(1, T + 1)] for i in range(nI)])
    zs = np.round(np.array([[res.x[var_idx[("z", j, t)]] for t in range(1, T + 1)] for j in range(nJ)]))
    ys_tot = np.zeros((nI, T))
    for i in range(nI):
        for t in range(1, T + 1):
            A_lim = 1 if S[i] >= T else min(S[i], t)
            ys_tot[i, t - 1] = sum(res.x[var_idx[("y", i, t, a)]] for a in range(A_lim))

    return {
        "metodo": "MILP FIFO Exacto por Edad (HiGHS)",
        "costo_total_MXN": round(float(res.fun), 2),
        "desglose": {
            "compra": round(float((c[:, None] * xs).sum()), 2),
            "mantenimiento": round(float((h[:, None] * ys_tot).sum()), 2),
            "merma": round(float((pen[:, None] * ws).sum()), 2),
            "transporte": round(float(sum(K[s] * zs[j].sum() for j, s in enumerate(SUPPLIERS))), 2),
        },
        "viajes_mayoreo_W": int(zs[0].sum()),
        "merma_unidades": round(float(ws.sum()), 4),
        "uso_max_refri_L": round(float(np.max(vol @ ys_tot)), 2),
        "cota_dual_MXN": round(float(getattr(res, "mip_dual_bound", np.nan)), 2),
        "gap_relativo_%": round(float(getattr(res, "mip_gap", np.nan)) * 100, 4),
        "tiempo_s": round(elapsed, 2),
        "dimension_variables": nvar,
    }



# 4. ALTERNATIVAS OPERATIVAS: POLÍTICA JIT DIARIA Y REVISIÓN PERIÓDICA (R, S)
# ==============================================================================
def simulate_jit_policy():
    t0 = time.time()
    xs = np.zeros((nI, T))
    ys = np.zeros((nI, T))
    ws = np.zeros((nI, T))
    zs = np.zeros((nJ, T))

    for i in range(nI):
        # Rastreo exacto FIFO por edad para evaluar factibilidad y merma real
        batches = [y0[i]]  
        for t in range(1, T + 1):
            avail = sum(batches)
            buy = max(0.0, d[i, t - 1] - avail)
            xs[i, t - 1] = buy
            if buy > 1e-12:
                zs[sup[i], t - 1] = 1.0
            batches.insert(0, buy)  # edad 0 hoy

            # Consumo FIFO (desde el lote más viejo al más nuevo)
            rem_d = d[i, t - 1]
            for age in range(len(batches) - 1, -1, -1):
                used = min(batches[age], rem_d)
                batches[age] -= used
                rem_d -= used

           
            if len(batches) >= S[i]:
                ws[i, t - 1] = batches.pop()
            ys[i, t - 1] = sum(batches)

    elapsed = time.time() - t0
    f_proc = float((c[:, None] * xs).sum())
    f_hold = float((h[:, None] * ys).sum())
    f_spoil = float((pen[:, None] * ws).sum())
    f_trip = float(sum(K[s] * zs[j].sum() for j, s in enumerate(SUPPLIERS)))

    return {
        "metodo": "Política Base JIT Diaria (Heurística)",
        "costo_total_MXN": round(f_proc + f_hold + f_spoil + f_trip, 2),
        "desglose": {
            "compra": round(f_proc, 2),
            "mantenimiento": round(f_hold, 2),
            "merma": round(f_spoil, 2),
            "transporte": round(f_trip, 2),
        },
        "viajes_mayoreo_W": int(zs[0].sum()),
        "merma_unidades": round(float(ws.sum()), 4),
        "uso_max_refri_L": round(float(np.max(vol @ ys)), 2),
        "factible_capacidad": bool(np.max(vol @ ys) <= V_CAP + 1e-9),
        "tiempo_s": round(elapsed, 4),
    }


def simulate_periodic_policy(review_period=7):
    """
    Política de revisión periódica (R, S) con FIFO exacto:
    Cada R=7 días (t = 1, 8, 15, ...), pide lo necesario para cubrir los próximos
    min(R, S_i) días de demanda neta.
    """
    t0 = time.time()
    xs = np.zeros((nI, T))
    ys = np.zeros((nI, T))
    ws = np.zeros((nI, T))
    zs = np.zeros((nJ, T))

    for i in range(nI):
        batches = [y0[i]]
        for t in range(1, T + 1):
            buy = 0.0
            if (t - 1) % review_period == 0:
                horizon = min(review_period, S[i], T - t + 1)
                target_demand = float(d[i, t - 1 : t - 1 + horizon].sum())
                # Inventario vigente que no caducará antes de cubrir la ventana
                usable_stock = sum(batches[: max(0, S[i] - 1)])
                buy = max(0.0, target_demand - usable_stock)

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

    elapsed = time.time() - t0
    f_proc = float((c[:, None] * xs).sum())
    f_hold = float((h[:, None] * ys).sum())
    f_spoil = float((pen[:, None] * ws).sum())
    f_trip = float(sum(K[s] * zs[j].sum() for j, s in enumerate(SUPPLIERS)))

    return {
        "metodo": f"Política Revisión Periódica (R={review_period} días, FIFO)",
        "costo_total_MXN": round(f_proc + f_hold + f_spoil + f_trip, 2),
        "desglose": {
            "compra": round(f_proc, 2),
            "mantenimiento": round(f_hold, 2),
            "merma": round(f_spoil, 2),
            "transporte": round(f_trip, 2),
        },
        "viajes_mayoreo_W": int(zs[0].sum()),
        "merma_unidades": round(float(ws.sum()), 4),
        "uso_max_refri_L": round(float(np.max(vol @ ys)), 2),
        "factible_capacidad": bool(np.max(vol @ ys) <= V_CAP + 1e-9),
        "tiempo_s": round(elapsed, 4),
    }


if __name__ == "__main__":
    print("Ejecutando comparativa de métodos...\n")

    res_jit = simulate_jit_policy()
    res_per = simulate_periodic_policy(review_period=7)
    res_milp_agg = solve_aggregate_milp(time_limit=120.0, presolve=True)
    res_milp_nopre = solve_aggregate_milp(time_limit=120.0, presolve=False)
    res_milp_fifo = solve_exact_fifo_milp(time_limit=120.0)

    resultados = [res_jit, res_per, res_milp_agg, res_milp_nopre, res_milp_fifo]
    print(json.dumps(resultados, indent=2, ensure_ascii=False))

    with open("resultados_parte2_comparacion.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False)