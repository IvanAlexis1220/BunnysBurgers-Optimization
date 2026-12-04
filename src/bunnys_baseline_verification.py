import json
import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, linprog, LinearConstraint, Bounds

# ----------------------------------------------------------------------------
# 1. DATOS (Tabla 1 del documento).

DATA = [
    ("Pan de Hamburguesa", 9.00, 0.013, 10.00, 0.30, 10, 30.0, 5.00, 15.0, "W"),
    ("Carne de Res", 14.04, 0.015, 16.00, 0.10, 60, 80.0, 5.00, 15.0, "W"),
    ("Queso", 140.23, 0.187, 145.83, 3.50, 14, 2.4, 0.15, 0.65, "W"),
    ("Champinones", 120.00, 0.133, 123.00, 0.00, 120, 1.0, 0.01, 0.15, "V"),
    ("Lechuga", 25.00, 0.052, 26.00, 0.00, 7, 1.0, 0.10, 0.30, "V"),
    ("Jitomate", 30.00, 0.050, 31.00, 0.00, 7, 1.0, 0.40, 0.70, "V"),
    ("Mayonesa/Mostaza/Catsup", 100.00, 0.100, 110.00, 0.00, 180, 3.0, 0.10, 0.30, "W"),
    ("Papas a la francesa", 48.75, 0.062, 52.75, 1.00, 180, 13.6, 2.00, 6.5, "W"),
    ("Cebolla", 10.00, 0.017, 11.00, 0.00, 20, 1.0, 0.20, 0.60, "V"),
    ("Dedos de queso", 200.00, 0.220, 203.00, 1.50, 180, 2.0, 0.50, 2.5, "W"),
    ("Salchicha", 150.00, 0.163, 153.00, 1.00, 180, 1.0, 0.25, 0.75, "W"),
    ("Pan de Hot Dog", 8.00, 0.011, 9.00, 0.20, 10, 15.0, 3.00, 9.0, "W"),
    ("Aguacate", 20.00, 0.024, 21.00, 0.00, 7, 3.0, 1.00, 3.0, "V"),
    ("Refrescos", 12.00, 0.017, 15.00, 0.40, 180, 60.0, 6.00, 18.0, "D"),
    ("Cerveza", 20.00, 0.025, 26.00, 0.40, 180, 90.0, 8.00, 30.0, "D"),
    ("Alitas", 160.00, 0.180, 164.00, 1.50, 180, 4.0, 1.50, 4.5, "W"),
    ("Aceite para freir", 50.00, 0.050, 0.00, 0.00, 180, 20.0, 0.30, 1.2, "W"),
]
SUPPLIERS = ["W", "D", "V"]
K = {"W": 22.94, "D": 0.0, "V": 0.0}      # costo fijo de viaje (MXN)
V_CAP = 2250 # capacidad de refrigeracion (L)                            # capacidad de refrigeracion (L)
T = 180

names = [r[0] for r in DATA]
c = np.array([r[1] for r in DATA])
h = np.array([r[2] for r in DATA])
pen = np.array([r[3] for r in DATA])
vol = np.array([r[4] for r in DATA])
S = np.array([r[5] for r in DATA])
y0 = np.array([r[6] for r in DATA])
sup = [SUPPLIERS.index(r[9]) for r in DATA]
nI, nJ = len(DATA), len(SUPPLIERS)

# demanda determinista: pico cada 10 dias (t = 10, 20, ..., 180)
d = np.zeros((nI, T))
for i, r in enumerate(DATA):
    for t in range(1, T + 1):
        d[i, t - 1] = r[8] if t % 10 == 0 else r[7]

# Big-M por ingrediente: ninguna compra no desperdiciada excede la demanda total
# restante ni (capacidad/volumen + demanda maxima diaria) si ocupa refrigeracion.
# Version ajustada: M[i,t] = demanda restante desde t (comprar mas que eso solo
# genera merma/mantenimiento, nunca es optimo) y, si el item usa frio, tambien
# acotada por V/v_i + d[i,t] (lo que cabe en el refrigerador mas la demanda del dia).
M = np.zeros((nI, T))
for i in range(nI):
    rem = np.cumsum(d[i][::-1])[::-1]          # demanda restante desde t
    M[i] = rem
    if vol[i] > 0:
        M[i] = np.minimum(M[i], V_CAP / vol[i] + d[i])

# ----------------------------------------------------------------------------
# 2. INDICES DE VARIABLES
# ----------------------------------------------------------------------------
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

# ----------------------------------------------------------------------------
# 3. RESTRICCIONES
# ----------------------------------------------------------------------------
def build():
    
    er, ec, ev, eb = [], [], [], []
    r = 0
    for i in range(nI):
        for t in range(1, T + 1):
            er += [r, r, r]; ec += [Y(i, t), X(i, t), W(i, t)]; ev += [1, -1, 1]
            if t == 1:
                eb.append(y0[i] - d[i, 0])
            else:
                er.append(r); ec.append(Y(i, t - 1)); ev.append(-1)
                eb.append(-d[i, t - 1])
            r += 1
    A_eq = sp.csr_matrix((ev, (er, ec)), shape=(r, nvar))
    b_eq = np.array(eb)

    # desigualdades: capacidad (4), vida util (5), Big-M (6)
    ur, uc, uv, ub = [], [], [], []
    r = 0
    for t in range(1, T + 1):                         # (4)
        for i in range(nI):
            if vol[i] > 0:
                ur.append(r); uc.append(Y(i, t)); uv.append(vol[i])
        ub.append(V_CAP); r += 1
    for i in range(nI):                               # (5)
        for t in range(1, T + 1):
            ur.append(r); uc.append(Y(i, t)); uv.append(1.0)
            for k in range(max(1, t - S[i] + 1), t + 1):
                ur.append(r); uc.append(X(i, k)); uv.append(-1.0)
            ub.append(y0[i] if t <= S[i] else 0.0); r += 1
    for i in range(nI):                               # (6)
        for t in range(1, T + 1):
            ur += [r, r]; uc += [X(i, t), Z(sup[i], t)]; uv += [1.0, -M[i, t - 1]]
            ub.append(0.0); r += 1
    A_ub = sp.csr_matrix((uv, (ur, uc)), shape=(r, nvar))
    return A_eq, b_eq, A_ub, np.array(ub)

A_eq, b_eq, A_ub, b_ub = build()
print(f"Variables: {3*N} continuas + {nJ*T} binarias = {nvar}")
print(f"Restricciones: {A_eq.shape[0]} igualdades + {A_ub.shape[0]} desigualdades")

lb = np.zeros(nvar)
ubd = np.full(nvar, np.inf)
ubd[3 * N:] = 1.0
integrality = np.zeros(nvar)
integrality[3 * N:] = 1

cons = [LinearConstraint(A_eq, b_eq, b_eq), LinearConstraint(A_ub, -np.inf, b_ub)]

# 4. RESOLVER EL MILP
# ----------------------------------------------------------------------------
t0 = time.time()
res = milp(cost, constraints=cons, integrality=integrality,
           bounds=Bounds(lb, ubd),
           options={"disp": True, "time_limit": 1500, "mip_rel_gap": 1e-6})
solve_time = time.time() - t0
print("Estado:", res.status, "-", res.message)
x_opt = res.x

# 5. VERIFICACION INDEPENDIENTE
# ----------------------------------------------------------------------------
xs = x_opt[:N].reshape(nI, T)
ys = x_opt[N:2 * N].reshape(nI, T)
ws = x_opt[2 * N:3 * N].reshape(nI, T)
zs = x_opt[3 * N:].reshape(nJ, T)
z_int = np.round(zs)

# 5.1 objetivo recalculado por componentes con z redondeado
f_proc = float((c[:, None] * xs).sum())
f_hold = float((h[:, None] * ys).sum())
f_spoil = float((pen[:, None] * ws).sum())
f_trip = float(sum(K[s] * z_int[j].sum() for j, s in enumerate(SUPPLIERS)))
f_total = f_proc + f_hold + f_spoil + f_trip

# 5.2 infactibilidad primal maxima, restriccion por restriccion (con z redondeado)
x_chk = x_opt.copy(); x_chk[3 * N:] = z_int.ravel()
r_bal = np.abs(A_eq @ x_chk - b_eq)
r_ub = A_ub @ x_chk - b_ub
n_bal = nI * T
n_cap = T
n_shelf = nI * T
viol = {
    "balance_(3)": float(r_bal.max()),
    "capacidad_(4)": float(max(0, r_ub[:n_cap].max())),
    "vida_util_(5)": float(max(0, r_ub[n_cap:n_cap + n_shelf].max())),
    "bigM_(6)": float(max(0, r_ub[n_cap + n_shelf:].max())),
    "no_negatividad_(7)": float(max(0, -x_chk[:3 * N].min())),
    "integralidad_z": float(np.abs(zs - z_int).max()),
    "z_en_{0,1}": float(max(0, -z_int.min(), z_int.max() - 1)),
}
max_infeas = max(viol.values())
cap_use = np.array([(vol * ys[:, t]).sum() for t in range(T)])

# 5.3 cota del B&B
mip_gap = getattr(res, "mip_gap", None)
mip_bound = getattr(res, "mip_dual_bound", None)

# 5.4 relajacion LP (z continuas): cota inferior global independiente
rel = milp(cost, constraints=cons, integrality=np.zeros(nvar), bounds=Bounds(lb, ubd))
lp_relax = float(rel.fun)

# 5.5 LP con z fijo: acuerdo primal-dual (dualidad fuerte) del nodo hoja optimo
lb_fix = lb.copy(); ub_fix = ubd.copy()
lb_fix[3 * N:] = z_int.ravel(); ub_fix[3 * N:] = z_int.ravel()
lp = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
             bounds=list(zip(lb_fix, ub_fix)), method="highs")
lam = lp.eqlin.marginals
mu = lp.ineqlin.marginals
rl = lp.lower.marginals
ru = lp.upper.marginals
fin = np.isfinite(ub_fix)
dual_obj = float(b_eq @ lam + b_ub @ mu + lb_fix @ rl + ub_fix[fin] @ ru[fin])
# factibilidad dual: reduced costs  c - A^T y >= 0 en cotas
dual_feas_mu = float(max(0, mu.max()))             # mu <= 0 para <=
dual_res = cost - A_eq.T @ lam - A_ub.T @ mu - rl - ru
dual_resid = float(np.abs(dual_res).max())
comp_slack = float(np.abs(mu * (A_ub @ x_chk - b_ub)).max())

# 5.6 politica base: compra diaria JIT con viaje cada dia que hay compra
def jit_cost():
    total = 0.0
    trips = np.zeros((nJ, T))
    for i in range(nI):
        y = y0[i]
        for t in range(1, T + 1):
            xt = max(0.0, d[i, t - 1] - y)
            y = y + xt - d[i, t - 1]
            total += c[i] * xt + h[i] * y
            if xt > 1e-12:
                trips[sup[i], t - 1] = 1
    for j, s in enumerate(SUPPLIERS):
        total += K[s] * trips[j].sum()
    return total, trips
f_jit, _ = jit_cost()

# resumen de viajes
trips_W = int(z_int[0].sum())
summary = {
    "estado_solver": int(res.status), "mensaje": res.message,
    "tiempo_s": round(solve_time, 2),
    "objetivo_MXN": float(res.fun), "objetivo_recalculado_MXN": f_total,
    "desglose_MXN": {"compra": f_proc, "mantenimiento": f_hold,
                     "merma": f_spoil, "transporte": f_trip},
    "viajes": {s: int(z_int[j].sum()) for j, s in enumerate(SUPPLIERS)},
    "cota_dual_BB": mip_bound, "gap_relativo_BB": mip_gap,
    "relajacion_LP_MXN": lp_relax,
    "gap_vs_relajacion_%": 100 * (float(res.fun) - lp_relax) / float(res.fun),
    "LP_z_fijo_primal": float(lp.fun), "LP_z_fijo_dual": dual_obj,
    "LP_z_fijo_dif_abs": abs(float(lp.fun) - dual_obj),
    "residual_dual_max": dual_resid, "viol_dual_mu_pos": dual_feas_mu,
    "holgura_complementaria_max": comp_slack,
    "infactibilidad_por_bloque": viol, "infactibilidad_max": max_infeas,
    "uso_max_refrigeracion_L": float(cap_use.max()),
    "uso_medio_refrigeracion_L": float(cap_use.mean()),
    "merma_total_unidades": float(ws.sum()),
    "costo_politica_JIT_MXN": f_jit,
    "ahorro_vs_JIT_MXN": f_jit - float(res.fun),
    "dimension": {"continuas": 3 * N, "binarias": nJ * T,
                  "igualdades": A_eq.shape[0], "desigualdades": A_ub.shape[0]},
}
print(json.dumps(summary, indent=2, ensure_ascii=False))

# 6. EXPORTAR RESULTADOS
# ----------------------------------------------------------------------------
with open("resultados_resumen.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

import csv
with open("vector_decision_x.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["ingrediente"] + [f"t{t}" for t in range(1, T + 1)])
    for i in range(nI):
        wr.writerow([names[i]] + [round(v, 6) for v in xs[i]])
with open("viajes_z.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["proveedor"] + [f"t{t}" for t in range(1, T + 1)])
    for j, s in enumerate(SUPPLIERS):
        wr.writerow([s] + [int(v) for v in z_int[j]])
with open("inventario_y.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.writer(f)
    wr.writerow(["ingrediente"] + [f"t{t}" for t in range(1, T + 1)])
    for i in range(nI):
        wr.writerow([names[i]] + [round(v, 6) for v in ys[i]])

# dias de viaje a mayoreo y compras por viaje
days_W = [t + 1 for t in range(T) if z_int[0, t] > 0.5]
print("Dias con viaje a Mayoreo:", days_W)
