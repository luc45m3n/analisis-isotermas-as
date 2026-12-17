#!/usr/bin/env python3
"""V7: (1) verosimilitud por NIVEL (promedio) con los errores de la V6 + SS intra-nivel para h,
       (2) intervalos por verosimilitud perfil (Wilks) además del bootstrap paramétrico de la V6."""
import os, sys, warnings, io, contextlib
os.environ.setdefault("MOSTRAR", "0"); os.environ.setdefault("B_BOOT", "0"); os.environ.setdefault("LOQ_UGL", "0.5")
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve_triangular
from scipy.stats import chi2
warnings.filterwarnings("ignore")
import estudio_isoterma_V6 as m

NV = m.NV
# En estudio_isoterma_V7_niveles_perfil.py, línea ~15
SEL = {
    "DW-DE-Fe": "Freundlich",
    "NaCl-DE-Fe": "Sips",
    "NW-DE-Fe": "Langmuir"
}    # modelos elegidos en la V6

def matriz_promedio(grp):
    ids = np.unique(grp); A = np.zeros((len(ids), len(grp)))
    for i, g in enumerate(ids): idx = grp == g; A[i, idx] = 1.0 / idx.sum()
    return A, ids

def nll_niveles(u, spec, d, A):
    """Gaussiana sobre los promedios por nivel (cov = A Σ Aᵀ, Σ de la V6) + SS intra-nivel (χ²) que informa a h."""
    th = np.exp(u[:-NV]); f = spec["f"]
    mu = f(d["Ce"], *th)
    if not np.all(np.isfinite(mu)): return 1e12
    r = d["Qe"] - mu
    diag, Cn, Cc, _ = m.comp_cov(f, th, d, u)
    S = np.diag(diag) + Cn + Cc
    Sb = A @ S @ A.T
    try: L = np.linalg.cholesky(Sb)
    except np.linalg.LinAlgError: return 1e12
    z = solve_triangular(L, A @ r, lower=True)
    out = 0.5 * float(z @ z) + float(np.sum(np.log(np.diag(L)))) + 0.5 * len(z) * np.log(2 * np.pi)
    for i in range(A.shape[0]):
        idx = A[i] > 0; n = idx.sum()
        if n < 2: continue
        rb = r[idx].mean(); sw = float(np.sum((r[idx] - rb) ** 2)); s2 = float(np.mean(diag[idx]))
        out += 0.5 * ((n - 1) * np.log(2 * np.pi * s2) + sw / s2)
    return out

def optimizar(fun, spec, d, starts, lo, hi, fijo=None):
    best = None
    for u0 in starts:
        u0 = np.clip(u0, lo, hi)
        if fijo is None:
            r = minimize(fun, u0, method="L-BFGS-B", bounds=list(zip(lo, hi)), options=dict(maxiter=800, ftol=1e-10))
        else:
            k, val = fijo; libres = [i for i in range(len(u0)) if i != k]
            def g(v):
                u = u0.copy(); u[k] = val; u[libres] = v; return fun(u)
            r = minimize(g, u0[libres], method="L-BFGS-B", bounds=[(lo[i], hi[i]) for i in libres], options=dict(maxiter=800, ftol=1e-10))
            u = u0.copy(); u[k] = val; u[libres] = r.x; r.x = u
        if np.isfinite(r.fun) and r.fun < 1e11 and (best is None or r.fun < best.fun): best = r
    return best

def perfil(fun, spec, d, ubest, lo, hi, k, n=33):
    nll0 = fun(ubest)
    g = np.linspace(max(lo[k], ubest[k] - 3.0), min(hi[k], ubest[k] + 3.0), n)
    g = np.unique(np.concatenate([g, [ubest[k]]]))
    # barrido hacia afuera desde el óptimo con arranque encadenado
    prof = {}
    for sentido in (-1, 1):
        sub = sorted([x for x in g if (x - ubest[k]) * sentido > 0], key=lambda x: abs(x - ubest[k]))
        u_prev = ubest.copy()
        for val in sub:
            r = optimizar(fun, spec, d, [u_prev, ubest], lo, hi, fijo=(k, val))
            if r is None: continue
            prof[val] = 2 * (r.fun - nll0); u_prev = r.x
    prof[ubest[k]] = 0.0
    xs = np.array(sorted(prof)); ys = np.array([prof[x] for x in xs]); crit = chi2.ppf(0.95, 1)
    def cruce(lado):
        if lado < 0:
            i = np.where(xs <= ubest[k])[0]; xx, yy = xs[i][::-1], ys[i][::-1]
        else:
            i = np.where(xs >= ubest[k])[0]; xx, yy = xs[i], ys[i]
        for a in range(len(xx) - 1):
            if yy[a] < crit <= yy[a + 1]:
                return float(np.exp(xx[a] + (crit - yy[a]) * (xx[a + 1] - xx[a]) / (yy[a + 1] - yy[a])))
        return None
    return cruce(-1), cruce(+1), np.exp(xs.max()), np.exp(xs.min())

def main():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df = m.cargar_y_procesar(sys.argv[1] if len(sys.argv) > 1 else "DatosIsotermas.csv")
    rng = np.random.default_rng(7)
    for cond, nm in SEL.items():
        spec = m.MODELOS[nm]; d = m.pack(df[df["condicion"] == cond]); A, ids = matriz_promedio(d["grp"])
        lo, hi = m.bounds_log(spec)
        fl = m.ajustar(spec, d, rng=rng)                         # flacón (V6)
        fun_f = lambda u: m.nll(u, spec, d)
        fun_n = lambda u: nll_niveles(u, spec, d, A)
        starts = [fl["u"]] + [np.clip(fl["u"] + rng.normal(0, 0.3, len(fl["u"])), lo, hi) for _ in range(8)]
        ln = optimizar(fun_n, spec, d, starts, lo, hi)
        print(f"\n=== {cond}: {nm} | {len(d['Ce'])} flacones en {len(ids)} niveles")
        for et, fun, u in [("flacón  (V6)", fun_f, fl["u"]), ("niveles (V7)", fun_n, ln.x)]:
            ths = np.exp(u[:-NV]); h = np.exp(u[-1])
            tx = []
            for k_, pn in enumerate(spec["names"]):
                a, b, mx, mn = perfil(fun, spec, d, u, lo, hi, k_)
                lo_s = f"{a:.3g}" if a else f"<{mn:.2g}"
                hi_s = f"{b:.3g}" if b else f">{mx:.3g}"
                tx.append(f"{pn}={ths[k_]:.4g} perfil [{lo_s}, {hi_s}]")
            print(f"  {et}: h={h:.3f} | " + " ; ".join(tx))
if __name__ == "__main__":
    main()
