"""Minimize hydrogen injection capacity at fixed product storage and ramp limits.
Run python -B ramp_I.py next to lp_check.py. No other model or results are read.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import product
from time import perf_counter
import warnings

import lp_check as lp
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning

S, W, FEED = 240., 1., lp.LEGACY_FEED
BUFFERS = (24., 48., 168., np.inf)
RAMPS = (0., .045, .30)  # 0 denotes unrestricted
KEY = ["site_id", "year", "L", "ramp", "B"]


@lru_cache(maxsize=3)
def system(site, year, L, ramp):
    R, info = lp.generation(site, year, FEED)
    if lp.Q*lp.AUX + 3*lp.COMP*FEED/1000 > lp.GRID:
        raise ValueError("Grid cannot cover maximum auxiliary demand")
    n = len(R)
    pmax = np.minimum(3., R / (FEED*lp.SEC/1000))
    eye = sparse.eye(n, format="csr")
    d = eye - eye[np.arange(-1, n-1)]
    z = sparse.csr_matrix((n, 1))
    o = np.ones(n)
    # x = [H, A, I]. q=1+DA, p=q+DH. If pmax<=L, DH<=0<=I.
    need = pmax > L
    rows = [[d[need], None, -o[need,None]], [-d, None, z],
            [None, d, z], [None, -d, z], [d, d, z], [-d, -d, z]]
    rhs = [np.zeros(need.sum()), W*o, (lp.Q-1)*o, (1-L)*o, pmax-1, o]
    if ramp:
        dd = d @ d
        rows.extend([[None, dd, z], [None, -dd, z]])
        rhs.extend([ramp*o, ramp*o])
    return sparse.bmat(rows, format="csc"), np.concatenate(rhs), R, info


def solve(case):
    site, year, L, ramp, B = case
    M, rhs, R, info = system(site, year, L, ramp)
    n = len(R)
    bounds = np.zeros((2*n+1, 2))
    bounds[:n, 1], bounds[n:-1, 1], bounds[-1, 1] = S, B, 3.
    c = np.zeros(2*n+1)
    c[-1] = 1.
    t0 = perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected: .*threads",
                                category=OptimizeWarning)
        sol = linprog(c, A_ub=M, b_ub=rhs, bounds=bounds, method="highs-ds",
                      options={"threads": 1, "primal_feasibility_tolerance": 1e-8,
                               "dual_feasibility_tolerance": 1e-8})
    state = {0:"optimal", 1:"limit", 2:"infeasible", 3:"unbounded", 4:"error"}
    out = dict(zip(KEY, case))
    out.update(S=S, W=W, I=sol.fun, status=state.get(sol.status, "unknown"),
               status_code=sol.status, seconds=perf_counter()-t0, nit=sol.nit,
               n_hours=n, solver="scipy-highs-ds", scipy_version=scipy.__version__,
               message=sol.message, **info)
    if not sol.success:
        return out
    # A has a fixed ceiling, not a capacity objective. Shift its arbitrary
    # origin only for the helper's stock-range check. Check raw bounds as well.
    x = sol.x
    A = x[n:-1]
    result = lp.audit(np.r_[x[:n], A-A.min(), np.ptp(A)], R, L, S, sol.fun, W, ramp, FEED)
    result.pop("b_gap_h")
    result.update(A_min=A.min(), A_max=A.max(), A_range=np.ptp(A),
                  bound_violation=lp.excess(-x, x-bounds[:,1]),
                  matrix_violation=lp.excess(M @ x-rhs),
                  peak_gap=abs(result["I_peak"]-sol.fun))
    # With all lower bounds zero, only finite upper bounds enter dual value.
    y, u, v = sol.ineqlin.marginals, sol.upper.marginals, sol.lower.marginals
    finite = np.isfinite(bounds[:,1])
    dual = rhs@y + bounds[finite,1]@u[finite]
    result.update(dual_I=dual, dual_gap=abs(dual-sol.fun),
                  dual_violation=max(lp.peak(c-M.T@y-u-v), lp.excess(y,u,-v),
                                     lp.peak(u[~finite]) if not finite.all() else 0.))
    result["max_residual"] = max(result[k] for k in ("max_residual","bound_violation",
        "matrix_violation","dual_gap","dual_violation","peak_gap"))
    result["audit_pass"] = result["max_residual"] <= lp.TOL
    out.update(result)
    return out


def main():
    jobs = list(product(lp.SITES, lp.YEARS, (.6, .9), RAMPS, BUFFERS))
    # Prioritize the two primary settings before the additional ramp comparison.
    jobs.sort(key=lambda job: job[3] == .30)
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(solve, k) for k in jobs]
        for j, f in enumerate(as_completed(futures), 1):
            row = f.result()
            rows.append(row)
            if j % 12 == 0 or row.get("audit_pass", True) == False:
                print(j, "of", len(jobs), round(perf_counter()-start,1), "s",
                      row["status"], row.get("max_residual"), flush=True)
    df = pd.DataFrame(rows).sort_values(KEY)
    if len(df) != 216 or df.duplicated(KEY).any():
        raise ValueError("Incomplete design")
    lp.save_results(df, "ramp_I.csv")
    if not df.status.isin(["optimal","infeasible"]).all() or not df.loc[
            df.status.eq("optimal"), "audit_pass"].eq(True).all():
        raise RuntimeError("Inspect residuals and statuses")
    print(df.groupby(["ramp","status"]).size(), df.max_residual.max())
    tab = df.pivot(index=KEY[:-1], columns="B", values="I").fillna(np.inf)
    values = tab[sorted(BUFFERS)].to_numpy()
    if (values[:,1:] > values[:,:-1] + lp.TOL).any():
        raise RuntimeError("Increasing buffer worsened optimum")
    for (L, ramp), sub in tab.groupby(level=["L", "ramp"]):
        for a,b in zip(BUFFERS, BUFFERS[1:]):
            finite = np.isfinite(sub[a])
            print(L, ramp, a, b, "joint", finite.sum(), "better",
                  (finite & (sub[a]-sub[b] > 1e-5)).sum(),
                  "new", (~finite & np.isfinite(sub[b])).sum())


if __name__ == "__main__":
    main()
