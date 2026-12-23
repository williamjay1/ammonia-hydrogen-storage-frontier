"""Direct cyclic LP check. Run from any directory with python -B lp_check.py.
Requires numpy, scipy, pandas and IANA timezone data (tzdata on Windows).
The optimizer sees only the site table and frozen weather. All loads and
hourly inventory changes are normalized to 1 t NH3 per hour of service.
"""
from __future__ import annotations

import os
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"
RESULTS = HERE / "results"
SITES = ("spain_sabinanigo", "spain_huelva", "netherlands_sluiskil")
YEARS = (2015, 2019, 2023)
DESIGNS = ((240, .5, 1.), (240, 1., 1.), (120, 1., 1.),
           (480, .5, .9), (240, 1., .75))
Q, AUX, GRID, SEC, COMP = 1.5, 1.6 / 3.6, 1., 52., .587
FEED = 177.55
# Exact molar conversion in public_repository/src/rfnbo_inventory_frontier.py.
# This second run isolates rounding of the requested two-decimal feed.
LEGACY_FEED = 3000 * 2.01588 / (2 * 17.03052)
TOL = 1e-5
KEYS = ["site_id", "year", "L", "S", "I", "W"]


@lru_cache(maxsize=3)
def profiles(site_id):
    sites = pd.read_csv(INPUT / "eho_ammonia_site_clusters_v1_20260930.csv",
                        index_col="site_id")
    zone = sites.at[site_id, "timezone"]
    df = pd.read_csv(INPUT / "current_article_weather_cache" / (site_id + ".csv.gz"),
                     float_precision="round_trip")
    utc = pd.to_datetime(df.utc_interval_start, utc=True)
    expected = pd.date_range("2005-01-01", "2024-01-01", freq="h",
                             inclusive="left", tz="UTC")
    if not expected.equals(pd.DatetimeIndex(utc)):
        raise ValueError(f"{site_id}: nonhourly, incomplete or unordered UTC input")
    year = utc.dt.tz_convert(zone).dt.year.to_numpy()
    pv = df.pv_factor.to_numpy()
    wind = df.wind_speed_100m_ms.to_numpy()
    if not (np.isfinite(pv).all() and np.isfinite(wind).all()
            and min(pv.min(), wind.min()) >= 0):
        raise ValueError(f"{site_id}: bad weather")
    cf = np.clip((wind**3 - 3**3) / (12**3 - 3**3), 0., 1.)
    cf[wind >= 25] = 0.
    train = (year >= 2006) & (year <= 2014)
    if train.sum() != (9 * 365 + 2) * 24:
        raise ValueError("Incomplete local training period")
    means = pv[train].mean(), cf[train].mean()
    if min(means) <= 0:
        raise ValueError("Missing training resource")
    annual = {}
    for y in YEARS:
        take = year == y
        if take.sum() != 8760:
            raise ValueError(f"{site_id}: incomplete local year {y}")
        annual[y] = (pv[take], cf[take])
    return zone, means, annual


def generation(site_id, year, feed):
    zone, (pv_mean, wind_mean), annual = profiles(site_id)
    pv, cf = annual[year]
    # Old public design: equal energy shares, 1.5 times electrolysis + auxiliaries.
    e = SEC * feed / 1000.
    scale = (e + AUX) / e
    pv_mw = .75 * e / pv_mean * scale
    wind_mw = .75 * e / wind_mean * scale
    return pv_mw * pv + wind_mw * cf, dict(
        timezone=zone, pv_mean_train=pv_mean, wind_mean_train=wind_mean,
        pv_mw=pv_mw, wind_mw=wind_mw, electrolyser_mw=3*e, feed_kg_h=feed)


@lru_cache(maxsize=4)
def matrix(n, slow, lower):
    # Unknowns: end-of-hour H, A, and the scalar B. D includes hour 0 minus n-1.
    eye = sparse.eye(n, format="csr")
    d = eye - eye[np.arange(-1, n-1)]
    z = sparse.csr_matrix((n, 1))
    # Net injection = DH, synthesis = 1+DA, electrolysis = 1+DA+DH.
    rows = [[d, None, z], [-d, None, z], [None, d, z], [None, -d, z],
            [d, d, z], [None, eye, -np.ones((n, 1))]]
    if lower:  # Otherwise electrolysis >= L-W >= 0 is automatic.
        rows.append([-d, -d, z])
    if slow:
        dd = d @ d
        rows.extend([[None, dd, z], [None, -dd, z]])
    return sparse.bmat(rows, format="csc")


def peak(v):
    return float(np.max(np.abs(v)))


def excess(*args):
    return max(0., *(float(np.max(a)) for a in args))


def audit(x, R, L, S, I, W, ramp, feed):
    n = len(R)
    H, A, B = x[:n], x[n:2*n], x[-1]
    dH = H - np.roll(H, 1)
    q = 1. + A - np.roll(A, 1)
    charge, draw = np.maximum(dH, 0.), np.maximum(-dH, 0.)
    kg = (q + charge - draw) * feed
    power = kg * SEC / 1000.
    aux = AUX*q + COMP*charge*feed/1000.
    grid = np.maximum(0., power + aux - R)
    spill = np.maximum(0., R - power - aux)
    ramped = q - np.roll(q, 1)
    h2 = kg + feed*draw - feed*(q + charge)
    hs = feed*(H - np.roll(H, 1) - charge + draw)
    product_error = A - np.roll(A, 1) - q + 1.
    energy = power + aux + spill - R - grid
    constraints = dict(
        h2_mass_kg=peak(h2), h2_stock_kg=peak(hs), product_mass_t=peak(product_error),
        energy_mw=peak(energy), stock_violation=excess(-H, H-S, -A, A-B, -B),
        flow_violation=excess(-charge, -draw, charge-I, draw-W),
        synthesis_violation=excess(L-q, q-Q),
        electrolysis_violation_mw=excess(-power, power-R, power-3*feed*SEC/1000.),
        grid_violation_mw=excess(-grid, grid-GRID, grid-aux, -spill),
        ramp_violation=excess(np.abs(ramped)-ramp) if ramp else 0.,
        b_gap_h=abs(B-np.ptp(A)))
    hourly = max(constraints.values())
    annual = max(abs(q.sum()-n), abs(kg.sum()/feed-n), abs(charge.sum()-draw.sum()))
    return dict(**constraints, max_hourly_residual=hourly, annual_residual_h=annual,
                max_residual=max(hourly, annual), audit_pass=max(hourly, annual) <= TOL,
                H_min=H.min(), H_max=H.max(), A_min=A.min(), A_max=A.max(),
                q_min=q.min(), q_max=q.max(), I_peak=charge.max(), W_peak=draw.max(),
                max_ramp=peak(ramped), wrap_ramp=abs(ramped[0]), grid_peak_mw=grid.max(),
                electrolysis_peak_mw=power.max(), grid_mwh=grid.sum(), spill_mwh=spill.sum(),
                charge_h=charge.sum(), discharge_h=draw.sum(), production_t=q.sum())


def solve(case, feed=FEED, rate_model=None):
    site, year, L, S, I, W, ramp = case
    R, info = generation(site, year, feed)
    n = len(R)
    # Even if all possible H2 production is injected, auxiliary power fits
    # inside the grid cap. Thus R alone restricts electrolysis in this LP.
    aux_max = Q*AUX + 3*COMP*feed/1000.
    if aux_max > GRID or I > 3:
        raise ValueError("Compact power projection is invalid")
    upper = np.minimum(3., R / (feed*SEC/1000.))
    one = np.ones(n)
    rhs = [I*one, W*one, (Q-1)*one, (1-L)*one, upper-1, 0.*one]
    if W > L:
        rhs.append(one)
    if ramp:
        rhs.extend([ramp*one, ramp*one])
    M = matrix(n, bool(ramp), W > L)
    if rate_model is not None:
        # Replace just the first 2n gas-flow rows. The compact power projection
        # applies to any rate model tighter than the constant ratings.
        rates, rhs[0], rhs[1] = rate_model.rows(n, S, I, W)
        M = sparse.vstack([rates, M[2*n:]], format="csc")
    rhs = np.concatenate(rhs)
    c = np.zeros(2*n+1)
    c[-1] = 1.
    bounds = np.zeros((len(c), 2))
    bounds[:n, 1], bounds[n:, 1] = S, np.inf
    start = perf_counter()
    with warnings.catch_warnings():
        # SciPy forwards the native HiGHS thread option with this warning.
        warnings.filterwarnings("ignore", "Unrecognized options detected: .*threads",
                                category=OptimizeWarning)
        sol = linprog(c, A_ub=M, b_ub=rhs, bounds=bounds, method="highs-ds",
                      options={"threads": 1, "primal_feasibility_tolerance": 1e-8,
                               "dual_feasibility_tolerance": 1e-8})
    state = {0: "optimal", 1: "limit", 2: "infeasible", 3: "unbounded", 4: "error"}
    out = dict(zip(KEYS, case[:6]))
    out.update(ramp=ramp, B=sol.fun, status=state.get(sol.status, "unknown"),
               status_code=sol.status, seconds=perf_counter()-start, nit=sol.nit,
               n_hours=n, solver="scipy-highs-ds", scipy_version=scipy.__version__,
               message=sol.message, aux_max_mw=aux_max, renewable_mwh=R.sum(), **info)
    if sol.success:
        out.update(audit(sol.x, R, L, S, I, W, ramp, feed))
        if rate_model is not None:
            out.update(rate_model.check(sol.x[:n], S, I, W))
            out["max_hourly_residual"] = max(out["max_hourly_residual"], out["rate_violation"])
            out["max_residual"] = max(out["max_residual"], out["rate_violation"])
        out["matrix_violation"] = excess(M @ sol.x - rhs)
        out["max_residual"] = max(out["max_residual"], out["matrix_violation"])
        out["audit_pass"] = out["max_residual"] <= TOL
    return out


def cases():
    for site, y, L in product(SITES, YEARS, (.6, .9)):
        for S, I, W in DESIGNS:
            yield site, y, L, S, I, W, 0.
            if S == 240 and W == 1:
                yield site, y, L, S, I, W, .045


def matched(case):
    return solve(case, feed=LEGACY_FEED)


def save_results(df, filename):
    # Shortest round-trip decimal strings keep e.g. 0.045 and 0.6 usable as
    # exact join keys even in readers with limited input decimal precision.
    df.to_csv(RESULTS / filename, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--pilot", action="store_true", help="two test solves, no output files")
    parser.add_argument("--reuse-primary", action="store_true",
                        help="reuse a completed 177.55 batch and rerun the legacy precision check")
    args = parser.parse_args()
    jobs = list(cases())
    if args.pilot:
        jobs = [k for k in jobs if k[:5] == ("spain_huelva", 2019, .9, 240, .5)]
    start = perf_counter()
    keys = KEYS + ["ramp"]
    def batch(fn):
        rows = []
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            for i, row in enumerate(pool.map(fn, jobs), 1):
                rows.append(row)
                if args.pilot or i % 10 == 0 or i == len(jobs):
                    print(fn.__name__, i, "of", len(jobs), round(perf_counter()-start, 2), "s",
                          row["status"], row["B"], flush=True)
        return pd.DataFrame(rows)

    if args.pilot:
        batch(solve)
        return
    path = RESULTS / "lp.csv"
    if args.reuse_primary:
        df = pd.read_csv(path, float_precision="round_trip")
        df = df.loc[:, ~df.columns.str.startswith("legacy_")]
        df = df.drop(columns=["grid_B", "grid_state", "grid_abs_error_h",
                              "grid_status_match", "grid_pass"], errors="ignore")
        if not df.feed_kg_h.eq(FEED).all():
            raise ValueError("Incompatible primary run")
    else:
        df = batch(solve)
    if len(df) != 126 or set(df[keys].itertuples(index=False, name=None)) != set(jobs):
        raise ValueError("Incomplete case grid")
    second = batch(matched)
    df = df.merge(second.rename(columns={k: "legacy_"+k for k in second if k not in keys}),
                  on=keys, validate="1:1")
    # Independent comparison only after the two LP runs, never as input to either.
    grid = pd.read_csv(RESULTS / "grid.csv", float_precision="round_trip")
    grid = grid[grid.block.eq("base")].rename(columns={"site":"site_id",
                                                      "B":"grid_B", "state":"grid_state"})
    grid["ramp"] = 0.
    df = df.merge(grid[keys+["grid_B", "grid_state"]], how="left", on=keys, validate="1:1")
    base = df.ramp.eq(0)
    if not df.grid_B.notna().equals(base):
        raise ValueError("Wrong set of grid matches")
    expected = np.where(np.isfinite(df.grid_B), "optimal", "infeasible")
    for pre in ("", "legacy_"):
        agrees = df[pre+"status"].eq(expected)
        df[pre+"grid_status_match"] = agrees.where(base)
        err = (df[pre+"B"] - df.grid_B).abs().where(base & np.isfinite(df.grid_B))
        df[pre+"grid_abs_error_h"] = err
        df[pre+"grid_pass"] = (agrees & (~np.isfinite(df.grid_B) | (err <= 1e-4))).where(base)
        print(pre, "status mismatches", (~agrees[base]).sum(), "max error", err.max(),
              "beyond tolerance", (err > 1e-4).sum(), "max residual", df[pre+"max_residual"].max())
    save_results(df, "lp.csv")
    print(df.groupby(["ramp", "status"]).size())
    for run in (df, second):
        if not run.status.isin(["optimal", "infeasible"]).all() or not run.loc[
                run.status == "optimal", "audit_pass"].eq(True).all():
            raise RuntimeError("Inspect solver statuses or residuals in lp.csv")
    if not df.loc[base, "legacy_grid_pass"].all():
        raise RuntimeError("Mismatch under matched legacy sizing")


if __name__ == "__main__":
    main()
