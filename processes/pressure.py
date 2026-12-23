"""Inventory-dependent rate stress test. Run after lp_check.py using python -B.
This linear derating assumption does not simulate gas pressure or well physics.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import lp_check as lp
import numpy as np
import pandas as pd
from scipy import sparse


class InventoryRates:
    """s is end-of-hour stock. Row zero uses the previous December's final hour."""

    @staticmethod
    def rows(n, S, I, W):
        now = sparse.eye(n, format="csr")
        prior = now[np.arange(-1, n-1)]
        # DH <= I - I H_prev/(2S), -DH <= W/2 + W H_prev/(2S).
        up = now - (1 - I/(2*S))*prior
        down = -now + (1 - W/(2*S))*prior
        coeff = sparse.vstack([up, down])
        return (sparse.hstack([coeff, sparse.csr_matrix((2*n, n+1))], format="csr"),
                np.full(n, I), np.full(n, .5*W))

    @staticmethod
    def check(H, S, I, W):
        # Direct evaluation on reconstructed flows, independent of matrix entries.
        previous = np.concatenate(([H[-1]], H[:-1]))
        delta = H - previous
        injection = np.maximum(0., delta)
        withdrawal = np.maximum(0., -delta)
        cap_i = I*(1. - .5*previous/S)
        cap_w = W*(.5 + .5*previous/S)
        slack_i = cap_i - injection
        slack_w = cap_w - withdrawal
        return dict(injection_violation=lp.excess(-slack_i),
                    withdrawal_violation=lp.excess(-slack_w),
                    rate_violation=lp.excess(-slack_i, -slack_w),
                    wrap_rate_violation=lp.excess(-slack_i[0], -slack_w[0]),
                    min_injection_slack=slack_i.min(), min_withdrawal_slack=slack_w.min(),
                    max_injection_ratio=(injection/cap_i).max(),
                    max_withdrawal_ratio=(withdrawal/cap_w).max(),
                    wrap_H_prior=previous[0], wrap_dH=delta[0],
                    wrap_I_limit=cap_i[0], wrap_W_limit=cap_w[0])


def solve(case):
    return lp.solve(case, rate_model=InventoryRates)


def add_floor_checks(df):
    """Independent necessary condition, without ramp, product or cycle constraints.

    Start full. For any reachable prior stock s <= U, each upper bound on the
    next stock is increasing in s (I <= 2S), as is the withdrawal limit.
    Failure even at U rules out this design. Survival does not prove feasibility.
    """
    records = []
    for site, y, L, S, I, W in df[lp.KEYS].drop_duplicates().itertuples(index=False, name=None):
        if I > 2*S:
            raise ValueError("Non-monotone upper bound")
        R, _ = lp.generation(site, y, lp.FEED)
        U = float(S)
        rec = dict(zip(lp.KEYS, (site, y, L, S, I, W)))
        rec["floor_excluded"] = False
        for t, p in enumerate(np.minimum(3., R / (lp.SEC*lp.FEED/1000.))):
            available = min(U, W*(.5 + .5*U/S))
            gap = L - p - available
            if gap > lp.TOL:
                rec.update(floor_excluded=True, floor_hour_0based=t, floor_H_prior_upper=U,
                           floor_max_p=p, floor_max_draw=available, floor_gap=gap)
                break
            U = min(S, U + min(p-L, I*(1-.5*U/S)))
        records.append(rec)
    return df.merge(pd.DataFrame(records), on=lp.KEYS, how="left", validate="m:1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    jobs = [k for k in lp.cases() if k[3] == 240 and k[5] == 1.]
    if len(set(jobs)) != 72 or len(jobs) != 72:
        raise ValueError("Expected 36 pairs")
    start = perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(solve, jobs), 1):
            rows.append(row)
            if i % 8 == 0:
                print(i, "of", len(jobs), round(perf_counter()-start, 2), "s",
                      row["status"], row["B"], flush=True)
    df = pd.DataFrame(rows)
    # Match the requested 177.55 kg/h run, with exactly the same annual input.
    base = pd.read_csv(lp.RESULTS / "lp.csv", float_precision="round_trip")
    key = lp.KEYS + ["ramp"]
    cols = ["status", "B", "renewable_mwh", "feed_kg_h"]
    df = df.merge(base[key+cols], on=key, how="left", validate="1:1",
                  suffixes=("", "_constant"))
    if not (df.feed_kg_h.eq(df.feed_kg_h_constant).all() and
            np.allclose(df.renewable_mwh, df.renewable_mwh_constant, atol=1e-8, rtol=0)):
        raise ValueError("Unmatched input or feed")
    df["delta_B_rate_h"] = df.B - df.B_constant
    df["lost_to_rate"] = df.status_constant.eq("optimal") & df.status.eq("infeasible")
    plain = df[df.ramp.eq(0)][lp.KEYS+["status", "B"]]
    df = df.merge(plain, on=lp.KEYS, how="left", validate="m:1", suffixes=("", "_no_ramp"))
    slow = df.ramp.gt(0)
    df["delta_B_ramp_h"] = (df.B - df.B_no_ramp).where(slow)
    df["lost_to_ramp"] = (df.status_no_ramp.eq("optimal") &
                          df.status.eq("infeasible")).where(slow)
    feasible = df.status.eq("optimal")
    df["nested_pass"] = (~feasible | (
        df.status_constant.eq("optimal") & (df.B >= df.B_constant - lp.TOL) &
        df.status_no_ramp.eq("optimal") & (df.B >= df.B_no_ramp - lp.TOL)))
    df = add_floor_checks(df)
    lp.save_results(df, "pressure.csv")
    if (df.floor_excluded & df.status.ne("infeasible")).any():
        raise RuntimeError("Independent floor check contradicts a solve")
    print(df.groupby(["ramp", "status"]).size())
    print("Maximum rate violation", df.rate_violation.max(),
          "maximum residual", df.max_residual.max())
    if (not df.status.isin(["optimal", "infeasible"]).all() or
            not df.loc[feasible, "audit_pass"].eq(True).all() or not df.nested_pass.all()):
        raise RuntimeError("Inspect pressure.csv for failed checks")


if __name__ == "__main__":
    main()
