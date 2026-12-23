# Supplementary File S1

Research software and data, version 2.0.0. [Permanent GitHub snapshot](https://github.com/williamjay1/ammonia-hydrogen-storage-frontier/tree/v2.0.0/processes).

**When Does Ammonia Storage Stop Reducing Required Hydrogen Injection Capacity?**

Junjie Zhang and Siyu Wang

This file accompanies the article. The question is how much working product inventory is needed to attain a chosen hydrogen injection rating at fixed withdrawal, working gas and delivery. MODEL.md describes the inputs, the test, its numerical bounds and the operating assumptions. All input series, scripts, outcome tables and figures used in the article are included here. The computations use public data. No service account or commercial solver is needed.

## Start here

Use the extracted directory as the working directory. File integrity can be checked with Python alone. Use a new Python 3.12 environment to run the calculations.

    python reproduce.py --verify
    python -m pip install -r requirements.txt
    python -B paper_checks.py
    python -B reproduce.py --quick ../ammonia_quick
    python -B reproduce.py --full ../ammonia_full

The first command checks the supplied files against SHA256SUMS. The third checks the reported comparisons from the included results without solving any model. Each of the last two commands requires a different, nonexistent output directory outside this directory. They copy the scripts and inputs, skip the supplied results and create all outputs in that new directory. Keep Python assertions enabled. Both modes use local data only. Software installation may require internet access. Python 3.12.10 and the numerical packages in requirements.txt were used. The plotting environment used NumPy 2.5.3 and pandas 3.0.6 with Matplotlib 3.11.2 and SciencePlots 2.2.2. Arial, Liberation Sans or DejaVu Sans can be used. The supplied plots use Arial.

The quick run computes the chronological and annual grids, operating rules, intervention cases, resource stresses, certificates, independent short sequence tests, injection minima and saturation endpoints. It writes 19 files including checks.json. The full run includes this work plus directed rounding, the independent flows, the annual linear programs, the Polish interval and the figures. It uses up to four concurrent solver processes. Allow substantial extra time for the linear programs. The two optional diagnostics described in MODEL.md are excluded from both modes. The analysis does not read them. Solve time, degenerate flow schedules, compression metadata and font metrics can differ between machines. Compare classes, objective values and material balances before comparing trajectories. The tight solver specific checks in paper_checks.py reproduce the reported numerical precision. On other builds inspect small deviations against the stated physical tolerances.

## What to read

- The title question is answered by results/plateau.csv. Select block base, S 240 and W 1. Pair rows within site across L. Columns I_limit and B_sat give the injection minimum and the first product tank to reach it. B_105 and B_120 give the tank at 105% and 120% of that location's own limiting injection. The outer bounds and the binding constraint are in intervals.csv.
- For a fixed tank use min_I.csv. Rows at tank 24 give eight matched comparisons. At 168 h the transport of stored ammonia through time captures a median of 84.0% of the difference between the two injection limits across eleven matched sites. This calculation uses the high floor limit as its baseline. The calculation uses a different baseline from the comparison at equal tank size.
- Table 1 specifies the designs. Table 2 uses grid.csv and floor.csv. Table 3 uses reference.csv. Table 4 uses plateau.csv and sensitivity.csv. Supplementary site counts, annual comparisons and dimensional conversions are in counts.csv, closure.csv and sites.csv. The floor only gas requirement in min_S.csv does not check the outlet or total production.
- Figure 1 follows the equations. Figures 2 and 3 use sites.csv, plateau.csv and min_I.csv. Figure 4 uses flow_schedule.csv.gz, including the three membership indicators, UTC, generation potential, conversion and closing inventories. Figure 5 uses rules.csv and pressure.csv. The figures directory contains editable SVG, vector PDF and native 1000 dpi PNG files. The plotting script uses the SciencePlots science and nature presets with explicit overrides.
- certificates.csv records the controlling cut, the best single interval bound and entry counts for positive finite designs. network.csv tests both sides of three thresholds. confirm.csv evaluates three perturbations near each central endpoint. The signed gaps there are unsatisfied flow in normalized service hours. The Polish interval ramp results are in window.csv.
- modules.csv and replication.csv recover the earlier module exercise. huelva.csv, huelva2019.csv, cross.csv, reference.csv, ratings.csv and loss.csv vary flow assumptions, feed loss and floor. Only the Spanish example uses the three published or inferred withdrawal scales. derate_bound.csv gives a necessary withdrawal rating for each tested curve. guarantee.csv compares constant extreme ratings. bounded_pairs.csv supplies the directed bounds and the denominators used in the text.
- lp.csv gives 126 annual tank size cases repeated at two molar conversions. pressure.csv adds inventory dependence to 72 annual runs. ramp_I.csv contains 216 independent minimum injection problems. Blank objectives with status infeasible are retained. The four time limited exploratory attempts in longcheck.csv have unknown outcomes.
- The script paper_checks.py provides executable definitions of the pairings, denominators, cut terms and reported percentages. It also checks the fixed tank decisions, classification counts, intervention results, stress table, numerical enclosures, mass and energy residuals, duality and pass counts against the values in the paper.

## Reading the files

All stock values are hours of mean service. I, W and p use mean hydrogen feed as the unit. L is minimum output divided by mean delivery, so L equal to 0.6 means 40% of the 1.5 nameplate. Year 0 denotes a single cyclic path across all evaluation years. Positive years close independently in local time. UTC strings identify interval starts. In threshold files infinity means infeasible. A tank or capacity input of 1000000, or B equal to infinity in ramp_I.csv, requests unrestricted product stock. A ramp input of zero selects unrestricted hourly adjustment. The failure hour and warmup counter in rules.csv start at zero. Mode 0 follows available feed. Mode 1 favors injection. Only feasible designs enter this comparison. Historical filenames are retained for auditability.

## Attribution

The hourly extracts and cluster data are from Wang and Zhang, [Ammonia process flexibility and hydrogen-storage service frontiers, v1.0.1](https://doi.org/10.5281/zenodo.23083434). That archive documents the earlier fixed ratio case. S1 supplies the new results and implementations. The upstream permission notice inputs/DATA_LICENSES.md and inputs/ARCHIVE_LICENSE.txt describe the earlier archive. References there to vendored styles refer to that archive alone. The present code imports SciencePlots as an installed dependency. The upstream licence statements and attribution requirements remain in force for the underlying data. No publisher full texts, company logs or credentials are distributed.

