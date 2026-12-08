r"""Calibration of the differential tests and of the kinase tests.

The calibration numbers in ``docs/modules/stats/index.md``,
``docs/modules/enrichment/ksea.md`` and ``docs/design/assessment_2026-12.md``
come from this script.  Three experiments::

    # 1. Differential tests on simulated data with missing values: the level
    #    when nothing differs, and true / false discoveries with 10 % changed
    #    sites.  Every scenario, 10 repetitions each:
    python docs/benchmark/calibration_benchmark.py de-sim out.json

    # 2. The kinase test (ULM, t-test of the score) on simulated correlated
    #    substrate sets, one design per call:
    python docs/benchmark/calibration_benchmark.py kinase-sim n4.json \
        --n-per-group 4 --effect 0.8 --repetitions 100
    python docs/benchmark/calibration_benchmark.py kinase-sim n6.json \
        --n-per-group 6 --effect 0.6 --repetitions 60
    python docs/benchmark/calibration_benchmark.py kinase-sim n10.json \
        --n-per-group 10 --effect 0.5 --repetitions 60

    # 3. Null comparisons in a cohort of your own: the units (patients, animals)
    #    of ONE level of a grouping column are split at random into two halves,
    #    so that nothing differs but the real correlation structure is kept.
    #    Differential tests, 12 splits per level:
    python docs/benchmark/calibration_benchmark.py null-splits cohort.h5ad out.json \
        --group-column disease --unit-column patient --covariate region
    #    The kinase test as well, on every split:
    python docs/benchmark/calibration_benchmark.py null-splits cohort.h5ad out.json \
        --group-column disease --unit-column patient --covariate region \
        --max-splits 1000 --network ks_network.parquet

    # 4. The Kinase Library's motif enrichment (kinase_mea) on null comparisons:
    #    the samples (or units) of one level split into two halves, every
    #    split up to --max-splits; needs kinase-library and the windows of
    #    ap.add_kinase_windows in var["kinase_sequence"]:
    python docs/benchmark/calibration_benchmark.py mea-null sites.h5ad out.json \
        --group-column condition --max-splits 35

``null-splits`` and ``mea-null`` read local files and make no network request.
``--network`` is a parquet with ``source`` / ``target`` / ``weight`` columns,
for example a cached OmniPath table.

Seeds are fixed: a rerun on the same installation gives the same numbers.  Run
times on a laptop: ``de-sim`` about 40 minutes, ``kinase-sim`` 5 to 15 minutes
per design, ``null-splits`` about 10 seconds per split for the differential
tests and a second more with the kinase test, ``mea-null`` about 15 seconds
per split for 5,500 sites.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

import alphaphos as ap
from alphaphos.enrichment import kinase_activity
from alphaphos.stats.linear_model_observed import (
    fit_contrasts_observed,
    fit_prior_observed,
    moderated_t_test_observed,
)

LAYER = "intensity_log2"
ALPHAS = (0.05, 0.01, 0.001)


def summarise(p: np.ndarray) -> dict:
    p = p[np.isfinite(p)]
    out = {"n": int(p.size)}
    for a in ALPHAS:
        out[f"fpr@{a}"] = float(np.mean(p < a)) if p.size else float("nan")
    return out


def make_adata(Y: np.ndarray, obs: pd.DataFrame) -> ad.AnnData:
    a = ad.AnnData(X=np.nan_to_num(Y), obs=obs.copy())
    a.var_names = [f"P{i:05d}|G{i}|S1|M1" for i in range(Y.shape[1])]
    a.layers[LAYER] = Y.copy()
    return a


# ---------------------------------------------------------------------------
# 1. Differential tests on simulated data
# ---------------------------------------------------------------------------


def simulate_sites(
    rng, *, n_per_group, n_features, mnar, mcar, mnar_shift=0.0, effect_frac=0.0, effect=1.0
):
    """Two groups; variance falls with intensity; values go missing by intensity and at random.

    ``mnar_shift`` moves the detection limit of the treatment group up by that many log2
    units: this group then loses more of its low values than the control group.
    """
    base = rng.normal(20.0, 2.0, size=n_features)
    prior_variance = 0.1 * np.exp(-0.2 * (base - 20.0))
    variance = prior_variance * 5.0 / rng.chisquare(5.0, size=n_features)
    group = np.repeat([0, 1], n_per_group)
    Y = base + rng.normal(size=(group.size, n_features)) * np.sqrt(variance)
    truth = np.zeros(n_features, dtype=bool)
    if effect_frac:
        truth[rng.choice(n_features, size=int(effect_frac * n_features), replace=False)] = True
        sign = rng.choice([-1.0, 1.0], size=int(truth.sum()))
        Y[np.ix_(group == 1, np.flatnonzero(truth))] += sign * effect
    if mnar:
        limit = 18.5 + mnar_shift * (group == 1)[:, None]
        Y[rng.random(Y.shape) < 1.0 / (1.0 + np.exp(1.5 * (Y - limit)))] = np.nan
    if mcar:
        Y[rng.random(Y.shape) < mcar] = np.nan
    obs = pd.DataFrame(
        {"condition": np.where(group == 1, "trt", "ctrl")},
        index=[f"s{i}" for i in range(group.size)],
    )
    return Y, obs, truth


def de_methods(Y: np.ndarray, obs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Every analysis returns a table with p_value / fdr indexed like the features."""
    a = make_adata(Y, obs)
    out: dict[str, pd.DataFrame] = {}
    kw = {"condition_column": "condition", "contrasts": ("trt", "ctrl")}
    for m in (1, 2, 3):
        if m <= (obs["condition"] == "trt").sum():
            out[f"observed_min{m}"] = ap.diff_exp(a, min_obs_per_group=m, **kw)

    # The estimators of the variance prior under unequal df, at 2 values per group.
    group = (obs["condition"] == "trt").to_numpy()
    Ym = Y.copy()
    for g in (group, ~group):
        sparse = np.isfinite(Y[g]).sum(0) < 2
        Ym[np.ix_(g, sparse)] = np.nan
    fit = fit_contrasts_observed(Ym, np.eye(2)[group.astype(int)], np.array([[-1.0], [1.0]]))
    for method in ("moments", "ml"):
        for trend in (False, True):
            prior = fit_prior_observed(fit, trend=trend, method=method)
            t = moderated_t_test_observed(fit, prior=prior, min_df_residual=1)["contrast_0"]
            t.index = a.var_names
            out[f"observed_min2_{method}_{'trend' if trend else 'const'}"] = t

    # Impute the sites that are at least 70 % valid in one group, then test.
    f = ap.filter_by_completeness(
        a, min_valid_frac=0.7, group_column="condition", keep_strategy="any", layer=LAYER
    )
    imp = ap.impute_hybrid(f.copy(), layer=LAYER)
    out["impute_hybrid_70any"] = ap.diff_exp(imp, **kw).reindex(a.var_names)
    imp = ap.impute_knn_site_based(f.copy(), layer=LAYER)
    out["impute_knn_70any"] = ap.diff_exp(imp, **kw).reindex(a.var_names)

    # What diff_exp_limma_observed_only did (removed in 0.25.2): keep the sites
    # seen at least 3 times in both groups, impute their gaps or not, test.
    min_obs = min(3, int(group.sum()))
    on_off = ap.on_off_detection(
        a,
        condition_column="condition",
        comparison=("trt", "ctrl"),
        min_observed_per_group=min_obs,
        layer=LAYER,
    )
    both = a[:, on_off.index[on_off["call"] == "both"]].copy()
    for imputer in ("hybrid", None):
        sub = ap.impute_hybrid(both.copy(), layer=LAYER) if imputer == "hybrid" else both
        res = ap.diff_exp(sub, min_obs_per_group=min_obs, **kw)
        out[f"observed_only_{imputer}"] = res.reindex(a.var_names)
    return out


DE_SCENARIOS = {
    "n3_mnar_mcar": {"n_per_group": 3, "mnar": True, "mcar": 0.10},
    "n4_mnar_mcar": {"n_per_group": 4, "mnar": True, "mcar": 0.10},
    "n6_mnar_mcar": {"n_per_group": 6, "mnar": True, "mcar": 0.10},
    "n6_mcar30": {"n_per_group": 6, "mnar": False, "mcar": 0.30},
    "n10_mnar_mcar": {"n_per_group": 10, "mnar": True, "mcar": 0.10},
    "n6_mcar60": {"n_per_group": 6, "mnar": False, "mcar": 0.60},
    "n3_detection_limit_differs": {"n_per_group": 3, "mnar": True, "mcar": 0.10, "mnar_shift": 1.0},
    "n6_detection_limit_differs": {"n_per_group": 6, "mnar": True, "mcar": 0.10, "mnar_shift": 1.0},
    "n40_detection_limit_differs": {
        "n_per_group": 40,
        "mnar": True,
        "mcar": 0.10,
        "mnar_shift": 1.0,
    },
}


def run_de_sim(
    out_path: str, n_reps: int, scenarios: list[str] | None = None, n_features: int = 6000
) -> None:
    results: dict = {}
    for name in scenarios or DE_SCENARIOS:
        spec = DE_SCENARIOS[name]
        t0 = time.time()
        null_p: dict[str, list] = {}
        power: dict[str, dict] = {}
        miss = []
        for rep in range(n_reps):
            rng = np.random.default_rng(1000 + rep)
            Y, obs, _ = simulate_sites(rng, n_features=n_features, **spec)
            miss.append(float(np.isnan(Y).mean()))
            for m, table in de_methods(Y, obs).items():
                null_p.setdefault(m, []).append(table["p_value"].to_numpy())
            # the same design with 10 % true effects of one log2 unit
            rng = np.random.default_rng(5000 + rep)
            Y, obs, truth = simulate_sites(
                rng, n_features=n_features, effect_frac=0.10, effect=1.0, **spec
            )
            for m, table in de_methods(Y, obs).items():
                called = (table["fdr"] < 0.05).to_numpy()
                agg = power.setdefault(m, {"tp": 0, "fp": 0, "true": 0})
                agg["tp"] += int((called & truth).sum())
                agg["fp"] += int((called & ~truth).sum())
                agg["true"] += int(truth.sum())
        res = {"missing_fraction": float(np.mean(miss)), "methods": {}}
        for m, plist in null_p.items():
            s = summarise(np.concatenate(plist))
            s["n_tested_per_rep"] = s.pop("n") / n_reps
            calls = power[m]["tp"] + power[m]["fp"]
            s["power_tp_per_rep"] = power[m]["tp"] / n_reps
            s["power_sensitivity"] = power[m]["tp"] / max(power[m]["true"], 1)
            s["power_fdp"] = power[m]["fp"] / calls if calls else float("nan")
            res["methods"][m] = s
        results[name] = res
        print(f"== {name}: missing {res['missing_fraction']:.2f} ({time.time() - t0:.0f}s)")
        print(pd.DataFrame(res["methods"]).T.round(4).to_string(), flush=True)
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=1)


# ---------------------------------------------------------------------------
# 2. Kinase tests on simulated substrate sets
# ---------------------------------------------------------------------------

SET_SIZES = np.array([5, 8, 12, 20, 40, 80])


def simulate_kinases(
    seed, *, n_per_group=6, n_sites=4000, n_kinases=60, n_true=0, effect=0.0, missing=0.3
):
    """Kinases with 5-80 substrates and within-set correlation 0-0.5, plus one broad factor."""
    rng = np.random.default_rng(seed)
    n = 2 * n_per_group
    obs = pd.DataFrame(
        {"cond": ["case"] * n_per_group + ["ctrl"] * n_per_group},
        index=[f"s{i}" for i in range(n)],
    )
    sd = np.exp(rng.normal(np.log(0.5), 0.3, size=n_sites))
    X = 20 + rng.normal(size=n_sites) * 1.5 + rng.normal(size=(n, n_sites)) * sd
    broad = rng.random(n_sites) < 0.33
    X[:, broad] += rng.normal(size=(n, 1)) * 0.2 * rng.choice([-1.0, 1.0], size=int(broad.sum()))
    names = [f"P{i:05d}|G{i}|S{i + 1}|M1" for i in range(n_sites)]
    ids = [f"P{i:05d}_S{i + 1}" for i in range(n_sites)]
    sizes = rng.choice(SET_SIZES, size=n_kinases)
    rhos = rng.uniform(0.0, 0.5, size=n_kinases)
    src, tgt, start = [], [], 0
    for k in range(n_kinases):
        members = np.arange(start, start + sizes[k])
        start += sizes[k]
        X[:, members] += rng.normal(size=(n, 1)) * sd[members] * np.sqrt(rhos[k] / (1 - rhos[k]))
        src += [f"K{k:02d}"] * sizes[k]
        tgt += [ids[m] for m in members]
        if k < n_true:
            X[:n_per_group, members] += effect
    if missing:
        X[rng.random(X.shape) < missing] = np.nan
    a = ad.AnnData(X=np.nan_to_num(X), obs=obs)
    a.var_names = names
    a.layers[LAYER] = X
    return a, pd.DataFrame({"source": src, "target": tgt, "weight": 1.0})


KINASE_TESTS = (("plain", "p_value", "fdr"),)


def _kinase_tables(
    a, net, *, condition_column: str, contrast: tuple[str, str], covariates=None
) -> dict[str, pd.DataFrame]:
    """The kinase test of alphaPhos: ULM on the t-statistics of one contrast."""
    result = ap.diff_exp(
        a, condition_column=condition_column, contrasts=contrast, covariates=covariates
    )
    return {"plain": kinase_activity(result, network=net)}


def run_kinase_sim(out_path: str, n_per_group: int, effect: float, n_reps: int) -> None:
    t0 = time.time()
    n_true = 5
    p_null = {name: [] for name, _, _ in KINASE_TESTS}
    any_hit = dict.fromkeys(p_null, 0)
    fdp = {name: [] for name in p_null}
    tpr = {name: [] for name in p_null}
    for seed in range(n_reps):
        kw = {"condition_column": "cond", "contrast": ("case", "ctrl")}
        tables = _kinase_tables(*simulate_kinases(seed, n_per_group=n_per_group), **kw)
        for name, p_col, q_col in KINASE_TESTS:
            p_null[name].append(tables[name][p_col].to_numpy())
            any_hit[name] += int((tables[name][q_col] < 0.05).any())
        a, net = simulate_kinases(
            1000 + seed, n_per_group=n_per_group, n_true=n_true, effect=effect
        )
        tables = _kinase_tables(a, net, **kw)
        responding = [f"K{k:02d}" for k in range(n_true)]
        for name, _, q_col in KINASE_TESTS:
            true = tables[name]["kinase"].isin(responding).to_numpy()
            hit = (tables[name][q_col] < 0.05).to_numpy()
            fdp[name].append(float((hit & ~true).sum() / max(hit.sum(), 1)))
            tpr[name].append(float((hit & true).sum() / n_true))
    res = {
        "n_per_group": n_per_group,
        "effect": effect,
        "repetitions": n_reps,
        "wall_s": round(time.time() - t0, 1),
    }
    for name in p_null:
        p = np.concatenate(p_null[name])
        p = p[np.isfinite(p)]
        res[name] = {
            "p05": float(np.mean(p < 0.05)),
            "p01": float(np.mean(p < 0.01)),
            "p001": float(np.mean(p < 0.001)),
            "null_runs_with_hit": any_hit[name] / n_reps,
            "false_among_hits": float(np.mean(fdp[name])),
            "power": float(np.mean(tpr[name])),
        }
    with open(out_path, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------
# 3. Null comparisons in a real cohort
# ---------------------------------------------------------------------------


def half_splits(units: list[str], max_splits: int | None, rng) -> list[tuple[str, ...]]:
    """Distinct half / half splits of the units (a split and its complement count once)."""
    k = len(units) // 2
    combos = list(itertools.combinations(units, k))
    if len(units) % 2 == 0:
        combos = [c for c in combos if units[0] in c]
    if max_splits is not None and len(combos) > max_splits:
        idx = rng.choice(len(combos), size=max_splits, replace=False)
        combos = [combos[i] for i in sorted(idx)]
    return combos


def aggregate_units(sub: ad.AnnData, unit_column: str, covariates: list[str]) -> ad.AnnData:
    """One row per unit: mean of its observed values, after centring the covariate levels."""
    Y = np.asarray(sub.layers[LAYER], dtype=float)
    Z = Y.copy()
    units = sub.obs[unit_column].astype(str).to_numpy()
    uniq = sorted(set(units))
    with warnings.catch_warnings():
        # A feature without a value in a unit or a covariate level has no mean there.
        warnings.simplefilter("ignore", RuntimeWarning)
        if covariates:
            cell = sub.obs[covariates].astype(str).agg("|".join, axis=1).to_numpy()
            grand = np.nanmean(Y, axis=0)
            for level in np.unique(cell):
                rows = cell == level
                shift = np.nanmean(Y[rows], axis=0) - grand
                Z[rows] -= np.where(np.isfinite(shift), shift, 0.0)
        M = np.stack([np.nanmean(Z[units == u], axis=0) for u in uniq])
    out = ad.AnnData(X=np.nan_to_num(M), obs=pd.DataFrame({unit_column: uniq}, index=uniq))
    out.var_names = sub.var_names
    out.layers[LAYER] = M
    return out


def run_null_splits(args: argparse.Namespace) -> None:
    full = ad.read_h5ad(args.h5ad)
    network = pd.read_parquet(args.network) if args.network else None
    covariates = list(args.covariate or [])
    groups = full.obs[args.group_column].astype(str)
    levels = args.levels or sorted(groups.unique())
    rng = np.random.default_rng(0)
    pooled: dict[str, list] = {}
    kinase_p: dict[str, list] = {}
    rows = []
    t_start = time.time()
    for level in levels:
        sub = full[(groups == level).to_numpy()].copy()
        for column in covariates:
            sub.obs[column] = sub.obs[column].astype(str)
        units = sorted(sub.obs[args.unit_column].astype(str).unique())
        combos = half_splits(units, args.max_splits, rng)
        dense = np.isfinite(np.asarray(sub.layers[LAYER], dtype=float)).mean(axis=0) >= 0.5
        print(
            f"{level}: {sub.n_obs} samples, {len(units)} units, {len(combos)} splits, "
            f"{int(dense.sum())} features observed in at least half of the samples",
            flush=True,
        )
        imputed = ap.impute_hybrid(sub[:, dense].copy(), layer=LAYER)
        aggregate = aggregate_units(sub, args.unit_column, covariates)
        for combo in combos:
            in_b = sub.obs[args.unit_column].astype(str).isin(combo).to_numpy()
            sub.obs["pseudo"] = np.where(in_b, "b", "a")
            imputed.obs["pseudo"] = sub.obs["pseudo"].to_numpy()
            aggregate.obs["pseudo"] = np.where(
                aggregate.obs[args.unit_column].isin(combo), "b", "a"
            )
            kw = {"condition_column": "pseudo", "contrasts": [("b", "a")], "covariates": covariates}
            block = {"block_column": args.unit_column, "block_model": "random"}
            tables = {
                "samples_independent": ap.diff_exp(sub, **kw)["b_vs_a"],
                "random_block": ap.diff_exp(sub, **block, **kw)["b_vs_a"],
                "samples_independent_imputed_dense": ap.diff_exp(imputed, **kw)["b_vs_a"].reindex(
                    sub.var_names
                ),
                "one_value_per_unit": ap.diff_exp(
                    aggregate, condition_column="pseudo", contrasts=("b", "a")
                ),
            }
            for name in ("samples_independent", "random_block", "one_value_per_unit"):
                restricted = tables[name][["p_value"]].copy()
                restricted.loc[~dense, "p_value"] = np.nan
                ok = restricted["p_value"].notna().to_numpy()
                restricted["fdr"] = np.nan
                if ok.any():
                    restricted.loc[ok, "fdr"] = stats.false_discovery_control(
                        restricted.loc[ok, "p_value"].to_numpy(), method="bh"
                    )
                tables[f"{name}_dense"] = restricted
            row = {
                "level": level,
                "block_correlation": tables["random_block"].attrs.get("block_correlation"),
            }
            for name, table in tables.items():
                p = table["p_value"].to_numpy()
                pooled.setdefault(name, []).append(p)
                row[f"{name}_fpr05"] = summarise(p)["fpr@0.05"]
                row[f"{name}_fdr_hits"] = int((table["fdr"] < 0.05).sum())
            if network is not None:
                kinase_kw = {
                    "condition_column": "pseudo",
                    "contrast": ("b", "a"),
                    "covariates": covariates,
                }
                for name, table in _kinase_tables(sub, network, **kinase_kw).items():
                    p_col, q_col = next((p, q) for n, p, q in KINASE_TESTS if n == name)
                    kinase_p.setdefault(name, []).append(table[p_col].to_numpy())
                    row[f"kinase_{name}_any_hit"] = bool((table[q_col] < 0.05).any())
            rows.append(row)
        print(f"  done {level} at {time.time() - t_start:.0f}s", flush=True)

    frame = pd.DataFrame(rows)
    summary = {}
    for name, plist in pooled.items():
        s = summarise(np.concatenate(plist))
        s["n_tested_per_split"] = s.pop("n") / len(plist)
        hits = frame[f"{name}_fdr_hits"].to_numpy()
        s["splits_with_fdr_hits"] = float(np.mean(hits > 0))
        s["max_fdr_hits"] = int(hits.max())
        summary[name] = s
    for name, plist in kinase_p.items():
        s = summarise(np.concatenate(plist))
        s["splits_with_fdr_hits"] = float(frame[f"kinase_{name}_any_hit"].mean())
        summary[f"kinase_{name}"] = s
    print(pd.DataFrame(summary).T.round(4).to_string(), flush=True)
    print(
        "consensus within-unit correlation by level:",
        frame.groupby("level")["block_correlation"].mean().round(3).to_dict(),
    )
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "splits": rows}, fh, indent=1, default=float)


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4. Kinase Library motif enrichment (kinase_mea) on null comparisons
# ---------------------------------------------------------------------------

#: (name, kinase_mea arguments): the default, the default ranked by t, and the
#: percentile >= 90 rule that was alphaPhos's default up to 0.25.4.
MEA_TESTS = (
    ("top_n_log2fc", {"rank_col": "log2fc"}),
    ("top_n_t_stat", {"rank_col": "t_stat"}),
    ("percentile90_log2fc", {"rank_col": "log2fc", "kl_method": "percentile", "kl_thresh": 90}),
)


def _mea_tables(
    table: pd.DataFrame, sequences: pd.Series, *, permutation_num: int, threads: int
) -> dict[str, pd.DataFrame]:
    """The Ser/Thr result of every variant of ``MEA_TESTS`` on one result table."""
    out = {}
    for name, kwargs in MEA_TESTS:
        res = ap.kinase.kinase_mea(
            table,
            sequences,
            kin_types=("ser_thr",),
            permutation_num=permutation_num,
            threads=threads,
            **kwargs,
        )["ser_thr"]
        out[name] = pd.DataFrame(
            {
                "p_value": pd.to_numeric(res["p-value"], errors="coerce"),
                "fdr": pd.to_numeric(res["FDR"], errors="coerce"),
            }
        )
    return out


def run_mea_null(args: argparse.Namespace) -> None:
    full = ad.read_h5ad(args.h5ad)
    if args.sequence_column not in full.var.columns:
        raise SystemExit(
            f"var[{args.sequence_column!r}] is missing: run ap.add_kinase_windows first."
        )
    sequences = full.var[args.sequence_column]
    covariates = list(args.covariate or [])
    groups = full.obs[args.group_column].astype(str)
    levels = args.levels or sorted(groups.unique())
    rng = np.random.default_rng(0)
    rows = []
    t_start = time.time()
    for level in levels:
        sub = full[(groups == level).to_numpy()].copy()
        unit = (
            sub.obs[args.unit_column].astype(str)
            if args.unit_column
            else pd.Series(sub.obs_names.astype(str), index=sub.obs_names)
        )
        combos = half_splits(sorted(unit.unique()), args.max_splits, rng)
        print(
            f"{level}: {sub.n_obs} samples, {unit.nunique()} units, {len(combos)} splits",
            flush=True,
        )
        for combo in combos:
            sub.obs["pseudo"] = np.where(unit.isin(combo).to_numpy(), "b", "a")
            table = ap.diff_exp(
                sub, condition_column="pseudo", contrasts=("b", "a"), covariates=covariates or None
            )
            tables = _mea_tables(
                table, sequences, permutation_num=args.permutations, threads=args.threads
            )
            row = {"level": level, "split": list(combo)}
            for name, res in tables.items():
                row[f"{name}_n"] = len(res)
                row[f"{name}_p05"] = float((res["p_value"] < 0.05).mean())
                row[f"{name}_fdr_hits"] = int((res["fdr"] < 0.05).sum())
            rows.append(row)
        print(f"  done {level} at {time.time() - t_start:.0f}s", flush=True)

    frame = pd.DataFrame(rows)
    summary = {
        name: {
            "kinases": float(frame[f"{name}_n"].median()),
            "share_p_below_0.05": float(frame[f"{name}_p05"].mean()),
            "splits_with_fdr_hits": float((frame[f"{name}_fdr_hits"] > 0).mean()),
            "max_fdr_hits": int(frame[f"{name}_fdr_hits"].max()),
        }
        for name, _ in MEA_TESTS
    }
    print(pd.DataFrame(summary).T.round(4).to_string(), flush=True)
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "splits": rows}, fh, indent=1, default=float)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    de = commands.add_parser("de-sim", help="differential tests on simulated data")
    de.add_argument("out")
    de.add_argument("--repetitions", type=int, default=10)
    de.add_argument("--scenarios", nargs="*", choices=list(DE_SCENARIOS), help="default: all")

    kin = commands.add_parser("kinase-sim", help="kinase tests on simulated substrate sets")
    kin.add_argument("out")
    kin.add_argument("--n-per-group", type=int, default=6)
    kin.add_argument("--effect", type=float, default=0.6)
    kin.add_argument("--repetitions", type=int, default=60)

    real = commands.add_parser("null-splits", help="null comparisons in a real cohort")
    real.add_argument("h5ad")
    real.add_argument("out")
    real.add_argument("--group-column", required=True)
    real.add_argument("--unit-column", required=True)
    real.add_argument("--covariate", action="append")
    real.add_argument("--levels", nargs="*", help="levels to split, in this order (default: all)")
    real.add_argument("--max-splits", type=int, default=12, help="per level")
    real.add_argument("--network", help="parquet with source / target / weight columns")

    mea = commands.add_parser("mea-null", help="kinase_mea on null comparisons")
    mea.add_argument("h5ad")
    mea.add_argument("out")
    mea.add_argument("--group-column", required=True)
    mea.add_argument("--unit-column", help="default: every sample is its own unit")
    mea.add_argument("--covariate", action="append")
    mea.add_argument("--levels", nargs="*", help="levels to split, in this order (default: all)")
    mea.add_argument("--max-splits", type=int, default=35, help="per level")
    mea.add_argument("--sequence-column", default="kinase_sequence")
    mea.add_argument("--permutations", type=int, default=1000)
    mea.add_argument("--threads", type=int, default=1)

    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)
    if args.command == "de-sim":
        run_de_sim(args.out, args.repetitions, args.scenarios)
    elif args.command == "kinase-sim":
        run_kinase_sim(args.out, args.n_per_group, args.effect, args.repetitions)
    elif args.command == "mea-null":
        run_mea_null(args)
    else:
        run_null_splits(args)


if __name__ == "__main__":
    main()
