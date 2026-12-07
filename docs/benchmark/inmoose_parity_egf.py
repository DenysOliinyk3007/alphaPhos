"""Faithfulness of alphaPhos's differential test to inmoose's limma port, on EGF HeLa.

Up to 0.25 the two-group test (``diff_exp_limma``) ran on inmoose
(``lmFit -> contrasts_fit -> eBayes -> topTable``).  Since 0.25.2 every path of
:func:`alphaphos.diff_exp` runs on alphaPhos's own implementation of the same
statistics.  This script fits the same designs with both and reports the
largest differences, so the switch can be checked on real data:

* the EGF HeLa phosphoproteome (3 EGF vs 3 control, two batches), as collapsed
  and filtered by the walkthrough (``egf_collapsed_and_analyzed.h5ad``);
* input A: sites measured in all six samples (no imputed value), pre-ComBat
  layer; input B: all sites of the imputed matrix the walkthrough tested;
* designs: two groups; two groups + batch covariate; a 4-level
  condition x batch factor with two contrasts on one fit (multi-contrast);
* prior: limma-trend (default) and the constant prior.

The inmoose side is written here from inmoose's public API, the way the
0.25 code called it; it does not go through alphaPhos.  ``se`` is compared
with ``log2FoldChange / stat`` (the moderated standard error): inmoose's
``lfcSE`` column, which 0.25 reported as ``se``, is limma's unscaled standard
deviation ``sqrt(1/n1 + 1/n2)``, not a standard error.

On the plain two-group design the variance prior of this data set is
degenerate (prior df estimated as infinite: the residual variances are no more
spread than sampling alone explains).  inmoose 0.9.1's ``eBayes`` then fails
with ``KeyError: -2``; for those cases the script compares the prior with
inmoose's ``squeezeVar`` instead.

Needs the ``[stats]`` extra (inmoose, patsy).  Reads local files only; network
access is blocked while it runs.

    python docs/benchmark/inmoose_parity_egf.py [--h5ad PATH] [--out results.json]
"""

from __future__ import annotations

import argparse
import json
import socket
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

import alphaphos as ap

DEFAULT_H5AD = Path("test_data/walkthrough_output/egf_collapsed_and_analyzed.h5ad")
COLUMNS = ["log2fc", "se", "t_stat", "p_value", "fdr", "B", "ave_expr"]


def _block_network() -> None:
    def refuse(*_args, **_kwargs):
        raise RuntimeError("network access is blocked in this benchmark")

    socket.socket.connect = refuse  # type: ignore[method-assign]
    socket.create_connection = refuse  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# inmoose reference
# ---------------------------------------------------------------------------


def inmoose_fit(
    X: np.ndarray,
    obs: pd.DataFrame,
    formula: str,
    contrasts: dict[str, dict[str, float]],
    trend: bool,
):
    """``lmFit -> contrasts_fit -> eBayes(trend) -> topTable`` per contrast.

    ``contrasts`` maps a name to ``{design column: weight}``.
    """
    import patsy
    from inmoose import limma

    design = patsy.dmatrix(formula, data=obs)
    columns = list(design.design_info.column_names)
    design_df = pd.DataFrame(np.asarray(design), columns=columns)
    fit = limma.lmFit(pd.DataFrame(X.T), design_df)
    coef_names = list(fit.coefficients.columns)  # inmoose renames the columns
    cmat = pd.DataFrame(0.0, index=coef_names, columns=list(contrasts))
    for name, weights in contrasts.items():
        for col, w in weights.items():
            cmat.loc[coef_names[columns.index(col)], name] = w
    fit2 = limma.eBayes(limma.contrasts_fit(fit, cmat), trend=trend)
    tables = {}
    for name in contrasts:
        tt = pd.DataFrame(limma.topTable(fit2, coef=name, number=np.inf)).sort_index()
        tables[name] = pd.DataFrame(
            {
                "log2fc": tt["log2FoldChange"].to_numpy(),
                "se": (tt["log2FoldChange"] / tt["stat"]).to_numpy(),
                "lfcSE": tt["lfcSE"].to_numpy(),
                "t_stat": tt["stat"].to_numpy(),
                "p_value": tt["pvalue"].to_numpy(),
                "fdr": tt["adj_pvalue"].to_numpy(),
                "B": tt["B"].to_numpy(),
                "ave_expr": tt["AveExpr"].to_numpy(),
            }
        )
    prior = {
        "prior_df": float(np.asarray(fit2.df_prior).ravel()[0]),
        "s0_sq_median": float(np.median(np.asarray(fit2.s2_prior, dtype=float))),
    }
    return tables, prior


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------


def compare(ours: pd.DataFrame, ref: pd.DataFrame, alpha: float = 0.05) -> dict:
    out: dict = {}
    for col in COLUMNS:
        x = ours[col].to_numpy(dtype=float)
        y = ref[col].to_numpy(dtype=float)
        diff = np.abs(x - y)
        rel = diff / np.maximum(np.abs(y), 1e-300)
        out[col] = {"max_abs": float(np.nanmax(diff)), "max_rel": float(np.nanmax(rel))}
    hits_ours = set(np.flatnonzero(ours["fdr"].to_numpy() < alpha))
    hits_ref = set(np.flatnonzero(ref["fdr"].to_numpy() < alpha))
    out["hits_fdr05"] = {
        "alphaphos": len(hits_ours),
        "inmoose": len(hits_ref),
        "only_alphaphos": len(hits_ours - hits_ref),
        "only_inmoose": len(hits_ref - hits_ours),
    }
    out["lfcSE_vs_se_max_abs"] = float(
        np.nanmax(np.abs(ref["lfcSE"].to_numpy() - ours["se"].to_numpy()))
    )
    return out


DESIGNS = {
    # name: (condition column, our contrasts, patsy formula, inmoose contrasts)
    "two_group": (
        "condition",
        {"EGF_vs_ctrl": ("EGF", "ctrl")},
        "~ 0 + condition",
        {"EGF_vs_ctrl": {"condition[EGF]": 1, "condition[ctrl]": -1}},
    ),
    "two_group_batch": (
        "condition",
        {"EGF_vs_ctrl": ("EGF", "ctrl")},
        "~ 0 + condition + batch",
        {"EGF_vs_ctrl": {"condition[EGF]": 1, "condition[ctrl]": -1}},
    ),
    "multi_contrast": (
        "group",
        {"b1": ("EGF_b1", "ctrl_b1"), "b2": ("EGF_b2", "ctrl_b2")},
        "~ 0 + group",
        {
            "b1": {"group[EGF_b1]": 1, "group[ctrl_b1]": -1},
            "b2": {"group[EGF_b2]": 1, "group[ctrl_b2]": -1},
        },
    ),
}


def inmoose_prior(a: ad.AnnData, layer: str, design: str, trend: bool) -> dict:
    """The variance prior from inmoose's ``squeezeVar``, which works where ``eBayes`` fails."""
    import patsy
    from inmoose import limma

    _, _, formula, _ = DESIGNS[design]
    X = np.asarray(a.layers[layer], dtype=float)
    fit = limma.lmFit(pd.DataFrame(X.T), pd.DataFrame(np.asarray(patsy.dmatrix(formula, a.obs))))
    covariate = np.asarray(fit.Amean, dtype=float) if trend else None
    sv = limma.squeezeVar(
        np.asarray(fit.sigma, dtype=float) ** 2,
        np.asarray(fit.df_residual, dtype=float),
        covariate=covariate,
    )
    return {
        "prior_df": float(np.asarray(sv["df_prior"], dtype=float).ravel()[0]),
        "s0_sq": np.broadcast_to(np.asarray(sv["var_prior"], dtype=float), (a.n_vars,)),
    }


def fit_ours(a: ad.AnnData, layer: str, design: str, trend: bool) -> dict[str, pd.DataFrame]:
    column, contrasts, _, _ = DESIGNS[design]
    return ap.diff_exp(
        a,
        condition_column=column,
        contrasts=contrasts,
        covariates=["batch"] if design == "two_group_batch" else None,
        layer=layer,
        advanced={"trend": trend},
    )


def run_case(label: str, a: ad.AnnData, layer: str, design: str, trend: bool) -> dict:
    _, _, formula, ref_contrasts = DESIGNS[design]
    ours = fit_ours(a, layer, design, trend)
    ref, prior = inmoose_fit(
        np.asarray(a.layers[layer], dtype=float), a.obs.copy(), formula, ref_contrasts, trend
    )
    first = next(iter(ours.values()))
    return {
        "input": label,
        "design": design,
        "trend": trend,
        "n_sites": int(a.n_vars),
        "prior_df": {"alphaphos": float(first.attrs["prior_df"]), "inmoose": prior["prior_df"]},
        "s0_sq_median": {
            "alphaphos": float(np.median(first["prior_variance"])),
            "inmoose": prior["s0_sq_median"],
        },
        "contrasts": {name: compare(ours[name], ref[name]) for name in ours},
    }


def summarise(results: list[dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        for name, c in r["contrasts"].items():
            row = {
                "input": r["input"],
                "design": r["design"],
                "trend": r["trend"],
                "contrast": name,
                "prior_df_diff": abs(r["prior_df"]["alphaphos"] - r["prior_df"]["inmoose"]),
            }
            for col in COLUMNS:
                row[f"{col}_rel"] = c[col]["max_rel"]
            row["hits_alphaphos"] = c["hits_fdr05"]["alphaphos"]
            row["hits_inmoose"] = c["hits_fdr05"]["inmoose"]
            row["hits_differ"] = c["hits_fdr05"]["only_alphaphos"] + c["hits_fdr05"]["only_inmoose"]
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--h5ad", type=Path, default=DEFAULT_H5AD)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    _block_network()
    warnings.filterwarnings("ignore")

    full = ad.read_h5ad(args.h5ad)
    # Sites without an imputed value: the localization layer is NaN where the
    # site was not measured, and imputation does not touch it.
    measured = np.isfinite(np.asarray(full.layers["localization"], dtype=float)).all(axis=0)
    inputs = {
        "measured_complete": (full[:, measured].copy(), "intensity_log2_precombat"),
        "imputed_all": (full, "intensity_log2_precombat"),
    }
    for a, _ in inputs.values():
        a.obs["group"] = a.obs["condition"].astype(str) + "_" + a.obs["batch"].astype(str)
    results = []
    failed = []
    for label, (a, layer) in inputs.items():
        for design in ("two_group", "two_group_batch", "multi_contrast"):
            for trend in (True, False):
                print(f"{label} / {design} / trend={trend} ...", flush=True)
                try:
                    results.append(run_case(label, a, layer, design, trend))
                except KeyError as exc:
                    # inmoose 0.9.1 eBayes: KeyError(-2) when the prior df is infinite.
                    if str(exc) != "-2":
                        raise
                    ours = next(iter(fit_ours(a, layer, design, trend).values()))
                    prior = inmoose_prior(a, layer, design, trend)
                    failed.append(
                        {
                            "input": label,
                            "design": design,
                            "trend": trend,
                            "inmoose": "KeyError(-2) in eBayes (infinite prior df)",
                            "prior_df": {
                                "alphaphos": float(ours.attrs["prior_df"]),
                                "inmoose_squeezeVar": prior["prior_df"],
                            },
                            "prior_variance_max_rel": float(
                                np.max(
                                    np.abs(ours["prior_variance"].to_numpy() / prior["s0_sq"] - 1)
                                )
                            ),
                            "hits_fdr05_alphaphos": int((ours["fdr"] < 0.05).sum()),
                        }
                    )
                    print("   inmoose eBayes failed; prior from its squeezeVar:", failed[-1])

    table = summarise(results)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.1e}"))
    worst = {col: float(table[f"{col}_rel"].max()) for col in COLUMNS}
    print(
        "\nlargest relative difference over all cases:", {k: f"{v:.1e}" for k, v in worst.items()}
    )
    print("cases whose FDR < 5 % hit lists differ:", int((table["hits_differ"] > 0).sum()))
    lfcse = max(c["lfcSE_vs_se_max_abs"] for r in results for c in r["contrasts"].values())
    print(f"inmoose lfcSE vs the moderated SE: up to {lfcse:.2f} apart (lfcSE is not an SE)")
    print(f"cases inmoose could not fit: {len(failed)}")
    if args.out:
        args.out.write_text(
            json.dumps({"cases": results, "inmoose_failed": failed, "worst_rel": worst}, indent=2)
        )
        print(f"written: {args.out}")


if __name__ == "__main__":
    main()
