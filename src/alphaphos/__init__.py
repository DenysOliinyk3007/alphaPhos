"""alphaPhos -- phosphoproteomics analysis toolkit.

Top-level re-exports for the most common workflow.

Typical usage::

    import alphaphos as ap
    import pandas as pd

    # 1) Read a Spectronaut PSM report
    psm_df = ap.read_spectronaut("report.parquet")

    # 2) Sample metadata (must contain 'sample' and 'condition' columns)
    condition_df = pd.read_csv("conditions.csv")

    # 3) Collapse to a site-level AnnData
    adata = ap.collapse_sites(psm_df, condition_df=condition_df)

    # 4) (Optional) attach kinase windows -- required only for kinase enrichment
    adata = ap.add_kinase_windows(adata, fasta_path="human.fasta")

    # 5) QC dashboard
    ap.generate_dashboard(adata, "qc.html")

See :func:`collapse_sites` for the settings dict; see
:mod:`alphaphos.preprocess`, :mod:`alphaphos.kinase`, :mod:`alphaphos.qc`,
:mod:`alphaphos.enrichment`, :mod:`alphaphos.dose_response`, :mod:`alphaphos.viz`, and :mod:`alphaphos.io`
for domain-specific tooling.
"""

# Public entry points, re-exported for convenience.
# Expose the top-tier enrichment namespace so callers can write
# ``ap.enrichment.kinase_activity(...)`` / ``ap.enrichment.ora(...)`` /
# ``ap.enrichment.gsea(...)`` directly.
from alphaphos import dimred, enrichment, orthology, proteome, qc, signalome, stats, viz
from alphaphos._version import __version__
from alphaphos.io.diann import (
    DEFAULT_DIANN_IO_SETTINGS,
    resolve_diann_io_settings,
)
from alphaphos.io.diann import (
    read_psm as read_diann,
)
from alphaphos.io.fragpipe import (
    DEFAULT_FRAGPIPE_IO_SETTINGS,
    read_fragpipe_sites,
    resolve_fragpipe_io_settings,
)
from alphaphos.io.spectronaut import (
    DEFAULT_IO_SETTINGS,
    resolve_io_settings,
)
from alphaphos.io.spectronaut import (
    read_psm as read_spectronaut,
)
from alphaphos.kinase.annotation import add_kinase_windows, load_fasta
from alphaphos.preprocess.anndata import to_anndata
from alphaphos.preprocess.batch_correct import (
    DEFAULT_COMBAT_SETTINGS,
    batch_correct_combat,
)
from alphaphos.preprocess.classI_wilson import (
    apply_wilson_filter,
    auto_wilson_threshold,
    wilson_lower_bound,
)
from alphaphos.preprocess.collapse import (
    DEFAULT_COLLAPSE_SETTINGS,
    collapse_sites,
    resolve_settings,
)
from alphaphos.preprocess.collapse_precursors import (
    DEFAULT_PRECURSOR_COLLAPSE_SETTINGS,
    aggregate_to_site_level,
    collapse_precursors,
    precursor_to_site_view,
)
from alphaphos.preprocess.filter import (
    filter_by_completeness,
    wilson_threshold_sensitivity,
)
from alphaphos.preprocess.impute import impute_hybrid, impute_knn_site_based
from alphaphos.preprocess.impute_pimms import impute_pimms
from alphaphos.recommend import recommend_pipeline
from alphaphos.signalome import SignalomeResult, build_signalome
from alphaphos.stats.diagnostics import calibration_check, p_value_diagnostics
from alphaphos.stats.diff_exp import (
    DEFAULT_STATS_SETTINGS,
    anova_hits,
    diff_exp_anova,
    diff_exp_limma,
    diff_exp_limma_contrasts,
)
from alphaphos.stats.methods import methods_text
from alphaphos.stats.on_off import (
    annotate_imputed_provenance,
    diff_exp_limma_observed_only,
    on_off_detection,
)
from alphaphos.stats.protein_adjust import adjust_for_protein, diff_exp_protein_adjusted


# QC dashboard: only imported lazily to avoid pulling bokeh at package import.
def generate_dashboard(*args, **kwargs):  # pragma: no cover
    """See :func:`alphaphos.qc.generate_dashboard`."""
    from alphaphos.qc import generate_dashboard as _gd

    return _gd(*args, **kwargs)


__all__ = [
    "__version__",
    "read_spectronaut",
    "read_diann",
    "read_fragpipe_sites",
    "DEFAULT_IO_SETTINGS",
    "DEFAULT_DIANN_IO_SETTINGS",
    "DEFAULT_FRAGPIPE_IO_SETTINGS",
    "resolve_io_settings",
    "resolve_diann_io_settings",
    "resolve_fragpipe_io_settings",
    "collapse_sites",
    "DEFAULT_COLLAPSE_SETTINGS",
    "resolve_settings",
    "collapse_precursors",
    "DEFAULT_PRECURSOR_COLLAPSE_SETTINGS",
    "precursor_to_site_view",
    "aggregate_to_site_level",
    "filter_by_completeness",
    "impute_hybrid",
    "impute_knn_site_based",
    "impute_pimms",
    "recommend_pipeline",
    "wilson_lower_bound",
    "auto_wilson_threshold",
    "apply_wilson_filter",
    "wilson_threshold_sensitivity",
    "batch_correct_combat",
    "DEFAULT_COMBAT_SETTINGS",
    "diff_exp_limma",
    "diff_exp_limma_contrasts",
    "diff_exp_limma_observed_only",
    "diff_exp_anova",
    "diff_exp_protein_adjusted",
    "adjust_for_protein",
    "calibration_check",
    "p_value_diagnostics",
    "methods_text",
    "on_off_detection",
    "annotate_imputed_provenance",
    "anova_hits",
    "stats",
    "DEFAULT_STATS_SETTINGS",
    "enrichment",
    "orthology",
    "dimred",
    "proteome",
    "qc",
    "viz",
    "signalome",
    "SignalomeResult",
    "build_signalome",
    "add_kinase_windows",
    "load_fasta",
    "to_anndata",
    "generate_dashboard",
]
