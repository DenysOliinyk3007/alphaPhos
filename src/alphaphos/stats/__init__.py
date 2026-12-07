"""Differential testing.

* :func:`diff_exp` -- moderated t-tests (limma) for one contrast or several;
  one contrast returns a table, several a ``{name: table}`` dict.
* :func:`diff_exp_anova` -- moderated F-test across all condition
  levels (ANOVA-style "does anything differ?").
* :func:`on_off_detection` -- sites seen in one group and not the other,
  reported next to the test rather than imputed into it.
* :func:`diff_exp_protein_adjusted` / :func:`adjust_for_protein` --
  phosphosite contrasts adjusted for the change of the parent protein.
* :func:`calibration_check` / :func:`p_value_diagnostics` -- does the
  analysis invent hits between randomly relabelled samples; what does the
  p-value distribution look like.
* :func:`methods_text` -- a methods paragraph written from the record a
  result table carries.
* :func:`design_matrix` -- typed design-matrix builder used by the above.
* :func:`diff_exp_limma` / :func:`diff_exp_limma_contrasts` -- deprecated
  names of :func:`diff_exp`, removed in 0.27.

Everything is alphaPhos's own implementation of limma's moderated
statistics (Smyth 2004; :mod:`alphaphos.stats.moderated`,
:mod:`alphaphos.stats.linear_model`); no optional dependency is needed.

Matrices with missing values are tested on the observed values
(:mod:`alphaphos.stats.linear_model_observed`): per-feature residual df,
exact contrast standard errors, non-estimable contrasts reported as such,
and a random-block model for repeated measures.  The low-level functions of
that module (``fit_contrasts_observed``, ``consensus_correlation`` ...) are
imported from it directly.
"""

from alphaphos.stats.design import DesignMatrix, design_matrix
from alphaphos.stats.diagnostics import calibration_check, p_value_diagnostics
from alphaphos.stats.diff_exp import (
    DEFAULT_STATS_SETTINGS,
    anova_hits,
    diff_exp,
    diff_exp_anova,
    diff_exp_limma,
    diff_exp_limma_contrasts,
)
from alphaphos.stats.methods import methods_text
from alphaphos.stats.on_off import annotate_imputed_provenance, on_off_detection
from alphaphos.stats.protein_adjust import adjust_for_protein, diff_exp_protein_adjusted

__all__ = [
    "diff_exp",
    "diff_exp_anova",
    "diff_exp_protein_adjusted",
    "adjust_for_protein",
    "on_off_detection",
    "annotate_imputed_provenance",
    "anova_hits",
    "calibration_check",
    "p_value_diagnostics",
    "methods_text",
    "design_matrix",
    "DesignMatrix",
    "DEFAULT_STATS_SETTINGS",
    # Deprecated in 0.25.2, removed in 0.27.
    "diff_exp_limma",
    "diff_exp_limma_contrasts",
]
