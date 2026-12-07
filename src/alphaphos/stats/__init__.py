"""Differential testing.

* :func:`diff_exp_limma` -- two-group moderated t-test (inmoose backend).
* :func:`diff_exp_limma_contrasts` -- multi-contrast moderated t-tests
  on one joint fit (alphaPhos own moderation stack, or an inmoose loop
  fallback via ``joint=False``).
* :func:`diff_exp_anova` -- moderated F-test across all condition
  levels (ANOVA-style "does anything differ?").
* :func:`diff_exp_protein_adjusted` / :func:`adjust_for_protein` --
  phosphosite contrasts adjusted for the change of the parent protein.
* :func:`calibration_check` / :func:`p_value_diagnostics` -- does the
  analysis invent hits between randomly relabelled samples; what does the
  p-value distribution look like.
* :func:`methods_text` -- a methods paragraph written from the record a
  result table carries.
* :func:`design_matrix` -- typed design-matrix builder used by the above.

The moderated multi-contrast + ANOVA path is a clean-room implementation
of Smyth 2004 (see :mod:`alphaphos.stats.moderated` and
:mod:`alphaphos.stats.linear_model`) and does not depend on inmoose.

Matrices with missing values are tested on the observed values
(:mod:`alphaphos.stats.linear_model_observed`): per-feature residual df,
exact contrast standard errors, non-estimable contrasts reported as such,
and a random-block model for repeated measures
(:func:`consensus_correlation`).
"""

from alphaphos.stats.design import DesignMatrix, design_matrix
from alphaphos.stats.diagnostics import calibration_check, p_value_diagnostics
from alphaphos.stats.diff_exp import (
    DEFAULT_STATS_SETTINGS,
    anova_hits,
    diff_exp_anova,
    diff_exp_limma,
    diff_exp_limma_contrasts,
)
from alphaphos.stats.linear_model_observed import (
    ObservedContrastFit,
    consensus_correlation,
    fit_contrasts_observed,
    moderated_f_test_observed,
    moderated_t_test_observed,
)
from alphaphos.stats.methods import methods_text
from alphaphos.stats.on_off import (
    annotate_imputed_provenance,
    diff_exp_limma_observed_only,
    on_off_detection,
)
from alphaphos.stats.protein_adjust import adjust_for_protein, diff_exp_protein_adjusted

__all__ = [
    "diff_exp_limma",
    "diff_exp_limma_contrasts",
    "diff_exp_limma_observed_only",
    "diff_exp_anova",
    "on_off_detection",
    "annotate_imputed_provenance",
    "anova_hits",
    "design_matrix",
    "DesignMatrix",
    "DEFAULT_STATS_SETTINGS",
    "ObservedContrastFit",
    "consensus_correlation",
    "fit_contrasts_observed",
    "moderated_t_test_observed",
    "moderated_f_test_observed",
    "adjust_for_protein",
    "diff_exp_protein_adjusted",
    "calibration_check",
    "p_value_diagnostics",
    "methods_text",
]
