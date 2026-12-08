"""Kinase-activity inference.

:func:`kinase_activity` scores every kinase by a linear model of the site
statistics on substrate membership -- **ULM** (univariate, default; the
linear-model form of the Wiredja 2017 KSEA z-score) or **MLM** (all kinases in
one regression) -- and tests the score against a null measured on relabelled
samples (``null="relabel"``) or against independent sites
(``null="independent"``).  The linear models are those of decoupler
(Badia-i-Mompel et al. 2022), computed by alphaPhos.

Networks: OmniPath (default), the PTM-DB, or a DataFrame of your own.
``kinase_activity_calibrated`` is a deprecated alias (removed in 0.27).
"""

from alphaphos.enrichment.ksea.activity import kinase_activity
from alphaphos.enrichment.ksea.calibrated import kinase_activity_calibrated
from alphaphos.enrichment.ksea.network import (
    fetch_omnipath_ks_network,
    load_ptm_ks_network,
    validate_network,
)

__all__ = [
    "kinase_activity",
    "kinase_activity_calibrated",
    "fetch_omnipath_ks_network",
    "load_ptm_ks_network",
    "validate_network",
]
