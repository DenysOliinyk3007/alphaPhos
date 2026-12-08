"""Kinase-activity inference.

:func:`kinase_activity` scores every kinase by a linear model of the site
statistics on substrate membership -- **ULM** (univariate, default; the
linear-model form of the Wiredja 2017 KSEA z-score) or **MLM** (all kinases in
one regression) -- and tests the score with the t-test of that model.  The
linear models are those of decoupler (Badia-i-Mompel et al. 2022), computed by
alphaPhos; the scores match decoupler 2.3.1.

Networks: OmniPath (default), the PTM-DB, or a DataFrame of your own.
"""

from alphaphos.enrichment.ksea.activity import kinase_activity
from alphaphos.enrichment.ksea.network import (
    fetch_omnipath_ks_network,
    load_ptm_ks_network,
    validate_network,
)

__all__ = [
    "kinase_activity",
    "fetch_omnipath_ks_network",
    "load_ptm_ks_network",
    "validate_network",
]
