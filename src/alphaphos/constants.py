"""Canonical column, layer, obs, uns, and internal working names.

Single source of truth for every string literal that would otherwise be
repeated across io, preprocess, kinase, and qc modules. Any code that
touches the pipeline data model imports from here rather than hard-coding
the string.

Naming convention:

* ``COL_*``   -- input column names (Spectronaut / DIA-NN etc. schema)
* ``PTM_*``   -- internal working columns used inside the collapse pipeline
* ``VAR_*``   -- AnnData ``var`` columns (public output schema)
* ``OBS_*``   -- AnnData ``obs`` columns (public output schema)
* ``LAYER_*`` -- AnnData ``layers`` keys
* ``UNS_*``   -- AnnData ``uns`` keys
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Spectronaut input columns
# ---------------------------------------------------------------------------

COL_R_FILENAME = "R.FileName"
# Spectronaut's own condition annotation; rarely set, kept when present.
COL_R_CONDITION = "R.Condition"
COL_EG_PRECURSOR_ID = "EG.PrecursorId"
COL_PEP_PEPTIDE_POSITION = "PEP.PeptidePosition"
COL_EG_PTM_ASSAY_PROB = "EG.PTMAssayProbability"
COL_EG_PTM_LOC_PROBS = "EG.PTMLocalizationProbabilities"
COL_EG_IS_DECOY = "EG.IsDecoy"
COL_EG_QVALUE = "EG.Qvalue"
COL_PG_QVALUE = "PG.Qvalue"
COL_PG_GENES = "PG.Genes"
COL_PG_PROTEIN_GROUPS = "PG.ProteinGroups"
# Not read by read_spectronaut today; only the RT-drift QC metric uses it.
COL_EG_APEX_RT = "EG.ApexRT"

# Canonical quant slot the collapse pipeline consumes. Also happens to be
# Spectronaut's "auto" (Settings) quant column name.
COL_CANONICAL_QUANT = "EG.TotalQuantity (Settings)"

# Multi-channel (SILAC) columns. FG.Id is the ONLY Spectronaut column that
# carries channel identity: EG.PrecursorId and EG.ModifiedSequence have the
# label stripped, and EG.Workflow only says LABEL / LABEL_FREE.
COL_FG_ID = "FG.Id"
COL_EG_WORKFLOW = "EG.Workflow"

# EG.Workflow values.
WORKFLOW_LABELED = "LABEL"
WORKFLOW_LABEL_FREE = "LABEL_FREE"

# DERIVED, not read from the report: the channel name that io.silac assigns
# from the FG.Id label tags. Present only for multi-channel reports.
COL_CHANNEL = "Channel"


# ---------------------------------------------------------------------------
# DIA-NN input columns
# ---------------------------------------------------------------------------

DIANN_RUN = "Run"
DIANN_MODIFIED_SEQUENCE = "Modified.Sequence"
DIANN_PRECURSOR_CHARGE = "Precursor.Charge"
DIANN_PRECURSOR_QUANTITY = "Precursor.Quantity"
DIANN_PRECURSOR_NORMALISED = "Precursor.Normalised"
DIANN_PROTEIN_SITES = "Protein.Sites"
DIANN_PTM_SITE_CONFIDENCE = "PTM.Site.Confidence"
DIANN_SITE_OCCUPANCY_PROBS = "Site.Occupancy.Probabilities"
DIANN_GENES = "Genes"
DIANN_PROTEIN_GROUP = "Protein.Group"
DIANN_PG_Q_VALUE = "PG.Q.Value"
DIANN_GLOBAL_PG_Q_VALUE = "Global.PG.Q.Value"
DIANN_LIB_PG_Q_VALUE = "Lib.PG.Q.Value"
DIANN_QUANTITY_QUALITY = "Quantity.Quality"
DIANN_PG_MAXLFQ_QUALITY = "PG.MaxLFQ.Quality"
DIANN_MS1_TRANSLATED = "Ms1.Translated"
DIANN_MS1_AREA = "Ms1.Area"
DIANN_MS1_NORMALISED = "Ms1.Normalised"

# Phospho modification token in DIA-NN's Modified.Sequence
UNIMOD_PHOSPHO = "(UniMod:21)"


# ---------------------------------------------------------------------------
# FragPipe DIA site-abundance file columns
# (from abundance_single-site_MS{1,2}quant_{None,Norm}.tsv)
# ---------------------------------------------------------------------------

FRAGPIPE_INDEX = "Index"  # e.g. "P10644_S77"
FRAGPIPE_GENE = "Gene"
FRAGPIPE_PROTEIN_ID = "ProteinID"
FRAGPIPE_PEPTIDE = "Peptide"  # sequence with lowercase phospho residues
FRAGPIPE_SEQUENCE_WINDOW = "SequenceWindow"  # +/- 7 residue window around the site
FRAGPIPE_MULTIPLICITY = "Multiplicity"
FRAGPIPE_BEST_LOCALIZATION = "Best Localization"
FRAGPIPE_BEST_SCAN_FOR_LOC = "Best Scan for Localization"
FRAGPIPE_BEST_PRECURSOR_FOR_QUANT = "Best Precursor for Quant"

# The eight metadata columns above; everything else in the file is a sample.
FRAGPIPE_META_COLUMNS: tuple[str, ...] = (
    FRAGPIPE_INDEX,
    FRAGPIPE_GENE,
    FRAGPIPE_PROTEIN_ID,
    FRAGPIPE_PEPTIDE,
    FRAGPIPE_SEQUENCE_WINDOW,
    FRAGPIPE_MULTIPLICITY,
    FRAGPIPE_BEST_LOCALIZATION,
    FRAGPIPE_BEST_SCAN_FOR_LOC,
    FRAGPIPE_BEST_PRECURSOR_FOR_QUANT,
)


# ---------------------------------------------------------------------------
# Internal working columns (pipeline-local, not user-facing)
# ---------------------------------------------------------------------------

PTM_GROUP = "PTM_group"
PTM_BASE_SEQ = "PTM_base_seq"
PTM_POS_VAL = "PTM_0_pos_val"
PTM_NUM = "PTM_0_num"
PTM_AA = "PTM_0_aa"
PTM_LOCALIZATION = "PTM_localization"
PTM_UPD_SEQ = "UPD_seq"
PTM_LOC_DICT = "_loc_dict"


# ---------------------------------------------------------------------------
# AnnData .var columns (public output schema)
# ---------------------------------------------------------------------------

VAR_FULL_KEY = "full_key"
VAR_SHORT_KEY = "short_key"
VAR_PG_KEY = "pg_key"
VAR_PROTEIN_GROUP_ID = "protein_group_id"
VAR_GENE = "gene"
VAR_SITE_AA = "site_aa"
VAR_SITE_POSITION = "site_position"
VAR_ABSOLUTE_POSITION = "absolute_position"
VAR_MULTIPLICITY = "multiplicity"
VAR_UPD_SEQ = "UPD_seq"
VAR_N_SAMPLES_DETECTED = "n_samples_detected"
VAR_MEAN_LOC_PROB = "mean_loc_prob"
VAR_MAX_LOC_PROB = "max_loc_prob"
VAR_MIN_LOC_PROB = "min_loc_prob"
VAR_N_CLASSI_SAMPLES = "n_classI_samples"
VAR_FRACTION_CLASSI = "fraction_classI"
VAR_CLASSI_WILSON_LB = "classI_wilson_lb"

# Multi-channel (SILAC) only. Localisation is assigned once per RUN, not per
# channel, so the Class-I evidence count must be taken on the run grid --
# counting 6 runs x 3 channels as 18 independent observations makes the Wilson
# lower bound anti-conservative (18/18 -> 0.871 vs the true 6/6 -> 0.670).
VAR_N_RUNS_DETECTED = "n_runs_detected"
VAR_N_CLASSI_RUNS = "n_classI_runs"


# ---------------------------------------------------------------------------
# AnnData .obs columns (public output schema)
# ---------------------------------------------------------------------------

OBS_SAMPLE = "sample"
OBS_CONDITION = "condition"
OBS_PHOSPHO_SELECTIVITY_PCT = "phospho_selectivity_pct"

# Multi-channel (SILAC) only: a sample is one run x one channel, and these two
# obs columns record which is which.
OBS_RUN = "run"
OBS_CHANNEL = "channel"

# Joins run and channel into the sample id, e.g. "run_E2::heavy".
SAMPLE_CHANNEL_SEP = "::"


# ---------------------------------------------------------------------------
# AnnData .layers keys
# ---------------------------------------------------------------------------

LAYER_INTENSITY_LOG2 = "intensity_log2"
LAYER_LOCALIZATION = "localization"
LAYER_INTENSITY_LOG2_PRECOMBAT = "intensity_log2_precombat"
# True where an imputer replaced a missing value (any imputer, any layer).
LAYER_IS_IMPUTED = "is_imputed"


# ---------------------------------------------------------------------------
# AnnData .uns keys
# ---------------------------------------------------------------------------

UNS_ALPHAPHOS = "alphaphos"
UNS_SOURCE_ATTRS = "source_attrs"
UNS_BATCH_CORRECTION = "batch_correction"
UNS_IMPUTATION = "imputation"


# ---------------------------------------------------------------------------
# Numeric heuristics used across analysis modules
# ---------------------------------------------------------------------------

# Log2-scale MS intensities sit in the ~10-30 range; linear-scale is 1e5+.
# A median above this ceiling is a strong signal that log-transform was skipped.
LOG_SCALE_MEDIAN_CEILING = 30.0

# limma / ComBat both give unstable estimates below this per-group replicate count.
MIN_REPLICATES_WARNING = 3
