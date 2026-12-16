"""Column-name schemas per search engine.

This module is the single source of truth for "which columns does search
engine X export, and what do they mean?". Both the IO readers (which need
to know what to load) and the collapse pipeline (which needs to know
what to consume) reference these dictionaries.

Spectronaut (``"SN"``) and DIA-NN (``"Diann"``) are filled in. FragPipe is
not listed here because its reader emits a site-level ``AnnData`` directly
and bypasses the collapse pipeline. When adding another PSM-level engine
(e.g. PEAKS), follow the same shape: three sub-dicts per engine
(REQUIRED / OPTIONAL / QUANT_CANDIDATES), one FALLBACK_CHAINS entry per
requested quantification level.

Column names use the dotted Spectronaut convention throughout (``R.FileName``,
not ``R_FileName``).
"""

from __future__ import annotations

from alphaphos.constants import (
    COL_CANONICAL_QUANT,
    COL_EG_IS_DECOY,
    COL_EG_PRECURSOR_ID,
    COL_EG_PTM_ASSAY_PROB,
    COL_EG_PTM_LOC_PROBS,
    COL_EG_QVALUE,
    COL_EG_WORKFLOW,
    COL_FG_ID,
    COL_PEP_PEPTIDE_POSITION,
    COL_PG_GENES,
    COL_PG_PROTEIN_GROUPS,
    COL_PG_QVALUE,
    COL_R_CONDITION,
    COL_R_FILENAME,
    DIANN_GENES,
    DIANN_GLOBAL_PG_Q_VALUE,
    DIANN_LIB_PG_Q_VALUE,
    DIANN_MODIFIED_SEQUENCE,
    DIANN_MS1_AREA,
    DIANN_MS1_NORMALISED,
    DIANN_MS1_TRANSLATED,
    DIANN_PG_MAXLFQ_QUALITY,
    DIANN_PG_Q_VALUE,
    DIANN_PRECURSOR_CHARGE,
    DIANN_PRECURSOR_NORMALISED,
    DIANN_PRECURSOR_QUANTITY,
    DIANN_PROTEIN_GROUP,
    DIANN_PROTEIN_SITES,
    DIANN_PTM_SITE_CONFIDENCE,
    DIANN_QUANTITY_QUALITY,
    DIANN_RUN,
    DIANN_SITE_OCCUPANCY_PROBS,
)

# ---------------------------------------------------------------------------
# What the collapse pipeline MUST have to run (hard error if missing).
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "SN": (
        COL_R_FILENAME,
        COL_EG_PRECURSOR_ID,
        COL_PEP_PEPTIDE_POSITION,
        COL_EG_PTM_ASSAY_PROB,
        COL_PG_GENES,
        COL_PG_PROTEIN_GROUPS,
    ),
    # DIA-NN required set. Compared to Spectronaut, the peptide-start position
    # is DERIVED (from Protein.Sites + Modified.Sequence) rather than read
    # directly, so DIANN_PROTEIN_SITES + DIANN_MODIFIED_SEQUENCE are required.
    "Diann": (
        DIANN_RUN,
        DIANN_MODIFIED_SEQUENCE,
        DIANN_PRECURSOR_CHARGE,
        DIANN_PRECURSOR_QUANTITY,
        DIANN_PROTEIN_SITES,
        DIANN_PTM_SITE_CONFIDENCE,
        DIANN_GENES,
        DIANN_PROTEIN_GROUP,
    ),
}


# ---------------------------------------------------------------------------
# Columns the collapse pipeline CAN use when present (better output).
# ---------------------------------------------------------------------------

OPTIONAL_COLUMNS: dict[str, tuple[str, ...]] = {
    "SN": (
        COL_EG_PTM_LOC_PROBS,
        COL_EG_IS_DECOY,
        COL_EG_QVALUE,
        COL_PG_QVALUE,
        # Multi-channel (SILAC). FG.Id is the only carrier of channel identity;
        # without it a labelled report is indistinguishable from a label-free
        # one and its channels collapse into one number (see io.silac).
        COL_FG_ID,
        COL_EG_WORKFLOW,
        # Spectronaut's own condition annotation, for prefilling a condition table.
        COL_R_CONDITION,
    ),
    "Diann": (
        DIANN_SITE_OCCUPANCY_PROBS,  # per-site loc probs (much better than joint)
        DIANN_PG_Q_VALUE,  # for the PG.Q.Value ≤ 0.05 filter
        DIANN_GLOBAL_PG_Q_VALUE,  # for the Global.PG.Q.Value ≤ 0.01 filter
        DIANN_LIB_PG_Q_VALUE,  # for the Lib.PG.Q.Value ≤ 0.01 filter (MBR)
        DIANN_QUANTITY_QUALITY,  # for the Quantity.Quality ≥ 0.5 filter
        DIANN_PG_MAXLFQ_QUALITY,  # for the PG.MaxLFQ.Quality ≥ 0.7 filter
        DIANN_PRECURSOR_NORMALISED,  # normalised MS2 quant (default at MS2)
        DIANN_MS1_NORMALISED,  # normalised MS1 quant (default at MS1, DIA-NN 2.x)
        DIANN_MS1_AREA,  # raw MS1 quant
        DIANN_MS1_TRANSLATED,  # raw MS1 quant of DIA-NN 1.x reports
    ),
}


# ---------------------------------------------------------------------------
# Quantification column candidates.
#
# Structure: {engine: {level: (col1, col2, ...)}}.
# Columns are ordered by preference within a level; the reader picks the
# first one present.
#
# "auto" means "whatever Spectronaut was configured for" -- this is the
# ``(Settings)``-suffixed column that Spectronaut chose during search
# and is safe as a broadly-applicable fallback.
# ---------------------------------------------------------------------------

QUANT_COLUMN_CANDIDATES: dict[str, dict[str, tuple[str, ...]]] = {
    "SN": {
        "auto": (
            COL_CANONICAL_QUANT,
            "FG.Quantity",
        ),
        "MS1": (
            "FG.MS1Quantity",
            "FG.MS1RawQuantity",
            "EG.MS1Quantity",
            "EG.RawIntensityMS1",
        ),
        "MS2": (
            "FG.MS2Quantity",
            "FG.MS2RawQuantity",
            "EG.MS2Quantity",
            "EG.RawIntensityMS2",
        ),
    },
    # Precursor.Quantity / Precursor.Normalised are DIA-NN's fragment-derived
    # (MS2) quant, raw / normalised; Ms1.Area / Ms1.Normalised are the MS1
    # peak area, raw / normalised (DIA-NN main output reference).  Ms1.Translated
    # is the raw MS1 column of DIA-NN 1.x reports; 2.x reports do not have it.
    # Within MS1 and MS2 the normalised column comes first, so the default is
    # the normalised quantity on both engines (see QUANT_COLUMN_KIND).  Which
    # LEVEL is the default is engine-specific (DEFAULT_QUANT_LEVEL): alphaPhos
    # prefers MS1 on DIA-NN (validated on the nanoPhos HeLa dilution series).
    # "auto" keeps Precursor.Quantity first: it is the column DIA-NN's own
    # site tables use, and the native-comparison benchmarks request it.
    "Diann": {
        "auto": (
            DIANN_PRECURSOR_QUANTITY,
            DIANN_PRECURSOR_NORMALISED,
        ),
        "MS1": (
            DIANN_MS1_NORMALISED,
            DIANN_MS1_AREA,
            DIANN_MS1_TRANSLATED,
        ),
        "MS2": (
            DIANN_PRECURSOR_NORMALISED,
            DIANN_PRECURSOR_QUANTITY,
        ),
    },
}


# ---------------------------------------------------------------------------
# Raw or normalised: the kind of each quantification column.
#
# "normalized": the search engine's cross-run normalisation is applied (when
# it was switched on in the search).  "raw": the same quantity without it.
# A candidate that is not listed here has an unknown kind: the "auto"
# columns of Spectronaut, and the EG.* columns, whose kind no report at hand
# has confirmed.  ``quantification_normalization="raw"`` or ``"normalized"``
# uses only columns of that kind; the default (None) prefers "normalized".
#
# Spectronaut writes FG.MS2Quantity even when normalisation was off; it then
# equals FG.MS2RawQuantity.  The column name therefore does not tell whether
# the values are normalised: compare_raw_normalized() does.
# ---------------------------------------------------------------------------

QUANT_NORMALIZATIONS: tuple[str | None, ...] = (None, "raw", "normalized")

QUANT_COLUMN_KIND: dict[str, dict[str, str]] = {
    "SN": {
        "FG.MS2Quantity": "normalized",
        "FG.MS2RawQuantity": "raw",
        "FG.MS1Quantity": "normalized",
        "FG.MS1RawQuantity": "raw",
    },
    "Diann": {
        DIANN_PRECURSOR_NORMALISED: "normalized",
        DIANN_PRECURSOR_QUANTITY: "raw",
        DIANN_MS1_NORMALISED: "normalized",
        DIANN_MS1_AREA: "raw",
        DIANN_MS1_TRANSLATED: "raw",
    },
}


def quant_column_kind(engine: str, column: str) -> str | None:
    """``"raw"``, ``"normalized"`` or ``None`` (unknown) for a quantification column."""
    return QUANT_COLUMN_KIND.get(engine, {}).get(column)


def raw_normalized_pair(
    available_columns: set[str], *, engine: str, level: str
) -> tuple[str, str] | None:
    """``(raw column, normalised column)`` of ``level`` when both are present, else None."""
    present = [
        c for c in QUANT_COLUMN_CANDIDATES.get(engine, {}).get(level, ()) if c in available_columns
    ]
    raw = next((c for c in present if quant_column_kind(engine, c) == "raw"), None)
    normalized = next((c for c in present if quant_column_kind(engine, c) == "normalized"), None)
    return (raw, normalized) if raw and normalized else None


# ---------------------------------------------------------------------------
# Fallback chain per requested quantification level.
#
# If the user's chosen level has no columns in the report, we walk the
# chain and pick the first available. A warning is issued so the fallback
# is visible in the log and in ``adata.uns["alphaphos"]["stats"]``.
#
# The MS2 default has the deepest chain because MS2 is the most common
# real-world request but the least universally exported.
# ---------------------------------------------------------------------------

FALLBACK_CHAINS: dict[str, tuple[str, ...]] = {
    "MS2": ("MS2", "MS1", "auto"),
    "MS1": ("MS1", "auto"),
    "auto": ("auto",),
}

# Level used when the caller leaves ``quantification_level=None``.  Spectronaut:
# MS2 (fragment) quant, the convention.  DIA-NN: MS1 (``Ms1.Normalised``, or
# ``Ms1.Area`` in a report without it) -- alphaPhos's deliberate choice,
# validated on the nanoPhos HeLa dilution series; pass ``"MS2"`` for DIA-NN's
# fragment-derived ``Precursor.Normalised`` / ``Precursor.Quantity``.
DEFAULT_QUANT_LEVEL: dict[str, str] = {
    "SN": "MS2",
    "Diann": "MS1",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def all_needed_columns(engine: str) -> frozenset[str]:
    """Return the full set of columns the reader should try to load.

    Union of REQUIRED, OPTIONAL, and every quant candidate across every
    level. The reader intersects this with what the file actually
    contains -- extras are ignored.

    Raises ``KeyError`` if the engine isn't recognized.
    """
    if engine not in REQUIRED_COLUMNS:
        raise KeyError(f"Unknown engine {engine!r}. Available: {sorted(REQUIRED_COLUMNS)}")
    needed: set[str] = set(REQUIRED_COLUMNS[engine])
    needed.update(OPTIONAL_COLUMNS.get(engine, ()))
    for level_cols in QUANT_COLUMN_CANDIDATES.get(engine, {}).values():
        needed.update(level_cols)
    return frozenset(needed)


def resolve_quant_column(
    available_columns: set[str],
    *,
    engine: str,
    requested_level: str,
    normalization: str | None = None,
) -> tuple[str, str]:
    """Pick the best quant column, walking the fallback chain if needed.

    Parameters
    ----------
    available_columns : set[str]
        Columns actually present in the DataFrame (post-normalization to
        dotted form).
    engine : str
        Search engine id (e.g. ``"SN"``).
    requested_level : str
        Level the caller asked for. Must be a key of :data:`FALLBACK_CHAINS`.
    normalization : {None, "raw", "normalized"}
        ``None``: the first candidate present, which is the normalised column
        where a level has one.  ``"raw"`` / ``"normalized"``: only candidates of
        that kind (:data:`QUANT_COLUMN_KIND`), at every level of the chain.  A
        column of the other kind or of unknown kind is never used.

    Returns
    -------
    (column_name, level_used)
        The chosen dotted column name and the level it belongs to. If a
        fallback happened, ``level_used != requested_level``.

    Raises
    ------
    KeyError
        If ``engine`` isn't recognized, or ``requested_level`` isn't in
        :data:`FALLBACK_CHAINS`.
    ValueError
        If ``normalization`` is not one of :data:`QUANT_NORMALIZATIONS`, or if no
        candidate column (of the requested kind) from any level in the chain is
        present.
    """
    if engine not in QUANT_COLUMN_CANDIDATES:
        raise KeyError(f"Unknown engine {engine!r}. Available: {sorted(QUANT_COLUMN_CANDIDATES)}")
    if requested_level not in FALLBACK_CHAINS:
        raise KeyError(
            f"Unknown quantification_level {requested_level!r}. "
            f"Available: {sorted(FALLBACK_CHAINS)}"
        )
    if normalization not in QUANT_NORMALIZATIONS:
        raise ValueError(
            f"quantification_normalization must be one of {QUANT_NORMALIZATIONS}, got {normalization!r}"
        )

    def candidates(level: str) -> list[str]:
        cols = QUANT_COLUMN_CANDIDATES[engine][level]
        if normalization is None:
            return list(cols)
        return [c for c in cols if quant_column_kind(engine, c) == normalization]

    chain = FALLBACK_CHAINS[requested_level]
    for level in chain:
        for col in candidates(level):
            if col in available_columns:
                return col, level

    # Nothing in the chain was found -- collect the failure evidence.
    tried_cols = [c for level in chain for c in candidates(level)]
    if normalization is not None:
        raise ValueError(
            f"No {normalization} quantification column found for engine={engine!r}, "
            f"requested_level={requested_level!r} (fallback chain: {list(chain)}). "
            f"Tried columns: {tried_cols}. alphaPhos does not fall back to a column "
            f"of the other kind. Set quantification_normalization=None to use the "
            f"column that the report has. "
            f"Available in data: {sorted(available_columns)[:20]}..."
        )
    raise ValueError(
        f"No quantification column found for engine={engine!r}, "
        f"requested_level={requested_level!r} (fallback chain: {list(chain)}). "
        f"Tried columns: {tried_cols}. "
        f"Available in data: {sorted(available_columns)[:20]}..."
    )
