# `alphaphos.io.diann`

Read a DIA-NN main report and adapt it to the Spectronaut-canonical PSM schema.

`read_diann(path, *, advanced=None)` accepts a DIA-NN `.parquet` or `.tsv` main report,
prunes columns at load time, applies the QC filter chain, restricts to phospho-only rows,
and rewires DIA-NN columns onto the Spectronaut PSM contract so the same
[`collapse_sites`](../preprocess/collapse.md) pipeline runs on both engines.

## Signature

```python
ap.read_diann(
    path: str | Path,
    *,
    advanced: dict[str, Any] | None = None,
) -> pd.DataFrame
```

Also exposed as `ap.io.diann.read_psm`.

## Input

A DIA-NN main report:

- `.parquet` -- preferred; opened via pyarrow with column pruning.
- `.tsv` -- opened via pandas `read_csv(usecols=...)`.

**Requires DIA-NN &ge; 1.9** -- needs `Protein.Sites` and `Site.Occupancy.Probabilities`.

## Parameters

| Parameter | Default | What it does | Alternatives |
| --- | --- | --- | --- |
| `path` | *required* | Path to DIA-NN main report. | `.parquet` or `.tsv`. |
| `advanced` | `None` | Dict of overrides for `DEFAULT_DIANN_IO_SETTINGS`. Unknown keys raise. | See below. |

### `advanced` keys (see `DEFAULT_DIANN_IO_SETTINGS`)

| Key | Default | What it does |
| --- | --- | --- |
| `mbr` | `True` | Whether match-between-runs is enabled (affects which QC columns are consulted). |
| `pg_qvalue_max` | `0.05` | Drop rows where `PG.Q.Value > pg_qvalue_max`. |
| `global_pg_qvalue_max` | `0.01` | Drop rows where `Global.PG.Q.Value > global_pg_qvalue_max`. |
| `lib_pg_qvalue_max` | `0.01` | Drop rows where `Lib.PG.Q.Value > lib_pg_qvalue_max`. |
| `quantity_quality_min` | `0.5` | Drop rows where `Quantity.Quality < quantity_quality_min`. |
| `pg_maxlfq_quality_min` | `0.7` | Drop rows where `PG.MaxLFQ.Quality < pg_maxlfq_quality_min`. |
| `require_locprobs` | `True` | Drop rows missing `Site.Occupancy.Probabilities`. |
| `drop_contaminants` | `True` | Drop rows whose whole protein group is a contaminant (prefix match -- incl. the cRAP `cRAP-`/`cRAP_` tags DIA-NN's `--cont-quant-exclude` uses -- or accession in the bundled MaxQuant contaminant FASTA). DIA-NN's own flag only excludes contaminants from *protein* quantification; their precursor rows stay in the report. |
| `contaminants_fasta` | `None` | Alternative contaminant FASTA (`None` = bundled MaxQuant list). |
| `contaminant_prefixes` | `DEFAULT_CONTAMINANT_PREFIXES` | Accession prefixes treated as contaminants. |

Use `ap.resolve_diann_io_settings(advanced)` to preview the resolved settings.

## Adapter details

DIA-NN's native columns are rewired to Spectronaut-canonical names before the returned
DataFrame is emitted:

| Spectronaut target | DIA-NN source | Notes |
| --- | --- | --- |
| `R.FileName` | `Run` | Verbatim. |
| `EG.PrecursorId` | `Modified.Sequence` + `Precursor.Charge` | Joined with `_.<charge>`. |
| `PEP.PeptidePosition` | derived | 1-based peptide start position = absolute position of the first phospho (from the `Protein.Sites` entry of the **leading** `Protein.Group` accession -- DIA-NN lists the entries alphabetically, not in group order) minus its intra-peptide position + 1. Verified against DIA-NN's `site_report` for 100% of precursors on the EGF HeLa series. |
| `EG.PTMAssayProbability` | `PTM.Site.Confidence` | Verbatim (per-site score). |
| `EG.PTMLocalizationProbabilities` | `Site.Occupancy.Probabilities` | Verbatim. |
| `PG.Genes` | `Genes.split(';')[0]` | First gene of the protein group. |
| `PG.ProteinGroups` | `Protein.Group` | Verbatim. |

**Phospho-only**: rows without `(UniMod:21)` in `Modified.Sequence` are dropped; other
PTM bracket markers (methylation, acetylation, etc.) are stripped and ignored.

**Quant columns**: DIA-NN's native quant columns (`Precursor.Quantity`,
`Precursor.Normalised`, `Ms1.Area`, `Ms1.Normalised`, and `Ms1.Translated` of DIA-NN 1.x)
are preserved in the returned DataFrame; collapse picks one based on
`advanced["quantification_level"]` and `advanced["quantification_normalization"]`.
`Precursor.Quantity` / `Precursor.Normalised` are DIA-NN's fragment-derived (MS2) quant,
raw / normalised -- `Precursor.Quantity` is the one DIA-NN's own site tables and the
Hogrebe convention use. `Ms1.Area` / `Ms1.Normalised` are the MS1 peak area, raw /
normalised. alphaPhos **deliberately defaults to the MS1 quant on DIA-NN** (validated on
the nanoPhos HeLa dilution series) and to the normalised column on both engines: with the
defaults, collapse uses `Ms1.Normalised` on DIA-NN (`Ms1.Area` in a report without it).
Pass `quantification_level="MS2"` for `Precursor.Normalised`, and add
`quantification_normalization="raw"` for `Precursor.Quantity`. `"auto"` gives
`Precursor.Quantity` (this is what the DIA-NN validation in benchmark §10 used). Up to
0.25 the default was the raw MS1 column (`Ms1.Translated`, else `Ms1.Area`); see the
changelog of 0.26.0.

## Output

A `pd.DataFrame`:

- PSM-level rows with Spectronaut-canonical metadata columns + native DIA-NN quant
  columns.
- Ready to feed into `ap.collapse_sites` with `advanced={"search_engine": "Diann"}`.
- `df.attrs` populated with lineage: `source_path`, `engine="Diann"`, `n_rows_loaded`,
  `n_rows_has_gene`, `n_rows_after_qc`, `n_rows_phospho`, `n_rows_localizable`,
  `n_rows_unmappable`, `n_rows_returned`, `columns_read`, `columns_dropped`.

## Raises

- `FileNotFoundError` -- path doesn't exist.
- `ValueError` -- required columns absent from the report.

## Example

```python
import alphaphos as ap

# Default: manuscript-validated QC filters + phospho-only
psm = ap.read_diann("report.parquet")

# Loosen QC filters (larger, noisier hit set)
psm = ap.read_diann(
    "report.parquet",
    advanced={"pg_qvalue_max": 0.10, "quantity_quality_min": 0.3},
)

# Feed into collapse (note: switch engine)
adata = ap.collapse_sites(psm, condition_df=conditions,
                          advanced={"search_engine": "Diann"})
```

## Design goals

- **Adapter, not reimplementation** -- core collapse logic (site-key construction,
  aggregation, log2, noise-floor, condition-aware Class-I masking) lives in
  [`collapse_sites`](../preprocess/collapse.md). This reader only rewires DIA-NN columns
  onto the Spectronaut PSM contract.
- **Minimal memory footprint** -- same column-pruning approach as
  [`read_spectronaut`](spectronaut.md).

## Known caveats

- **Requires DIA-NN &ge; 1.9** for the `Protein.Sites` and `Site.Occupancy.Probabilities`
  columns. Older DIA-NN builds fail with a `ValueError`.
- alphaPhos defaults to the normalised MS1 quant (`Ms1.Normalised`) on DIA-NN by
  design; pass `quantification_level="MS2"` and `quantification_normalization="raw"` for
  the conventional `Precursor.Quantity` (see "Quant columns" above).
- If `Site.Occupancy.Probabilities` is absent (older DIA-NN), the reader logs a warning
  and continues without per-site localization strings.
