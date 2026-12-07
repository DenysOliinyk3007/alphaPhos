"""A methods paragraph written from the record a test result carries.

Every table returned by :func:`alphaphos.diff_exp_limma`,
:func:`alphaphos.diff_exp_limma_contrasts`, :func:`alphaphos.diff_exp_anova`
and :func:`alphaphos.diff_exp_protein_adjusted` records in ``.attrs`` what
was run: the model terms, how missing values were handled, the blocking, the
variance prior, how many features were tested.  :func:`methods_text` turns
that record into prose, so the methods section says what the code did rather
than what the author remembers.

The paragraph covers the statistical test only.  Search-engine settings,
filtering and normalisation happen before the test and are not in the
record; describe them separately.  Imputation with an alphaPhos imputer *is*
in the record (the imputers mark the cells they fill), because imputed values
enter the test like measurements: the paragraph then says how many values
were imputed and how.  Values filled by other software leave no mark and are
described as measured.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import pandas as pd

__all__ = ["methods_text"]

_REFERENCES = {
    "smyth2004": (
        "Smyth GK (2004) Linear models and empirical Bayes methods for assessing differential "
        "expression in microarray experiments. Stat Appl Genet Mol Biol 3:Article3."
    ),
    "ritchie2015": (
        "Ritchie ME, Phipson B, Wu D, Hu Y, Law CW, Shi W, Smyth GK (2015) limma powers "
        "differential expression analyses for RNA-sequencing and microarray studies. Nucleic "
        "Acids Res 43:e47."
    ),
    "law2014": (
        "Law CW, Chen Y, Shi W, Smyth GK (2014) voom: precision weights unlock linear model "
        "analysis tools for RNA-seq read counts. Genome Biol 15:R29."
    ),
    "smyth2005": (
        "Smyth GK, Michaud J, Scott HS (2005) Use of within-array replicate spots for assessing "
        "differential expression in microarray experiments. Bioinformatics 21:2067-2075."
    ),
    "bh1995": (
        "Benjamini Y, Hochberg Y (1995) Controlling the false discovery rate: a practical and "
        "powerful approach to multiple testing. J R Stat Soc B 57:289-300."
    ),
    "kohler2023": (
        "Kohler D, Tsai TH, Verschueren E, Huang T, Hinkle T, Phu L, Choi M, Vitek O (2023) "
        "MSstatsPTM: statistical relative quantification of posttranslational modifications in "
        "bottom-up mass spectrometry-based proteomics. Mol Cell Proteomics 22:100477."
    ),
    "satterthwaite1946": (
        "Satterthwaite FE (1946) An approximate distribution of estimates of variance "
        "components. Biometrics Bull 2:110-114."
    ),
    "webel2024": (
        "Webel H, Niu L, Nielsen AB, Locard-Paulet M, Mann M, Jensen LJ, Rasmussen S (2024) "
        "Imputation of label-free quantitative mass spectrometry-based proteomics data using "
        "self-supervised deep learning. Nat Commun 15:5405."
    ),
}

# How each alphaPhos imputer is described (key: the name it records).
_IMPUTERS = {
    "knn_site_based": "k-nearest-neighbour imputation across sites",
    "hybrid": (
        "k-nearest-neighbour imputation across sites for sites of higher abundance and draws "
        "from a down-shifted normal distribution for low-abundance sites"
    ),
    "pimms": "a self-supervised autoencoder (PIMMS)",
}


class _Citations:
    """Numbers references in order of first use."""

    def __init__(self) -> None:
        self.keys: list[str] = []

    def __call__(self, *keys: str) -> str:
        numbers = []
        for key in keys:
            if key not in self.keys:
                self.keys.append(key)
            numbers.append(self.keys.index(key) + 1)
        return "[" + ", ".join(str(n) for n in numbers) + "]"

    def listing(self) -> str:
        return "\n".join(f"[{i}] {_REFERENCES[key]}" for i, key in enumerate(self.keys, start=1))


def _plural(noun: str) -> str:
    return noun + "s"


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _number(value: int) -> str:
    return f"{int(value):,}"


def _imputation_sentence(
    found: dict, cite: _Citations, *, complete: bool, matrix: str = "tested matrix"
) -> str:
    """Say that imputed values were tested; ``found`` is ``attrs["imputation"]``."""
    methods = [str(m) for m in found.get("methods", ())]
    described = [_IMPUTERS.get(m, f"'{m}'") for m in methods] or ["an unrecorded method"]
    how = _join(described)
    if "pimms" in methods:
        how += f" {cite('webel2024')}"
    share = 100.0 * float(found.get("fraction_imputed", float("nan")))
    start = (
        "Missing values had been imputed before the test"
        if complete
        else "Part of the missing values had been imputed before the test"
    )
    return (
        f"{start} ({_number(found['n_imputed_values'])} values, {share:.1f}% of the {matrix}; "
        f"{how}); the imputed values entered the model like measured values."
    )


def _record(table: pd.DataFrame) -> dict:
    record = dict(table.attrs)
    if "analysis" not in record or "engine" not in record:
        raise ValueError(
            "This table carries no analysis record. pandas drops `.attrs` in concat / merge / "
            "some arithmetic; call methods_text on the table (or the dict of tables) exactly "
            "as the test function returned it."
        )
    return record


def methods_text(
    result: pd.DataFrame | Mapping[str, pd.DataFrame],
    *,
    feature: str = "phosphorylation site",
    references: bool = True,
) -> str:
    """Describe the statistical test behind a result table, as a methods paragraph.

    Parameters
    ----------
    result : pandas.DataFrame or mapping of name -> DataFrame
        A table from :func:`alphaphos.diff_exp_limma`,
        :func:`alphaphos.diff_exp_anova`, or the dict returned by
        :func:`alphaphos.diff_exp_limma_contrasts` /
        :func:`alphaphos.diff_exp_protein_adjusted` (all its contrasts are
        described together; they share one model).
    feature : str
        Singular name of what the rows are (``"phosphorylation site"``,
        ``"protein"``, ``"peptide"``).
    references : bool
        Append the numbered reference list.

    Returns
    -------
    str
        One paragraph (and the references).  Every number in it is read from
        the result's record; nothing is recomputed.

    Raises
    ------
    ValueError
        If the table has lost its ``.attrs`` or the tables of a dict do not
        come from one call.

    Notes
    -----
    Read the paragraph before you paste it.  It states what the test did; it
    cannot know what happened to the data beforehand (filtering,
    normalisation, batch correction, values filled in by other software).
    Imputation by an alphaPhos imputer is the exception: it is stated, with
    the number of imputed values.  A protein-adjusted analysis is described
    as conservative when sites and proteins come from the same samples,
    which is the usual case.
    """
    if isinstance(result, pd.DataFrame):
        tables = {str(result.attrs.get("contrast_name", "contrast")): result}
    else:
        tables = {str(name): table for name, table in result.items()}
        if not tables:
            raise ValueError("methods_text: no result tables given.")
    records = {name: _record(table) for name, table in tables.items()}
    first = next(iter(records.values()))
    shared = ("analysis", "engine", "condition_column", "covariates", "block_column", "layer")
    for name, record in records.items():
        differing = [key for key in shared if record.get(key) != first.get(key)]
        if differing:
            raise ValueError(
                f"methods_text: table {name!r} differs from the first one in {differing}; "
                "describe tables of different analyses one at a time."
            )

    cite = _Citations()
    features = _plural(feature)
    version = first.get("alphaphos_version", "")
    sizes: dict[str, int] = dict(first.get("group_sizes", {}))
    condition = first["condition_column"]
    sentences: list[str] = []

    # ---- what was compared
    def size_of(level: str) -> str:
        return f"{level} (n = {sizes[level]})" if level in sizes else level

    software = f"alphaPhos {version}".strip()
    if first["analysis"] == "moderated_f":
        sentences.append(
            f"Differences in {feature} abundance between the {len(sizes)} groups of "
            f"'{condition}' ({_join([size_of(lv) for lv in sizes])}) were tested with a "
            f"moderated F-test in {software}."
        )
    else:
        pairs = [(str(r.get("treatment")), str(r.get("control"))) for r in records.values()]
        if len(pairs) == 1:
            treatment, control = pairs[0]
            compared = f"between {size_of(treatment)} and {size_of(control)}"
        else:
            compared = (
                f"for {len(pairs)} comparisons ({_join([f'{t} vs {c}' for t, c in pairs])}; "
                f"group sizes: {_join([size_of(lv) for lv in sizes])})"
            )
        sentences.append(
            f"Differential abundance of {features} {compared} was tested with moderated "
            f"t-tests in {software}."
        )

    # ---- model
    terms = [f"'{condition}'", *[f"'{c}'" for c in first.get("covariates", ())]]
    block, block_model = first.get("block_column"), first.get("block_model")
    if block is not None and block_model == "fixed":
        terms.append(f"'{block}' as a fixed blocking factor")
    model = f"For each {feature}, a linear model with the {'terms' if len(terms) > 1 else 'term'}"
    model += f" {_join(terms)} was fitted to the log2 intensities"
    n_groups_in_model = len(sizes)
    if first["analysis"] == "moderated_t" and n_groups_in_model > 2:
        model += f" of all {n_groups_in_model} groups"
    engine = first["engine"]
    # The observed-value fit also serves complete matrices (random-block model).
    on_observed = engine == "observed" and first.get("n_missing_values", 1) > 0
    imputation = first.get("imputation")
    if on_observed:
        min_obs = first.get("min_obs_per_group")
        if imputation:
            model += ", using the values present in the data matrix."
            sentences.append(model)
            sentences.append(_imputation_sentence(imputation, cite, complete=False))
            sentences.append("The remaining missing values were not imputed.")
        else:
            model += ", using the measured values only; missing values were not imputed."
            sentences.append(model)
        if min_obs is not None:
            set_aside = first.get("n_values_set_aside")
            rule = (
                f"The values of a {feature} in a group with fewer than {min_obs} measurements "
                "were excluded"
            )
            if set_aside:
                rule += f" ({_number(set_aside)} values)"
            if first["analysis"] == "moderated_t":
                rule += (
                    f", and a comparison was tested when both of its groups retained at least "
                    f"{min_obs} measurements and the fit left at least one residual degree of "
                    "freedom"
                )
            else:
                rule += (
                    f", and a {feature} was tested when at least two groups retained "
                    f"{min_obs} or more measurements and the fit left at least one residual "
                    "degree of freedom"
                )
            sentences.append(rule + ".")
    elif imputation:
        sentences.append(model + ".")
        sentences.append(_imputation_sentence(imputation, cite, complete=True))
    else:
        sentences.append(model + "; the data matrix had no missing values.")

    counts = []
    for name, record in records.items():
        if record.get("n_tested") is not None and record.get("n_features"):
            label = f"{name}: " if len(records) > 1 else ""
            counts.append(
                f"{label}{_number(record['n_tested'])} of {_number(record['n_features'])}"
            )
    if counts:
        sentences.append(f"Tested {features}: {'; '.join(counts)}.")

    if first["analysis"] == "moderated_f" and first.get("partial"):
        sentences.append(
            f"For a {feature} that was not measured in every group, the F-test compared the "
            "groups in which it was measured; its numerator degrees of freedom are reported "
            f"per {feature}."
        )

    # ---- repeated measures
    if block is not None and block_model == "random":
        rho = first.get("block_correlation")
        rho_text = "" if rho is None else f" (consensus estimate {float(rho):.2f})"
        sentences.append(
            f"Samples of the same '{block}' were modelled with a common within-'{block}' "
            f"correlation{rho_text}: the correlation was estimated per {feature} by restricted "
            "maximum likelihood, averaged over the "
            f"{features} on the Fisher z scale as in limma's duplicateCorrelation "
            f"{cite('smyth2005')}, and the models were fitted by generalised least squares at "
            "that value."
        )

    # ---- variance moderation
    prior_df = first.get("prior_df")
    trend = bool(first.get("trend"))
    prior = "Residual variances were moderated by empirical Bayes " + cite("smyth2004")
    if trend:
        prior += (
            f" with a prior variance that depends on the mean log2 intensity (limma-trend "
            f"{cite('law2014')})"
        )
    else:
        prior += " with a common prior variance"
    if prior_df is not None:
        if isinstance(prior_df, float | int) and math.isfinite(float(prior_df)):
            prior += f"; the estimated prior degrees of freedom were {float(prior_df):.1f}"
        elif isinstance(prior_df, float | int):
            prior += (
                "; the prior degrees of freedom were estimated as infinite, so the prior "
                "variance was used for every " + feature
            )
    if engine == "inmoose":
        prior += f". The limma implementation {cite('ritchie2015')} of the InMoose package was used"
    elif on_observed:
        prior += (
            f". Each {feature} entered with its own residual degrees of freedom; on complete "
            f"data this procedure gives the results of limma {cite('ritchie2015')}"
        )
    else:
        prior += f". The procedure is that of limma {cite('ritchie2015')}"
    sentences.append(prior + ".")

    # ---- protein adjustment
    adjusted = bool(first.get("protein_adjusted"))
    if adjusted:
        alpha = first.get("alpha")
        with_protein = []
        for name, record in records.items():
            if record.get("n_adjusted") is not None:
                label = f"{name}: " if len(records) > 1 else ""
                with_protein.append(f"{label}{_number(record['n_adjusted'])}")
        sentence = (
            f"To separate changes of phosphorylation from changes of protein abundance, the "
            f"same model was fitted to the protein intensities and the protein log2 fold "
            f"change was subtracted from that of each of its {features}; the standard errors "
            f"were combined as the square root of the sum of their squares, with "
            f"Welch-Satterthwaite degrees of freedom {cite('satterthwaite1946')}, as in "
            f"MSstatsPTM {cite('kohler2023')}."
        )
        sentences.append(sentence)
        if first.get("imputation_protein"):
            sentences.append(
                _imputation_sentence(
                    first["imputation_protein"],
                    cite,
                    complete=False,
                    matrix="protein matrix",
                ).replace("Part of the missing values", "Missing protein values")
            )
        if with_protein:
            sentences.append(
                f"{features.capitalize()} with a tested protein: {'; '.join(with_protein)}."
            )
        if alpha is not None:
            sentences.append(
                f"A {feature} that changed as measured (FDR < {alpha:g}) was called "
                f"site-specific if it also changed after the adjustment (FDR < {alpha:g}), "
                f"protein-driven if it did not but its protein changed in the same direction "
                f"(FDR < {alpha:g}), and unresolved otherwise."
            )

    # ---- multiplicity
    statistic = "F-statistics" if first["analysis"] == "moderated_f" else "t-statistics"
    which = "adjusted " if adjusted else "moderated "
    scope = " within each comparison" if len(records) > 1 else ""
    sided = "" if first["analysis"] == "moderated_f" else "Two-sided "
    opening = f"{sided}p-values" if sided else "P-values"
    sentences.append(
        f"{opening} of the {which}{statistic} were corrected for multiple testing over the "
        f"tested {features}{scope} by the Benjamini-Hochberg procedure {cite('bh1995')}."
    )

    text = " ".join(sentences)
    if references:
        text += "\n\nReferences\n" + cite.listing()
    return text
