"""Regenerate the R limma reference of the missing-value-aware tests.

Usage::

    python docs/benchmark/limma_observed_reference.py [out_dir] [--skip-r]

Writes simulated inputs and, by running ``limma_observed_reference.R`` next
to this file, the reference values into ``out_dir`` (default
``tests/data/limma_observed``).  ``tests/unit/test_stats_observed.py`` reads
those files, so the tests need neither R nor this script.

Needs R with the limma package (reference in the repository: limma 3.66.0,
R 4.5.2).  ``Rscript`` is looked up on the PATH, or taken from the
``RSCRIPT`` environment variable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parents[1] / "tests" / "data" / "limma_observed"


def simulate_groups(seed: int = 11, n_features: int = 120) -> tuple[np.ndarray, pd.DataFrame]:
    """Three groups of five, two batches; intensity-dependent and random missingness."""
    rng = np.random.default_rng(seed)
    group = np.repeat(["A", "B", "C"], 5)
    batch = np.tile(["1", "2"], 8)[: group.size]
    samples = [f"s{i:02d}" for i in range(group.size)]
    base = rng.normal(20.0, 2.0, size=n_features)
    # Variance falls with intensity; scaled inverse chi-square around the trend.
    prior_variance = 0.08 * np.exp(-0.25 * (base - 20.0))
    variance = prior_variance * 5.0 / rng.chisquare(5.0, size=n_features)
    Y = base[None, :] + rng.normal(size=(group.size, n_features)) * np.sqrt(variance)[None, :]
    effect = np.zeros((3, n_features))
    effect[1, :20] = rng.normal(0, 1.0, 20)
    effect[2, 10:40] = rng.normal(0, 1.0, 30)
    Y += effect[pd.Categorical(group).codes]
    Y += np.where(batch == "2", 0.4, 0.0)[:, None]
    p_missing = 1.0 / (1.0 + np.exp(1.2 * (Y - 19.0)))
    Y[rng.random(Y.shape) < p_missing] = np.nan
    Y[rng.random(Y.shape) < 0.10] = np.nan
    Y[group == "C", 100:108] = np.nan  # one group entirely missing
    Y[:, 108:110] = np.nan  # nothing observed
    Y[1:, 110] = np.nan  # a single observation
    meta = pd.DataFrame({"sample": samples, "group": group, "batch": batch})
    return Y, meta


def simulate_blocks(seed: int = 5, n_features: int = 80) -> tuple[np.ndarray, pd.DataFrame]:
    """Ten patients (five per disease level), three regions each, 30 % missing."""
    rng = np.random.default_rng(seed)
    patients = [f"P{i}" for i in range(10)]
    disease_of = {p: ("ctrl" if i < 5 else "dis") for i, p in enumerate(patients)}
    rows = [(p, r) for p in patients for r in ("scar", "border", "remote")]
    patient = np.array([p for p, _ in rows])
    region = np.array([r for _, r in rows])
    disease = np.array([disease_of[p] for p in patient])
    samples = [f"b{i:02d}" for i in range(len(rows))]
    base = rng.normal(20.0, 2.0, size=n_features)
    sd_between = rng.uniform(0.2, 0.6, size=n_features)
    sd_within = rng.uniform(0.2, 0.6, size=n_features)
    patient_effect = {p: rng.normal(size=n_features) * sd_between for p in patients}
    Y = np.stack([base + patient_effect[p] for p in patient])
    Y += rng.normal(size=Y.shape) * sd_within[None, :]
    Y += np.where(region == "scar", 0.3, 0.0)[:, None]
    Y[disease == "dis", :15] += 1.0
    Y[rng.random(Y.shape) < 0.30] = np.nan
    meta = pd.DataFrame(
        {"sample": samples, "disease": disease, "region": region, "patient": patient}
    )
    return Y, meta


def write_inputs(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (Y, meta) in (("groups", simulate_groups()), ("blocks", simulate_blocks())):
        features = [f"f{i:04d}" for i in range(Y.shape[1])]
        pd.DataFrame(Y.T, index=features, columns=meta["sample"]).to_csv(
            out / f"y_{name}.csv", float_format="%.17g", na_rep="NA", lineterminator="\n"
        )
        meta.to_csv(out / f"meta_{name}.csv", index=False, lineterminator="\n")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else DEFAULT_OUT
    write_inputs(out)
    print(f"inputs written to {out}")
    if "--skip-r" in sys.argv:
        return
    rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if rscript is None:
        raise SystemExit("Rscript not found: put it on the PATH or set RSCRIPT")
    done = subprocess.run(
        [rscript, str(HERE / "limma_observed_reference.R"), str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    print(done.stdout.strip())
    if done.returncode != 0:
        print(done.stderr[-3000:])
        raise SystemExit("R failed")


if __name__ == "__main__":
    main()
