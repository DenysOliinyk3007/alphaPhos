"""Orchestration tests for :func:`alphaphos.dose_response.fit_dose_response`.

The CurveCurator command-line tool is replaced by a stand-in that reads the
generated config and writes a ``curves.txt``; everything else (TSV, TOML,
output directories, concatenation) runs for real.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("curve_curator")
tomllib = pytest.importorskip("tomllib")  # Python >= 3.11

from alphaphos.dose_response import curve_curator as cc  # noqa: E402


def _adata(timepoints=(60, 240), with_control: bool = True) -> ad.AnnData:
    doses = [0.0, 10.0, 100.0] if with_control else [10.0, 100.0]
    rows, names = [], []
    for t in timepoints:
        for d in doses:
            rows.append({"dose": d, "timepoint": t})
            names.append(f"t{t}_d{d:g}")
    X = np.log2(np.arange(1, len(rows) * 3 + 1, dtype=float)).reshape(len(rows), 3)
    return ad.AnnData(
        X=X,
        obs=pd.DataFrame(rows, index=names),
        var=pd.DataFrame(index=["siteA", "siteB", "siteC"]),
    )


class FakeCli:
    """Stand-in for ``_run_curve_curator`` that records its calls."""

    def __init__(self, returncode: int = 0, write_curves: bool = True):
        self.returncode = returncode
        self.write_curves = write_curves
        self.calls: list[dict] = []

    def __call__(self, toml_path, *, fdr=True, mad=False, **_):
        cfg = tomllib.loads(Path(toml_path).read_text(encoding="utf-8"))
        self.calls.append({"toml": cfg, "fdr": fdr, "mad": mad, "toml_path": Path(toml_path)})
        if self.write_curves and self.returncode == 0:
            names = pd.read_csv(cfg["Paths"]["input_file"], sep="\t")["Name"]
            pd.DataFrame({"Name": names, "pEC50": [7.0, 8.0, 9.0]}).to_csv(
                cfg["Paths"]["curves_file"], sep="\t", index=False
            )
        return subprocess.CompletedProcess(
            args=["fake"], returncode=self.returncode, stdout="fake stdout tail", stderr="boom"
        )


@pytest.fixture
def cli(monkeypatch) -> FakeCli:
    fake = FakeCli()
    monkeypatch.setattr(cc, "_run_curve_curator", fake)
    return fake


class TestMultiTimepoint:
    def test_one_run_per_timepoint_with_concatenated_curves(self, tmp_path, cli):
        out = cc.fit_dose_response(_adata(), output_root=tmp_path, verbose=False)
        assert len(cli.calls) == 2
        assert out["timepoint"].tolist() == [60] * 3 + [240] * 3
        assert out["site_key"].tolist() == ["siteA", "siteB", "siteC"] * 2
        assert out.index.tolist() == list(range(6))
        # pEC50 7, 8, 9 -> EC50 100, 10, 1 nM
        assert out["EC50_nM"].tolist()[:3] == pytest.approx([100.0, 10.0, 1.0])

    def test_each_timepoint_gets_its_own_directory_and_files(self, tmp_path, cli):
        cc.fit_dose_response(_adata(), output_root=tmp_path, verbose=False)
        for d in ("t60", "t240"):
            assert (tmp_path / d / "input.tsv").exists()
            assert (tmp_path / d / "config.toml").exists()
            assert (tmp_path / d / "curves.txt").exists()

    def test_config_only_lists_samples_of_that_timepoint(self, tmp_path, cli):
        cc.fit_dose_response(_adata(), output_root=tmp_path, verbose=False)
        first = cli.calls[0]["toml"]
        assert first["Experiment"]["experiments"] == ["t60_d0", "t60_d10", "t60_d100"]
        assert first["Experiment"]["control_experiment"] == ["t60_d0"]
        assert first["Experiment"]["doses"] == [0.0, 10.0, 100.0]
        assert first["Meta"]["treatment_time"] == "60 min"
        assert cli.calls[1]["toml"]["Meta"]["treatment_time"] == "240 min"

    def test_timepoints_argument_restricts_the_runs(self, tmp_path, cli):
        out = cc.fit_dose_response(_adata(), output_root=tmp_path, timepoints=[240], verbose=False)
        assert len(cli.calls) == 1
        assert set(out["timepoint"]) == {240}
        assert not (tmp_path / "t60").exists()

    def test_samples_with_missing_timepoint_are_never_fitted(self, tmp_path, cli):
        a = _adata()
        a.obs["timepoint"] = a.obs["timepoint"].astype(float)
        a.obs.loc["t60_d10", "timepoint"] = np.nan
        cc.fit_dose_response(a, output_root=tmp_path, verbose=False)
        assert cli.calls[0]["toml"]["Experiment"]["experiments"] == ["t60_d0", "t60_d100"]

    def test_intensities_are_converted_from_log2_to_linear(self, tmp_path, cli):
        a = _adata()
        cc.fit_dose_response(a, output_root=tmp_path, timepoints=[60], verbose=False)
        tsv = pd.read_csv(tmp_path / "t60" / "input.tsv", sep="\t")
        assert tsv["Raw t60_d0"].tolist() == pytest.approx([1.0, 2.0, 3.0])

    def test_cli_flags_and_settings_reach_the_run(self, tmp_path, cli):
        cc.fit_dose_response(
            _adata(timepoints=(60,)),
            output_root=tmp_path,
            fdr=False,
            mad=True,
            alpha=0.01,
            max_missing=2,
            condition="rapa",
            verbose=False,
        )
        call = cli.calls[0]
        assert (call["fdr"], call["mad"]) == (False, True)
        assert call["toml"]["F Statistic"]["alpha"] == 0.01
        assert call["toml"]["Processing"]["max_missing"] == 2
        assert call["toml"]["Meta"]["condition"] == "rapa"
        assert call["toml"]["Meta"]["id"] == "rapa_t60"

    def test_input_adata_is_not_modified(self, tmp_path, cli):
        a = _adata()
        before_x, before_obs = a.X.copy(), a.obs.copy()
        cc.fit_dose_response(a, output_root=tmp_path, verbose=False)
        np.testing.assert_array_equal(a.X, before_x)
        pd.testing.assert_frame_equal(a.obs, before_obs)

    def test_layer_argument_selects_the_intensities(self, tmp_path, cli):
        a = _adata(timepoints=(60,))
        a.layers["alt"] = np.full(a.shape, 3.0)  # log2 = 3 -> linear 8
        cc.fit_dose_response(a, output_root=tmp_path, layer="alt", verbose=False)
        tsv = pd.read_csv(tmp_path / "t60" / "input.tsv", sep="\t")
        assert tsv["Raw t60_d0"].tolist() == [8.0, 8.0, 8.0]


class TestSingleTimepoint:
    def test_timepoint_col_none_uses_all_samples_in_single_dir(self, tmp_path, cli):
        a = _adata(timepoints=(60,))
        out = cc.fit_dose_response(a, output_root=tmp_path, timepoint_col=None, verbose=False)
        assert (tmp_path / "single" / "curves.txt").exists()
        assert "timepoint" not in out.columns
        assert len(out) == 3
        assert cli.calls[0]["toml"]["Experiment"]["experiments"] == list(a.obs_names)


class TestFailureModes:
    def test_missing_dose_column(self, tmp_path, cli):
        with pytest.raises(ValueError, match="missing required dose column 'conc'"):
            cc.fit_dose_response(_adata(), output_root=tmp_path, dose_col="conc")
        assert cli.calls == []

    def test_missing_timepoint_column_points_at_single_timepoint_mode(self, tmp_path, cli):
        with pytest.raises(ValueError, match="timepoint_col=None"):
            cc.fit_dose_response(_adata(), output_root=tmp_path, timepoint_col="hours")

    def test_timepoint_without_dmso_control(self, tmp_path, cli):
        with pytest.raises(ValueError, match="No DMSO controls found"):
            cc.fit_dose_response(_adata(with_control=False), output_root=tmp_path, verbose=False)

    def test_requested_timepoint_not_in_data(self, tmp_path, cli):
        with pytest.raises(ValueError, match="No samples found at timepoint=999"):
            cc.fit_dose_response(_adata(), output_root=tmp_path, timepoints=[999], verbose=False)

    def test_nonzero_exit_reports_returncode_and_output_tails(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cc, "_run_curve_curator", FakeCli(returncode=3))
        with pytest.raises(RuntimeError, match=r"failed at t=60 \(returncode=3\)") as exc:
            cc.fit_dose_response(_adata(), output_root=tmp_path, verbose=False)
        assert "fake stdout tail" in str(exc.value)
        assert "boom" in str(exc.value)

    def test_exit_zero_without_curves_file_is_an_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cc, "_run_curve_curator", FakeCli(write_curves=False))
        with pytest.raises(RuntimeError, match="produced no curves.txt"):
            cc.fit_dose_response(_adata(), output_root=tmp_path, verbose=False)


def test_verbose_false_prints_nothing(tmp_path, cli, capsys):
    cc.fit_dose_response(_adata(timepoints=(60,)), output_root=tmp_path, verbose=False)
    assert capsys.readouterr().out == ""


def test_verbose_true_reports_progress_per_timepoint(tmp_path, cli, capsys):
    cc.fit_dose_response(_adata(timepoints=(60,)), output_root=tmp_path, verbose=True)
    out = capsys.readouterr().out
    assert "=== t=60 ===" in out
    assert "3 sites x 3 wells (1 DMSO controls)" in out


class TestRunCurveCuratorCommand:
    def test_command_line_layout(self, monkeypatch):
        seen = {}

        def fake_run(cmd, **kwargs):
            seen["cmd"], seen["kwargs"] = cmd, kwargs
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(subprocess, "run", fake_run)
        cc._run_curve_curator(Path("cfg.toml"), fdr=True, mad=True, python_executable="py")
        assert seen["cmd"] == ["py", "-m", "curve_curator", "--fdr", "--mad", "cfg.toml"]
        assert seen["kwargs"]["check"] is False

    def test_flags_are_omitted_when_disabled(self, monkeypatch):
        seen = {}

        def fake_run(cmd, **kwargs):
            seen["cmd"] = cmd
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(subprocess, "run", fake_run)
        cc._run_curve_curator(Path("cfg.toml"), fdr=False, mad=False, python_executable="py")
        assert seen["cmd"] == ["py", "-m", "curve_curator", "cfg.toml"]


class TestTreatmentTimeInConfig:
    """The treatment time is written as given, not truncated to whole minutes."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (240, "240 min"),
            (240.0, "240 min"),
            (2.5, "2.5 min"),
            (0.5, "0.5 min"),
            (np.int64(60), "60 min"),
            (np.float64(7.5), "7.5 min"),
            ("3 d", "3 d"),
        ],
    )
    def test_written_value(self, tmp_path, value, expected):
        toml_path = cc._build_toml(
            input_tsv=tmp_path / "in.tsv",
            output_dir=tmp_path,
            experiments=["s1"],
            doses=[0.0],
            controls=["s1"],
            treatment_time=value,
        )
        with toml_path.open("rb") as handle:
            assert tomllib.load(handle)["Meta"]["treatment_time"] == expected
