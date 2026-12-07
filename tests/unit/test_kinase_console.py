"""The Kinase Library's progress bar must not fail an enrichment on a legacy console."""

from __future__ import annotations

import io
import sys

import pandas as pd
import pytest

from alphaphos.kinase.enrichment import _console_takes_any_character, _run_pools

BAR = "50%|███   | 5/10"


def _stream(encoding: str = "cp1252", errors: str = "strict") -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(), encoding=encoding, errors=errors)


class TestConsoleTakesAnyCharacter:
    def test_legacy_code_page_cannot_print_the_bar(self):
        # The situation that is repaired: a pipe or console in cp1252.
        stream = _stream()
        with pytest.raises(UnicodeEncodeError):
            print(BAR, file=stream, flush=True)

    @pytest.mark.parametrize("name", ["stdout", "stderr"])
    def test_bar_is_printed_and_the_stream_restored(self, monkeypatch, name):
        # Given a console in a legacy code page
        stream = _stream()
        monkeypatch.setattr(sys, name, stream)

        # When the bar is printed inside the context
        with _console_takes_any_character():
            print(BAR, file=stream, flush=True)

        # Then the characters it cannot encode are replaced, and the stream is
        # strict again afterwards
        assert stream.buffer.getvalue().startswith(b"50%|???   | 5/10")
        assert stream.errors == "strict"

    def test_stream_is_restored_after_an_error(self, monkeypatch):
        stream = _stream(errors="surrogateescape")
        monkeypatch.setattr(sys, "stdout", stream)
        with pytest.raises(RuntimeError, match="boom"), _console_takes_any_character():
            raise RuntimeError("boom")
        assert stream.errors == "surrogateescape"

    def test_utf8_and_tolerant_streams_are_left_alone(self, monkeypatch):
        utf8 = _stream(encoding="utf-8")
        tolerant = _stream(errors="backslashreplace")
        monkeypatch.setattr(sys, "stdout", utf8)
        monkeypatch.setattr(sys, "stderr", tolerant)
        with _console_takes_any_character():
            assert utf8.errors == "strict"
            assert tolerant.errors == "backslashreplace"
            print(BAR, file=utf8, flush=True)
        assert utf8.buffer.getvalue().decode("utf-8").startswith(BAR)

    def test_stream_that_cannot_be_reconfigured_is_left_alone(self, monkeypatch):
        # A notebook or GUI replaces sys.stdout with its own object.
        monkeypatch.setattr(sys, "stdout", io.StringIO())
        with _console_takes_any_character():
            print(BAR)
        assert sys.stdout.getvalue().startswith(BAR)


class TestRunPools:
    def test_progress_bar_does_not_fail_the_pool(self, monkeypatch):
        stream = _stream()
        monkeypatch.setattr(sys, "stdout", stream)

        def enrichment(kin_type: str) -> pd.DataFrame:
            print(BAR, flush=True)
            return pd.DataFrame({"pool": [kin_type]})

        out = _run_pools("kinase_mea", ("ser_thr", "tyrosine"), enrichment)
        assert list(out) == ["ser_thr", "tyrosine"]

    def test_every_pool_failing_is_an_error_that_names_the_cause(self):
        def enrichment(kin_type: str) -> pd.DataFrame:
            raise ValueError(f"no sequences for {kin_type}")

        with pytest.raises(
            RuntimeError, match="every kinase pool failed.*no sequences for ser_thr"
        ):
            _run_pools("kinase_mea", ("ser_thr",), enrichment)
