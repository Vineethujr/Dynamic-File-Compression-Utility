"""Tests for Step 7 command-line interface (dfc.cli)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest import mock

import pytest

from dfc.cli import EXIT_ERROR, EXIT_OK, EXIT_USAGE, EXIT_VERIFY_FAIL, main
from dfc.compressors.base import CodecUnavailableError

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None


def _run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ---------------------------------------------------------------------------
# 1–2: Help output (main + all four subcommands)
# ---------------------------------------------------------------------------


def test_01_main_help(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run_cli(["--help"], capsys)
    assert code == EXIT_OK
    for sub in ("compress", "decompress", "verify", "train-dict"):
        assert sub in out


@pytest.mark.parametrize("subcmd", ["compress", "decompress", "verify", "train-dict"])
def test_02_subcommand_help(subcmd: str, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run_cli([subcmd, "--help"], capsys)
    assert code == EXIT_OK
    assert f"usage: dfc {subcmd}" in out


# ---------------------------------------------------------------------------
# 3–6, 13–15: Single-file, directory, recursive, mixed failure, overwrite, empty
# ---------------------------------------------------------------------------


def test_03_single_file_compression(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "document.csv"
    raw = ("id,name,score\n" + "".join(f"{i},user_{i},{i * 5}\n" for i in range(60))).encode("utf-8")
    src.write_bytes(raw)

    code, out, err = _run_cli(["compress", str(src), "--mode", "auto"], capsys)
    assert code == EXIT_OK
    assert err == ""
    assert "OK document.csv" in out
    assert "Codec:" in out
    assert "Level:" in out
    assert "Original:" in out
    assert "Compressed:" in out
    assert "Ratio:" in out
    assert "Time:" in out
    # Original file remains intact.
    assert src.read_bytes() == raw
    manifests = list(tmp_path.glob("document.csv.*.dfc"))
    assert len(manifests) == 1


def test_04_directory_compression_skips_nested_and_generated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.log"
    f1.write_text("alpha text line\n" * 20, encoding="utf-8")
    f2.write_text("2026-12-28 INFO event=ok\n" * 20, encoding="utf-8")

    nested = tmp_path / "sub"
    nested.mkdir()
    f3 = nested / "c.txt"
    f3.write_text("nested content\n" * 20, encoding="utf-8")

    # Pre-existing manifest should be ignored as input.
    stale_mf = tmp_path / "old.txt.gz.dfc"
    stale_mf.write_text("{}", encoding="utf-8")

    code, out, _ = _run_cli(["compress", str(tmp_path), "--mode", "fast"], capsys)
    assert code == EXIT_OK
    assert "Summary: 2 succeeded, 0 failed, 2 total" in out
    assert list(nested.glob("*.dfc")) == []
    assert not list(tmp_path.glob("old.txt.gz.dfc.*.dfc"))

    # Running again without --overwrite must not overwrite existing outputs.
    existing_outputs = {p: p.read_bytes() for p in tmp_path.glob("*.zst")}
    code2, _, err2 = _run_cli(["compress", str(tmp_path), "--mode", "fast"], capsys)
    assert code2 == EXIT_ERROR
    assert "exists" in err2.lower()
    assert all(p.read_bytes() == data for p, data in existing_outputs.items())


def test_05_recursive_directory_compression(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "data"
    nested = root / "nested" / "deep"
    nested.mkdir(parents=True)
    (root / "top.txt").write_text("top level\n" * 10, encoding="utf-8")
    (nested / "leaf.txt").write_text("deep leaf\n" * 10, encoding="utf-8")

    out_dir = tmp_path / "out"
    code, out, _ = _run_cli(
        ["compress", str(root), "--recursive", "--mode", "balanced", "--output-dir", str(out_dir)],
        capsys,
    )
    assert code == EXIT_OK
    assert "Summary: 2 succeeded, 0 failed, 2 total" in out
    assert len(list(out_dir.glob("top.txt.*.dfc"))) == 1
    assert len(list((out_dir / "nested" / "deep").glob("leaf.txt.*.dfc"))) == 1


def test_06_mixed_successful_and_failed_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = tmp_path / "good.txt"
    bad = tmp_path / "bad.txt"
    good.write_text("good file content\n" * 20, encoding="utf-8")
    bad.write_text("bad file content\n" * 20, encoding="utf-8")

    from dfc.cli import _compress_single_file as real_compress

    def fail_on_bad(source: Path, **kwargs):
        if source.name == "bad.txt":
            raise PermissionError("Access denied")
        return real_compress(source, **kwargs)

    with mock.patch("dfc.cli._compress_single_file", side_effect=fail_on_bad):
        code, out, err = _run_cli(["compress", str(tmp_path), "--mode", "auto"], capsys)

    assert code == EXIT_ERROR
    assert "Summary: 1 succeeded, 1 failed, 2 total" in out
    assert "FAIL bad.txt" in err
    assert "Failed files:" in err
    assert good.exists() and bad.exists()


def test_13_14_existing_output_protection_and_explicit_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "note.txt"
    src.write_text("immutable original\n" * 10, encoding="utf-8")
    dest = tmp_path / "custom.gz"

    code1, _, _ = _run_cli(
        ["compress", str(src), "--codec", "gzip", "--output", str(dest)], capsys
    )
    assert code1 == EXIT_OK

    # Without --overwrite: exit 1 and keep existing output untouched.
    dest_before = dest.read_bytes()
    code2, _, err2 = _run_cli(
        ["compress", str(src), "--codec", "gzip", "--output", str(dest)], capsys
    )
    assert code2 == EXIT_ERROR
    assert "exists" in err2.lower()
    assert dest.read_bytes() == dest_before

    # With --overwrite: succeeds cleanly.
    code3, out3, _ = _run_cli(
        ["compress", str(src), "--codec", "gzip", "--output", str(dest), "--overwrite"], capsys
    )
    assert code3 == EXIT_OK
    assert "OK note.txt" in out3


def test_15_empty_file_compression(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")

    code, out, _ = _run_cli(["compress", str(empty), "--mode", "auto"], capsys)
    assert code == EXIT_OK
    assert "Ratio: 0.000" in out
    assert "Original: 0 B" in out


# ---------------------------------------------------------------------------
# 7–9: Decompress, verify success, verify failure
# ---------------------------------------------------------------------------


def test_07_08_09_decompress_and_verify_round_trip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "report.txt"
    raw = b"DFC CLI verification line.\n" * 40
    src.write_bytes(raw)
    comp_dest = tmp_path / "report.txt.gz"
    mf_path = Path(f"{comp_dest}.dfc")

    assert _run_cli(
        ["compress", str(src), "--codec", "gzip", "--output", str(comp_dest)], capsys
    )[0] == EXIT_OK

    # Verify success -> exit 0
    v_code, v_out, _ = _run_cli(["verify", str(mf_path)], capsys)
    assert v_code == EXIT_OK
    assert "VERIFIED report.txt.gz.dfc" in v_out
    assert "Compressed size: OK" in v_out
    assert "SHA-256: OK" in v_out

    # Decompress to new file -> exit 0
    restored = tmp_path / "restored.txt"
    d_code, d_out, _ = _run_cli(
        ["decompress", str(comp_dest), "--output", str(restored)], capsys
    )
    assert d_code == EXIT_OK
    assert "OK" in d_out
    assert restored.read_bytes() == raw
    assert comp_dest.exists()

    # Decompress existing destination without --overwrite -> exit 1
    d_fail, _, d_err = _run_cli(
        ["decompress", str(comp_dest), "--output", str(restored)], capsys
    )
    assert d_fail == EXIT_ERROR
    assert "exists" in d_err.lower()

    # Corrupt compressed file -> verify returns EXIT_VERIFY_FAIL (3)
    comp_dest.write_bytes(comp_dest.read_bytes()[:-4])
    vf_code, vf_out, vf_err = _run_cli(["verify", str(mf_path)], capsys)
    assert vf_code == EXIT_VERIFY_FAIL
    assert "FAILED report.txt.gz.dfc" in vf_out
    assert "ERROR:" in vf_err


# ---------------------------------------------------------------------------
# 10, 18: Dictionary training (success + insufficient samples)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_10_train_dict_and_use_in_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = tmp_path / "samples"
    corpus.mkdir()
    for i in range(8):
        text = "".join(
            f"2026-12-28T10:{i:02d}:{j % 60:02d}Z INFO service=dfc route=/items/{j} status=200\n"
            for j in range(45)
        )
        (corpus / f"app_{i}.log").write_text(text, encoding="utf-8")

    dict_out = tmp_path / "logs.dict"
    code, out, _ = _run_cli(
        ["train-dict", "--glob", str(corpus / "*.log"), "--size", "8192", "--output", str(dict_out)],
        capsys,
    )
    assert code == EXIT_OK
    assert "OK dictionary trained" in out
    assert "Dictionary ID:" in out
    assert "Source files: 8" in out
    assert "Samples used:" in out
    assert dict_out.exists()

    # Use trained dictionary via CLI compress -> verify -> decompress.
    target = tmp_path / "events.log"
    target.write_bytes((corpus / "app_0.log").read_bytes() * 2)
    zst_out = tmp_path / "events.zst"
    c_code, _, _ = _run_cli(
        ["compress", str(target), "--codec", "zstd", "--dict", str(dict_out), "--output", str(zst_out)],
        capsys,
    )
    assert c_code == EXIT_OK

    v_code, v_out, _ = _run_cli(["verify", f"{zst_out}.dfc", "--dict", str(dict_out)], capsys)
    assert v_code == EXIT_OK
    assert "Dictionary: used" in v_out

    restored = tmp_path / "events_restored.log"
    d_code, d_out, _ = _run_cli(
        ["decompress", str(zst_out), "--output", str(restored), "--dict", str(dict_out)],
        capsys,
    )
    assert d_code == EXIT_OK
    assert "Dictionary ID:" in d_out
    assert restored.read_bytes() == target.read_bytes()


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_18_train_dict_insufficient_samples(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tiny = tmp_path / "tiny.log"
    tiny.write_text("too short\n", encoding="utf-8")

    code, _, err = _run_cli(
        ["train-dict", str(tiny), "--size", "4096"], capsys
    )
    assert code == EXIT_ERROR
    assert "insufficient" in err.lower()


# ---------------------------------------------------------------------------
# 11–12, 16–17: Missing paths, invalid modes, exit codes, missing optional codec
# ---------------------------------------------------------------------------


def test_11_missing_input_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c_code, _, c_err = _run_cli(["compress", str(tmp_path / "nope.txt")], capsys)
    assert c_code == EXIT_ERROR
    assert "does not exist" in c_err.lower()

    d_code, _, d_err = _run_cli(["decompress", str(tmp_path / "nope.gz")], capsys)
    assert d_code == EXIT_ERROR
    assert "does not exist" in d_err.lower()

    v_code, _, _ = _run_cli(["verify", str(tmp_path / "nope.dfc")], capsys)
    assert v_code == EXIT_VERIFY_FAIL


def test_12_16_invalid_mode_and_usage_exit_code(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "x.txt"
    src.write_text("abc", encoding="utf-8")

    code, _, err = _run_cli(["compress", str(src), "--mode", "turbo"], capsys)
    assert code == EXIT_USAGE
    assert "invalid choice" in err.lower()

    code2, _, err2 = _run_cli(["train-dict"], capsys)
    assert code2 == EXIT_USAGE
    assert "provide --glob" in err2.lower()


def test_17_missing_optional_codec_dependency(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "data.txt"
    src.write_text("hello world\n" * 10, encoding="utf-8")

    with mock.patch("dfc.cli.compress_file", side_effect=CodecUnavailableError("zstd not installed")):
        code, _, err = _run_cli(["compress", str(src), "--codec", "zstd"], capsys)
    assert code == EXIT_ERROR
    assert "zstd not installed" in err

    with mock.patch("dfc.cli.train_dictionary", side_effect=CodecUnavailableError("zstd missing")):
        code2, _, err2 = _run_cli(["train-dict", str(src)], capsys)
    assert code2 == EXIT_ERROR
    assert "zstd missing" in err2


def test_no_traceback_on_expected_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run_cli(["compress", str(tmp_path / "missing.txt")], capsys)
    assert code == EXIT_ERROR
    assert "Traceback" not in err
