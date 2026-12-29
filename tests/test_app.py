"""Tests for the Streamlit UI service layer, launcher, and app rendering."""

from __future__ import annotations

import importlib.util
import io
import json
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

import run as launcher
from ui_services import (
    compute_ratio,
    compute_space_saved_pct,
    run_compression,
    run_decompression,
    run_dictionary_training,
    run_folder_archive,
    run_verification,
    safe_basename,
    safe_relative_path,
)

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None
HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None


def _count_ui_temp_dirs() -> int:
    root = Path(tempfile.gettempdir())
    return sum(1 for p in root.glob("dfc-ui-*") if p.is_dir())


def test_safe_basename_and_relative_path_guards() -> None:
    assert safe_basename("report.log") == "report.log"
    assert safe_relative_path("logs/2026/app.log").as_posix() == "logs/2026/app.log"
    assert safe_relative_path("logs\\2026\\app.log").as_posix() == "logs/2026/app.log"

    for bad in ("../secret", "a/b.txt", "a\\b.txt", "C:evil", "/etc/passwd", "..", "."):
        with pytest.raises(ValueError):
            safe_basename(bad)

    for bad_rel in ("../escape.txt", "a/../b.txt", "/abs/file.txt", "C:/win/file.txt", ""):
        with pytest.raises(ValueError):
            safe_relative_path(bad_rel)


def test_ui_compress_verify_decompress_roundtrip() -> None:
    before_temps = _count_ui_temp_dirs()
    payload = (b"2026-12-28 INFO service=dfc event=ui_roundtrip status=ok\n") * 200

    comp = run_compression("service.log", payload, mode="balanced", codec="gzip", level=6)
    assert comp.codec == "gzip"
    assert comp.level == 6
    assert comp.original_size == len(payload)
    assert comp.compressed_size < len(payload)
    assert comp.compression_ratio == pytest.approx(comp.compressed_size / len(payload))
    assert comp.space_saved_pct > 0.0

    ver = run_verification(
        comp.output_filename,
        comp.output_bytes,
        comp.manifest_filename,
        comp.manifest_bytes,
    )
    assert ver.result.success is True
    assert ver.result.checksum_match is True
    assert ver.result.size_match is True
    assert ver.result.compressed_size_match is True

    dec = run_decompression(
        comp.output_filename,
        comp.output_bytes,
        manifest_bytes=comp.manifest_bytes,
        manifest_filename=comp.manifest_filename,
        verify_first=True,
    )
    assert dec.restored_bytes == payload
    assert dec.output_filename == "service.log"
    assert _count_ui_temp_dirs() == before_temps


def test_ui_empty_file_no_div_by_zero() -> None:
    assert compute_ratio(0, 0) == 0.0
    assert compute_space_saved_pct(0, 0) == 0.0

    comp = run_compression("empty.txt", b"", mode="auto")
    assert comp.codec == "store"
    assert comp.compression_ratio == 0.0
    assert comp.space_saved_pct == 0.0

    dec = run_decompression(
        comp.output_filename,
        comp.output_bytes,
        manifest_bytes=comp.manifest_bytes,
        verify_first=True,
    )
    assert dec.restored_bytes == b""


def test_ui_tampered_payload_fails_and_scrubs_temp_paths() -> None:
    comp = run_compression("data.txt", b"integrity check text\n" * 60, codec="store")
    tampered = bytearray(comp.output_bytes)
    tampered[5] ^= 0xFF

    ver = run_verification(
        comp.output_filename,
        bytes(tampered),
        comp.manifest_filename,
        comp.manifest_bytes,
    )
    assert ver.result.success is False
    assert ver.result.checksum_match is False
    for err in ver.result.errors:
        assert "dfc-ui-" not in err

    with pytest.raises(ValueError, match="verification failed") as exc_info:
        run_decompression(
            comp.output_filename,
            bytes(tampered),
            manifest_bytes=comp.manifest_bytes,
            verify_first=True,
        )
    assert "dfc-ui-" not in str(exc_info.value)


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_ui_parallel_zstd_and_dictionary_flow() -> None:
    corpus = [
        (
            f"events_{i}.ndjson",
            "".join(
                json.dumps(
                    {
                        "timestamp": f"2026-12-28T10:{i:02d}:{j % 60:02d}Z",
                        "svc": "billing-api",
                        "region": "us-east-1",
                        "event": "invoice_created",
                        "seq": j,
                        "ok": True,
                    }
                )
                + "\n"
                for j in range(50)
            ).encode("utf-8"),
        )
        for i in range(8)
    ]
    trained = run_dictionary_training(
        corpus,
        dict_size=8192,
        sample_size=2048,
        max_samples=120,
        output_filename="billing.dict",
    )
    assert trained.dict_id > 0
    assert trained.metadata.path == "billing.dict"

    target = corpus[0][1] * 4
    comp = run_compression(
        "target.ndjson",
        target,
        mode="balanced",
        codec="zstd",
        threads=2,
        chunk_size=8192,
        dict_bytes=trained.dict_bytes,
        dict_filename=trained.output_filename,
    )
    assert comp.dictionary_applied is True

    # Missing dictionary fails verification cleanly.
    ver_missing = run_verification(
        comp.output_filename,
        comp.output_bytes,
        comp.manifest_filename,
        comp.manifest_bytes,
    )
    assert ver_missing.result.success is False

    # Correct dictionary verifies and restores byte-identically.
    ver_ok = run_verification(
        comp.output_filename,
        comp.output_bytes,
        comp.manifest_filename,
        comp.manifest_bytes,
        dict_bytes=trained.dict_bytes,
        dict_filename=trained.output_filename,
    )
    assert ver_ok.result.success is True

    dec = run_decompression(
        comp.output_filename,
        comp.output_bytes,
        manifest_bytes=comp.manifest_bytes,
        dict_bytes=trained.dict_bytes,
        dict_filename=trained.output_filename,
        verify_first=True,
    )
    assert dec.restored_bytes == target


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_ui_folder_archive_preserves_subfolders_and_blocks_traversal() -> None:
    files = [
        ("logs/2026/app.log", b"2026-12-28 INFO app started\n" * 20),
        ("configs/settings.json", b'{"env":"prod","ok":true}\n'),
    ]
    out = run_folder_archive(files, folder_name="bundle", level=6)
    assert out.verification.success is True
    assert out.metadata.file_count == 2
    assert out.archive_filename == "bundle.tar.zst"
    assert out.manifest_filename == "bundle.tar.zst.dfc"

    # Confirm relative paths inside the TAR stream match.
    from dfc.decompressors.zstd_decompressor import ZstdDecompressor

    tar_buf = io.BytesIO()
    ZstdDecompressor().decompress_stream(io.BytesIO(out.archive_bytes), tar_buf)
    tar_buf.seek(0)
    with tarfile.open(fileobj=tar_buf, mode="r|") as tar:
        names = {m.name for m in tar}
    assert "bundle/logs/2026/app.log" in names
    assert "bundle/configs/settings.json" in names

    with pytest.raises(ValueError, match="traversal"):
        run_folder_archive([("../escape.txt", b"nope")], folder_name="bundle", level=3)


def test_launcher_handles_missing_streamlit(capsys: pytest.CaptureFixture[str]) -> None:
    with patch("run.importlib.util.find_spec", return_value=None):
        code = launcher.main()
    assert code == 1
    captured = capsys.readouterr()
    assert "Streamlit is not installed" in captured.err


def test_launcher_invokes_streamlit_with_current_python() -> None:
    with patch("run.importlib.util.find_spec", return_value=object()), patch(
        "run.subprocess.call", return_value=0
    ) as mock_call:
        code = launcher.main()
    assert code == 0
    invoked = mock_call.call_args[0][0]
    assert invoked[1:4] == ["-m", "streamlit", "run"]
    assert invoked[4].endswith("app.py")


@pytest.mark.skipif(not HAS_STREAMLIT, reason="Streamlit is not installed")
def test_streamlit_app_renders_all_pages_without_exceptions() -> None:
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=15)
    at.run()
    assert not at.exception

    pages = [
        "Overview",
        "Compress File",
        "Decompress & Verify",
        "Dictionary Training",
        "Folder Archive",
        "Statistics & Benchmarks",
    ]
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception while rendering page '{page}': {at.exception}"
