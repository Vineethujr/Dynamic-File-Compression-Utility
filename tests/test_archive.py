"""Unit and real-Zstandard integration tests for Step 8 batch/archive mode."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from dfc.archive import (
    ARCHIVE_SCHEMA_NAME,
    ArchiveError,
    ArchiveMetadata,
    ArchiveResult,
    compress_folder,
    verify_archive,
)
from dfc.cli import EXIT_ERROR, EXIT_OK, main
from dfc.compressors.base import CodecUnavailableError
from dfc.decompressors.zstd_decompressor import ZstdDecompressor

HAS_ZSTD = importlib.util.find_spec("zstandard") is not None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _decompress_tar_bytes(archive_path: Path) -> bytes:
    buf = io.BytesIO()
    with archive_path.open("rb") as src:
        ZstdDecompressor().decompress_stream(src, buf)
    return buf.getvalue()


def _read_tar_entries(tar_bytes: bytes) -> tuple[dict[str, bytes], set[str]]:
    files: dict[str, bytes] = {}
    dirs: set[str] = set()
    with tarfile.open(mode="r|", fileobj=io.BytesIO(tar_bytes)) as tar:
        for member in tar:
            if member.isdir():
                dirs.add(member.name)
            elif member.isfile():
                extracted = tar.extractfile(member)
                assert extracted is not None
                files[member.name] = extracted.read()
    return files, dirs


# ---------------------------------------------------------------------------
# 1–11: Multiple files, nested, many small files, large file, empty dir/subdir,
#       contents, TAR structure, Zstd decompression, metadata, SHA-256
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_01_02_06_07_08_09_10_11_folder_nested_and_empty_subdirs(tmp_path: Path) -> None:
    folder = tmp_path / "project"
    sub = folder / "src" / "pkg"
    empty_sub = folder / "empty_subdir"
    sub.mkdir(parents=True)
    empty_sub.mkdir(parents=True)

    f1 = folder / "README.md"
    f2 = sub / "module.py"
    f1.write_bytes(b"# Project README\n" * 10)
    f2.write_bytes(b"print('hello archive')\n" * 20)

    # Pre-existing .dfc manifest inside folder must be skipped automatically.
    (folder / "stale.txt.gz.dfc").write_text("{}", encoding="utf-8")

    result = compress_folder(folder)
    assert isinstance(result, ArchiveResult)
    assert isinstance(result.metadata, ArchiveMetadata)
    assert result.archive_path == tmp_path / "project.tar.zst"
    assert result.manifest_path == tmp_path / "project.tar.zst.dfc"
    assert result.archive_path.exists()
    assert result.manifest_path.exists()

    # Validate Zstd decompression via existing ZstdDecompressor into valid TAR stream.
    tar_bytes = _decompress_tar_bytes(result.archive_path)
    files, dirs = _read_tar_entries(tar_bytes)

    assert "project" in dirs
    assert "project/src" in dirs
    assert "project/src/pkg" in dirs
    assert "project/empty_subdir" in dirs
    assert files["project/README.md"] == f1.read_bytes()
    assert files["project/src/pkg/module.py"] == f2.read_bytes()
    assert "project/stale.txt.gz.dfc" not in files

    # Original files remain untouched.
    assert f1.read_bytes() == b"# Project README\n" * 10
    assert f2.read_bytes() == b"print('hello archive')\n" * 20

    # Validate archive metadata schema and hashes.
    mf = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert mf["schema_name"] == ARCHIVE_SCHEMA_NAME
    assert mf["archive_type"] == "tar.zst"
    assert mf["source_dir_name"] == "project"
    assert mf["archive_filename"] == "project.tar.zst"
    assert mf["codec"] == "zstd"
    assert mf["level"] == 8
    assert mf["file_count"] == 2
    assert mf["directory_count"] == 3  # src, src/pkg, empty_subdir
    assert mf["uncompressed_file_bytes"] == len(f1.read_bytes()) + len(f2.read_bytes())
    assert mf["compressed_size"] == result.archive_path.stat().st_size
    assert mf["archive_sha256"] == _sha256(result.archive_path.read_bytes())
    assert mf["tar_sha256"] == _sha256(tar_bytes)

    # Read-only archive verification passes without extracting.
    v_ok = verify_archive(result.manifest_path)
    assert v_ok.success is True
    assert v_ok.compressed_size_match is True
    assert v_ok.archive_checksum_match is True
    assert v_ok.tar_checksum_match is True

    # Corrupted archive fails verification cleanly.
    result.archive_path.write_bytes(result.archive_path.read_bytes()[:-4])
    v_bad = verify_archive(result.manifest_path)
    assert v_bad.success is False
    assert v_bad.compressed_size_match is False


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_03_many_small_files(tmp_path: Path) -> None:
    folder = tmp_path / "small_files"
    folder.mkdir()
    expected_total = 0
    for i in range(400):
        content = f"2026-12-28 INFO worker=batch item={i:04d} status=ok\n".encode("utf-8") * 4
        (folder / f"item_{i:04d}.log").write_bytes(content)
        expected_total += len(content)

    res = compress_folder(folder, level=6)
    assert res.metadata.file_count == 400
    assert res.metadata.uncompressed_file_bytes == expected_total
    # Cross-file redundancy inside TAR+Zstd should compress heavily.
    assert res.metadata.compressed_size < expected_total // 10

    files, _ = _read_tar_entries(_decompress_tar_bytes(res.archive_path))
    assert len(files) == 400
    assert files["small_files/item_0399.log"].endswith(b"item=0399 status=ok\n")


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_04_large_file_streaming(tmp_path: Path) -> None:
    folder = tmp_path / "large_dir"
    folder.mkdir()
    large_file = folder / "big.log"
    payload = b"2026-12-28 INFO service=dfc streaming_archive_payload=123456\n" * 40000  # ~2.4 MiB
    large_file.write_bytes(payload)

    res = compress_folder(folder, level=3)
    assert res.metadata.file_count == 1
    assert res.metadata.uncompressed_file_bytes == len(payload)
    files, _ = _read_tar_entries(_decompress_tar_bytes(res.archive_path))
    assert files["large_dir/big.log"] == payload


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_05_empty_directory(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_folder"
    empty_dir.mkdir()

    res = compress_folder(empty_dir)
    assert res.metadata.file_count == 0
    assert res.metadata.directory_count == 0
    assert res.metadata.uncompressed_file_bytes == 0
    assert res.archive_path.exists()

    files, dirs = _read_tar_entries(_decompress_tar_bytes(res.archive_path))
    assert files == {}
    assert "empty_folder" in dirs
    assert verify_archive(res.manifest_path).success is True


# ---------------------------------------------------------------------------
# 12–19: Errors, overwrite, cleanup, symlinks, self-inclusion, missing zstd
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_12_13_missing_source_and_invalid_destination(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        compress_folder(tmp_path / "does_not_exist")

    regular_file = tmp_path / "file.txt"
    regular_file.write_text("not a dir", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        compress_folder(regular_file)

    folder = tmp_path / "valid_dir"
    folder.mkdir()
    with pytest.raises(ValueError, match="must not equal source directory"):
        compress_folder(folder, dst=folder)

    out_dir = tmp_path / "existing_dir"
    out_dir.mkdir()
    with pytest.raises(IsADirectoryError):
        compress_folder(folder, dst=out_dir)

    with pytest.raises(ValueError):
        compress_folder(folder, level=99)


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_14_15_existing_destination_protection_and_overwrite(tmp_path: Path) -> None:
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "a.txt").write_text("first version\n", encoding="utf-8")

    first = compress_folder(folder)
    first_bytes = first.archive_path.read_bytes()

    with pytest.raises(FileExistsError):
        compress_folder(folder)
    assert first.archive_path.read_bytes() == first_bytes

    (folder / "b.txt").write_text("second version\n", encoding="utf-8")
    second = compress_folder(folder, overwrite=True)
    assert second.metadata.file_count == 2
    assert verify_archive(second.manifest_path).success is True


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_16_cleanup_after_compression_failure(tmp_path: Path) -> None:
    folder = tmp_path / "fail_dir"
    folder.mkdir()
    (folder / "a.txt").write_text("hello\n" * 10, encoding="utf-8")
    dst = tmp_path / "out.tar.zst"

    with mock.patch("dfc.archive.tarfile.open", side_effect=RuntimeError("boom")):
        with pytest.raises(ArchiveError, match="boom"):
            compress_folder(folder, dst=dst)

    assert not dst.exists()
    assert not Path(f"{dst}.dfc").exists()
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_17_symlink_handling(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("secret outside file", encoding="utf-8")

    folder = tmp_path / "src_dir"
    folder.mkdir()
    real_file = folder / "real.txt"
    real_file.write_text("inside file", encoding="utf-8")
    link_path = folder / "escape_link.txt"

    created_real_symlink = False
    try:
        os.symlink(outside, link_path)
        created_real_symlink = True
    except OSError:
        # Windows without Developer Mode / elevated symlink privilege: simulate symlink.
        link_path.write_text("fake symlink placeholder", encoding="utf-8")

    if created_real_symlink:
        res = compress_folder(folder)
    else:
        real_is_symlink = Path.is_symlink

        def fake_is_symlink(self: Path) -> bool:
            if self == link_path:
                return True
            return real_is_symlink(self)

        with mock.patch.object(Path, "is_symlink", fake_is_symlink):
            res = compress_folder(folder)

    assert res.metadata.file_count == 1
    assert res.metadata.symlinks_skipped == 1
    files, _ = _read_tar_entries(_decompress_tar_bytes(res.archive_path))
    assert "src_dir/real.txt" in files
    assert "src_dir/escape_link.txt" not in files


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_18_destination_inside_source_not_self_included(tmp_path: Path) -> None:
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "doc.txt").write_text("bundle content\n" * 20, encoding="utf-8")

    inside_dst = folder / "backup.tar.zst"
    res = compress_folder(folder, dst=inside_dst)

    assert inside_dst.exists()
    assert res.metadata.file_count == 1
    files, _ = _read_tar_entries(_decompress_tar_bytes(inside_dst))
    assert list(files.keys()) == ["bundle/doc.txt"]


def test_19_missing_optional_zstandard(tmp_path: Path) -> None:
    folder = tmp_path / "dir"
    folder.mkdir()
    with mock.patch(
        "dfc.archive._import_zstandard",
        side_effect=CodecUnavailableError("zstandard missing"),
    ):
        with pytest.raises(CodecUnavailableError, match="zstandard"):
            compress_folder(folder)


# ---------------------------------------------------------------------------
# CLI compress-folder integration tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_ZSTD, reason="Optional dependency 'zstandard' is not installed")
def test_cli_compress_folder_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "my_folder"
    folder.mkdir()
    (folder / "a.txt").write_text("alpha\n" * 30, encoding="utf-8")
    (folder / "b.txt").write_text("beta\n" * 30, encoding="utf-8")
    out = tmp_path / "backup.tar.zst"

    code = main(["compress-folder", str(folder), "--output", str(out), "--level", "10"])
    captured = capsys.readouterr()
    assert code == EXIT_OK
    assert "OK" in captured.out
    assert "Archive:" in captured.out
    assert "Level: 10" in captured.out
    assert "Files: 2" in captured.out
    assert "Ratio:" in captured.out
    assert "Time:" in captured.out
    assert out.exists()

    # Without --overwrite fails cleanly with exit 1.
    code2 = main(["compress-folder", str(folder), "--output", str(out)])
    err2 = capsys.readouterr().err
    assert code2 == EXIT_ERROR
    assert "exists" in err2.lower()

    # Help mentions compress-folder.
    help_code = main(["compress-folder", "--help"])
    help_out = capsys.readouterr().out
    assert help_code == EXIT_OK
    assert "usage: dfc compress-folder" in help_out
