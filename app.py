"""Streamlit web interface for the Dynamic File Compression Utility (DFC)."""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import streamlit as st

import dfc
from ui_services import (
    format_bytes,
    get_codec_info,
    list_saved_benchmark_reports,
    load_benchmark_report,
    run_compression,
    run_decompression,
    run_dictionary_training,
    run_folder_archive,
    run_verification,
)

PAGES = (
    "Overview",
    "Compress File",
    "Decompress & Verify",
    "Dictionary Training",
    "Folder Archive",
    "Statistics & Benchmarks",
)

CLI_MODES = ("auto", "fast", "balanced", "max")


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .dfc-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #0f766e 100%);
            color: #f8fafc;
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .dfc-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #f8fafc;
        }
        .dfc-hero p {
            margin: 0;
            color: #cbd5e1;
            font-size: 0.98rem;
        }
        .dfc-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.14);
            color: #e2e8f0;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            margin-right: 0.4rem;
            margin-top: 0.75rem;
        }
        .dfc-card {
            background: var(--secondary-background-color, rgba(128, 128, 128, 0.12));
            color: var(--text-color, inherit);
            border: 1px solid rgba(128, 128, 128, 0.28);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
        }
        div[data-testid="stMetric"] {
            background: var(--secondary-background-color, rgba(128, 128, 128, 0.12));
            color: var(--text-color, inherit);
            border: 1px solid rgba(128, 128, 128, 0.28);
            padding: 0.75rem 0.95rem;
            border-radius: 10px;
        }
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricDelta"] {
            color: var(--text-color, inherit);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "last_compression" not in st.session_state:
        st.session_state["last_compression"] = None
    if "last_decompression" not in st.session_state:
        st.session_state["last_decompression"] = None
    if "last_verification" not in st.session_state:
        st.session_state["last_verification"] = None
    if "last_dictionary" not in st.session_state:
        st.session_state["last_dictionary"] = None
    if "last_archive" not in st.session_state:
        st.session_state["last_archive"] = None


def _record_event(event: dict[str, Any]) -> None:
    st.session_state["history"].append(event)


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown("### DFC Control Panel")
        st.caption(f"Dynamic File Compression Utility v{dfc.__version__}")
        page = st.radio("Navigation", PAGES, index=0, label_visibility="collapsed")

        st.divider()
        codec_info = get_codec_info()
        st.markdown("**Codec Availability**")
        for name, info in codec_info.items():
            icon = "OK" if info["available"] else "Missing"
            tag = "optional" if info["optional"] else "built-in"
            st.caption(f"`{name}` — {icon} ({tag})")

        st.divider()
        count = len(st.session_state["history"])
        st.caption(f"Session operations: **{count}**")
        if count > 0 and st.button("Clear session history", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()
    return page


def _render_overview() -> None:
    st.markdown(
        """
        <div class="dfc-hero">
            <h1>Dynamic File Compression Utility (DFC)</h1>
            <p>Content-aware, streaming-first lossless compression with SHA-256 manifest verification,
            optional Zstandard dictionaries, and TAR+Zstandard folder archiving.</p>
            <span class="dfc-badge">Detector</span>
            <span class="dfc-badge">Strategy</span>
            <span class="dfc-badge">Streaming Codecs</span>
            <span class="dfc-badge">SHA-256 Verifier</span>
            <span class="dfc-badge">TAR + Zstd</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    codec_info = get_codec_info()
    available_count = sum(1 for item in codec_info.values() if item["available"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Available Codecs", f"{available_count} / {len(codec_info)}")
    c2.metric("Compression Modes", "4 UI / 6 API")
    c3.metric("Manifest Schema", "v1.0.0 (.dfc)")
    c4.metric("Session Operations", str(len(st.session_state["history"])))

    left, right = st.columns(2)
    with left:
        st.subheader("Pipeline Architecture")
        st.markdown(
            """
            1. **Detector** — Magic bytes, supplementary MIME, bounded head/middle/tail sampling, entropy, text & delimiter analysis.
            2. **Strategy** — Selects codec, level, chunk size, threads, and store/compress plan from `DetectionResult`.
            3. **Compressor** — Bounded-memory streaming adapters (`gzip`, `bz2`, `lzma`, `zstd`, `brotli`, `store`) with order-preserving parallel Zstd frames.
            4. **Manifest** — Atomic `.dfc` JSON metadata recording codec, level, sizes, SHA-256, framing, and dictionary ID.
            5. **Verifier & Decompressor** — Validates compressed size, restored size, SHA-256, and dictionary ID without exposing partial outputs.
            """
        )
    with right:
        st.subheader("Available Codecs")
        rows = [
            {
                "Codec": name,
                "Status": "Available" if info["available"] else "Not Installed",
                "Level Range": f"{info['min_level']}..{info['max_level']}",
                "Default Level": info["default_level"],
                "Dictionary": "Yes" if info["supports_dict"] else "No",
                "Type": "Optional" if info["optional"] else "Standard",
            }
            for name, info in codec_info.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.info(
        "All uploaded files are processed in temporary sandboxes that are deleted immediately "
        "after each operation finishes. Original files are never modified."
    )


def _render_compress() -> None:
    st.header("Compress File")
    st.write("Upload a file, let DFC auto-select the best codec or override settings explicitly, and download both the compressed output and its `.dfc` manifest.")

    uploaded = st.file_uploader("Choose a file to compress", type=None, key="compress_uploader")
    codec_info = get_codec_info()

    col1, col2, col3 = st.columns(3)
    with col1:
        mode = st.selectbox("Compression mode", CLI_MODES, index=0)
    with col2:
        codec_choices = ["auto (strategy)"] + list(codec_info.keys())
        codec_selection = st.selectbox("Codec", codec_choices, index=0)
        selected_codec = None if codec_selection == "auto (strategy)" else codec_selection
    with col3:
        max_threads = max(1, min(16, os.cpu_count() or 4))
        threads = st.slider(
            "Parallel threads (Zstd multi-frame)",
            min_value=1,
            max_value=max_threads,
            value=1,
            help="Independent RFC 8878 parallel framing is used for Zstandard when threads > 1.",
        )

    level: int | None = None
    if selected_codec is not None:
        spec = codec_info[selected_codec]
        if not spec["available"]:
            st.warning(f"Codec `{selected_codec}` is not installed in this environment.")
        if spec["min_level"] == spec["max_level"]:
            level = spec["default_level"]
            st.caption(f"`{selected_codec}` uses fixed level `{level}` (uncompressed passthrough).")
        else:
            use_custom_level = st.checkbox("Override compression level", value=False)
            if use_custom_level:
                level = st.slider(
                    f"Compression level ({selected_codec})",
                    min_value=spec["min_level"],
                    max_value=spec["max_level"],
                    value=spec["default_level"],
                )
    else:
        st.caption("Level is selected automatically by Strategy based on detected content and mode.")

    dict_upload = None
    if selected_codec in (None, "zstd"):
        with st.expander("Optional: Zstandard dictionary (.dict)"):
            dict_upload = st.file_uploader(
                "Upload a trained .dict file (optional)",
                type=["dict"],
                key="compress_dict_uploader",
            )

    if st.button("Compress File", type="primary", disabled=(uploaded is None)):
        assert uploaded is not None
        progress = st.progress(0, text="Reading uploaded file...")
        try:
            raw_data = uploaded.getvalue()
            progress.progress(25, text="Detecting content and executing compression pipeline...")
            dict_bytes = dict_upload.getvalue() if dict_upload is not None else None
            dict_name = dict_upload.name if dict_upload is not None else None

            res = run_compression(
                uploaded.name,
                raw_data,
                mode=mode,
                codec=selected_codec,
                level=level,
                threads=threads,
                dict_bytes=dict_bytes,
                dict_filename=dict_name,
            )
            progress.progress(100, text="Compression complete.")
            st.session_state["last_compression"] = res
            _record_event(
                {
                    "operation": "compress",
                    "filename": res.source_filename,
                    "codec": res.codec,
                    "level": res.level,
                    "original_size": res.original_size,
                    "compressed_size": res.compressed_size,
                    "ratio": round(res.compression_ratio, 4),
                    "space_saved_pct": round(res.space_saved_pct, 2),
                    "elapsed_s": round(res.elapsed_s, 4),
                }
            )
        except Exception as exc:
            progress.empty()
            st.error(f"Compression failed: {exc}")

    res = st.session_state.get("last_compression")
    if res is not None:
        st.success(f"Compressed `{res.source_filename}` using `{res.codec}` (level `{res.level}`).")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Original", format_bytes(res.original_size))
        m2.metric("Compressed", format_bytes(res.compressed_size))
        m3.metric("Ratio (C/O)", f"{res.compression_ratio:.3f}")
        m4.metric("Space Saved", f"{res.space_saved_pct:.1f}%")
        m5.metric("Time", f"{res.elapsed_s:.3f}s")

        d1, d2 = st.columns(2)
        d1.download_button(
            f"Download {res.output_filename}",
            data=res.output_bytes,
            file_name=res.output_filename,
            mime="application/octet-stream",
            use_container_width=True,
        )
        d2.download_button(
            f"Download {res.manifest_filename}",
            data=res.manifest_bytes,
            file_name=res.manifest_filename,
            mime="application/json",
            use_container_width=True,
        )

        with st.expander("Detection & Manifest Details"):
            col_det, col_mf = st.columns(2)
            with col_det:
                st.markdown("**DetectionResult**")
                st.json(res.detection.to_dict())
            with col_mf:
                st.markdown("**Generated `.dfc` Manifest**")
                st.json(res.manifest_dict)


def _render_decompress_verify() -> None:
    st.header("Decompress & Verify")
    tab_verify, tab_decompress = st.tabs(["Verify Integrity", "Decompress / Restore"])

    with tab_verify:
        st.write("Upload both the compressed/stored file and its `.dfc` manifest to verify compressed size, restored size, SHA-256 checksum, and dictionary ID.")
        v_col1, v_col2 = st.columns(2)
        with v_col1:
            v_comp = st.file_uploader("Compressed or stored file", key="verify_comp")
        with v_col2:
            v_manifest = st.file_uploader("Sidecar manifest (.dfc)", type=["dfc", "json"], key="verify_mf")
        v_dict = st.file_uploader(
            "Zstandard dictionary (.dict) — required if dictionary-compressed",
            type=["dict"],
            key="verify_dict",
        )

        if st.button("Verify Integrity", type="primary", disabled=(v_comp is None or v_manifest is None)):
            assert v_comp is not None and v_manifest is not None
            try:
                out = run_verification(
                    v_comp.name,
                    v_comp.getvalue(),
                    v_manifest.name,
                    v_manifest.getvalue(),
                    dict_bytes=v_dict.getvalue() if v_dict is not None else None,
                    dict_filename=v_dict.name if v_dict is not None else None,
                )
                st.session_state["last_verification"] = out
                _record_event(
                    {
                        "operation": "verify",
                        "filename": v_comp.name,
                        "codec": out.result.codec or "unknown",
                        "level": 0,
                        "original_size": out.result.original_size or 0,
                        "compressed_size": out.result.actual_compressed_size or 0,
                        "ratio": 0.0,
                        "space_saved_pct": 0.0,
                        "elapsed_s": round(out.elapsed_s, 4),
                    }
                )
            except Exception as exc:
                st.error(f"Verification error: {exc}")

        v_out = st.session_state.get("last_verification")
        if v_out is not None:
            vr = v_out.result
            if vr.success:
                st.success(f"VERIFIED — Integrity check passed in {v_out.elapsed_s:.3f}s.")
            else:
                st.error("FAILED — Integrity check did not pass.")
                for err in vr.errors:
                    st.write(f"- {err}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Codec", vr.codec or "unknown")
            m2.metric("Compressed Size", "OK" if vr.compressed_size_match else "MISMATCH")
            m3.metric("Restored Size", "OK" if vr.size_match else "MISMATCH")
            m4.metric("SHA-256", "OK" if vr.checksum_match else "MISMATCH")

            with st.expander("Full VerificationResult"):
                st.json(vr.to_dict())

    with tab_decompress:
        st.write("Upload a compressed/stored file. When a `.dfc` manifest is provided, integrity verification runs before releasing the restored file.")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            d_comp = st.file_uploader("Compressed or stored file", key="dec_comp")
        with d_col2:
            d_manifest = st.file_uploader(
                "Sidecar manifest (.dfc, recommended)",
                type=["dfc", "json"],
                key="dec_mf",
            )
        d_col3, d_col4 = st.columns(2)
        with d_col3:
            codec_choices = ["auto (manifest/extension)"] + list(get_codec_info().keys())
            d_codec_sel = st.selectbox("Codec override", codec_choices, index=0, key="dec_codec")
            d_codec = None if d_codec_sel.startswith("auto") else d_codec_sel
        with d_col4:
            d_dict = st.file_uploader("Zstandard dictionary (.dict, if required)", type=["dict"], key="dec_dict")

        verify_before = st.checkbox(
            "Verify manifest integrity before restoring (recommended)",
            value=True,
            disabled=(d_manifest is None),
        )

        if st.button("Decompress File", type="primary", disabled=(d_comp is None)):
            assert d_comp is not None
            try:
                out = run_decompression(
                    d_comp.name,
                    d_comp.getvalue(),
                    manifest_bytes=d_manifest.getvalue() if d_manifest is not None else None,
                    manifest_filename=d_manifest.name if d_manifest is not None else None,
                    codec=d_codec,
                    dict_bytes=d_dict.getvalue() if d_dict is not None else None,
                    dict_filename=d_dict.name if d_dict is not None else None,
                    verify_first=verify_before,
                )
                st.session_state["last_decompression"] = out
                _record_event(
                    {
                        "operation": "decompress",
                        "filename": out.source_filename,
                        "codec": out.codec,
                        "level": 0,
                        "original_size": out.restored_size,
                        "compressed_size": out.source_size,
                        "ratio": round(out.source_size / out.restored_size, 4) if out.restored_size > 0 else 0.0,
                        "space_saved_pct": 0.0,
                        "elapsed_s": round(out.elapsed_s, 4),
                    }
                )
            except Exception as exc:
                st.error(f"Decompression failed: {exc}")

        d_out = st.session_state.get("last_decompression")
        if d_out is not None:
            st.success(f"Restored `{d_out.output_filename}` using `{d_out.codec}`.")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Codec", d_out.codec)
            m2.metric("Input Size", format_bytes(d_out.source_size))
            m3.metric("Restored Size", format_bytes(d_out.restored_size))
            m4.metric("Time", f"{d_out.elapsed_s:.3f}s")
            st.caption(f"Restored SHA-256: `{d_out.sha256}`")
            st.download_button(
                f"Download {d_out.output_filename}",
                data=d_out.restored_bytes,
                file_name=d_out.output_filename,
                mime="application/octet-stream",
                use_container_width=True,
            )


def _render_dictionary_training() -> None:
    st.header("Dictionary Training (Zstandard)")
    st.write("Train an optional `.dict` file from repetitive text corpora (logs, JSON, NDJSON, CSV) using bounded deterministic sampling.")

    corpus = st.file_uploader(
        "Upload training corpus files",
        accept_multiple_files=True,
        key="dict_corpus",
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        dict_size = st.number_input("Target dict size (bytes)", min_value=256, max_value=1024 * 1024, value=16384, step=1024)
    with c2:
        sample_size = st.number_input("Sample size (bytes)", min_value=64, max_value=65536, value=2048, step=256)
    with c3:
        max_samples = st.number_input("Max samples", min_value=5, max_value=5000, value=500, step=50)
    with c4:
        out_name = st.text_input("Output filename", value="corpus.dict")

    if st.button("Train Dictionary", type="primary", disabled=(not corpus)):
        try:
            items = [(f.name, f.getvalue()) for f in corpus]
            res = run_dictionary_training(
                items,
                dict_size=int(dict_size),
                sample_size=int(sample_size),
                max_samples=int(max_samples),
                output_filename=out_name,
            )
            st.session_state["last_dictionary"] = res
        except Exception as exc:
            st.error(f"Dictionary training failed: {exc}")

    res = st.session_state.get("last_dictionary")
    if res is not None:
        st.success(f"Dictionary trained successfully (`dict_id={res.dict_id}`).")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Dictionary ID", str(res.dict_id))
        m2.metric("Actual Size", format_bytes(res.metadata.dict_size))
        m3.metric("Source Files", str(res.metadata.source_file_count))
        m4.metric("Samples Used", str(res.metadata.sample_count))
        st.download_button(
            f"Download {res.output_filename}",
            data=res.dict_bytes,
            file_name=res.output_filename,
            mime="application/octet-stream",
            use_container_width=True,
        )


def _render_folder_archive() -> None:
    st.header("Folder Archive (TAR + Zstandard)")
    st.write("Upload multiple files to create a streaming `.tar.zst` archive with automatic SHA-256 verification. Archive extraction is intentionally omitted for safety.")

    uploads = st.file_uploader(
        "Upload files to include in the archive",
        accept_multiple_files=True,
        key="archive_uploads",
    )
    c1, c2 = st.columns([2, 1])
    with c1:
        folder_name = st.text_input("Archive root folder name", value="archive_bundle")
    with c2:
        level = st.slider("Zstandard level", min_value=1, max_value=22, value=8)

    rel_overrides: dict[str, str] = {}
    if uploads:
        with st.expander("Optional: Organize files into subfolders"):
            st.caption("Edit relative POSIX paths (e.g. `logs/2026/app.log`). Traversal segments like `..` are rejected.")
            table_df = pd.DataFrame(
                [{"Uploaded File": f.name, "Archive Relative Path": f.name} for f in uploads]
            )
            edited = st.data_editor(
                table_df,
                disabled=["Uploaded File"],
                hide_index=True,
                use_container_width=True,
                key="archive_path_editor",
            )
            for row in edited.to_dict(orient="records"):
                rel_overrides[str(row["Uploaded File"])] = str(row["Archive Relative Path"])

    if st.button("Create .tar.zst Archive", type="primary", disabled=(not uploads)):
        try:
            items: list[tuple[str, bytes]] = []
            seen: set[str] = set()
            for idx, f in enumerate(uploads):
                rel = rel_overrides.get(f.name, f.name)
                if rel in seen:
                    p = rel.rsplit(".", 1)
                    rel = f"{p[0]}_{idx}.{p[1]}" if len(p) == 2 else f"{rel}_{idx}"
                seen.add(rel)
                items.append((rel, f.getvalue()))

            out = run_folder_archive(items, folder_name=folder_name, level=level)
            st.session_state["last_archive"] = out
            _record_event(
                {
                    "operation": "archive",
                    "filename": out.archive_filename,
                    "codec": "zstd (tar.zst)",
                    "level": out.metadata.level,
                    "original_size": out.original_bytes,
                    "compressed_size": out.compressed_bytes,
                    "ratio": round(out.compression_ratio, 4),
                    "space_saved_pct": round(out.space_saved_pct, 2),
                    "elapsed_s": round(out.elapsed_s, 4),
                }
            )
        except Exception as exc:
            st.error(f"Archive creation failed: {exc}")

    out = st.session_state.get("last_archive")
    if out is not None:
        if out.verification.success:
            st.success(f"Created and verified `{out.archive_filename}`.")
        else:
            st.warning(f"Created `{out.archive_filename}`, but verification reported issues.")
            for err in out.verification.errors:
                st.write(f"- {err}")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Files", str(out.metadata.file_count))
        m2.metric("Original", format_bytes(out.original_bytes))
        m3.metric("Archive Size", format_bytes(out.compressed_bytes))
        m4.metric("Ratio (C/O)", f"{out.compression_ratio:.3f}")
        m5.metric("Time", f"{out.elapsed_s:.3f}s")

        d1, d2 = st.columns(2)
        d1.download_button(
            f"Download {out.archive_filename}",
            data=out.archive_bytes,
            file_name=out.archive_filename,
            mime="application/octet-stream",
            use_container_width=True,
        )
        d2.download_button(
            f"Download {out.manifest_filename}",
            data=out.manifest_bytes,
            file_name=out.manifest_filename,
            mime="application/json",
            use_container_width=True,
        )

        with st.expander("Archive Metadata & Verification"):
            st.json(
                {
                    "metadata": out.metadata.to_dict(),
                    "verification": out.verification.to_dict(),
                }
            )


def _render_analytics() -> None:
    st.header("Statistics & Benchmarks")
    tab_session, tab_saved = st.tabs(["Current Session", "Saved Benchmark Reports"])

    with tab_session:
        history = st.session_state["history"]
        if not history:
            st.info("No operations recorded yet in this session. Compress, decompress, verify, or archive a file to populate live metrics.")
        else:
            df = pd.DataFrame(history)
            comp_df = df[df["operation"].isin(["compress", "archive"])]
            total_orig = int(comp_df["original_size"].sum()) if not comp_df.empty else 0
            total_comp = int(comp_df["compressed_size"].sum()) if not comp_df.empty else 0
            avg_ratio = (total_comp / total_orig) if total_orig > 0 else 0.0
            saved_pct = ((total_orig - total_comp) / total_orig * 100.0) if total_orig > 0 else 0.0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Original (C+A)", format_bytes(total_orig))
            k2.metric("Total Compressed (C+A)", format_bytes(total_comp))
            k3.metric("Aggregate Ratio (C/O)", f"{avg_ratio:.3f}")
            k4.metric("Space Saved", f"{saved_pct:.1f}%")

            if not comp_df.empty:
                st.subheader("Original vs. Compressed Size (bytes)")
                size_df = comp_df.reset_index(drop=True).copy()
                size_df["label"] = [
                    f"#{i + 1} {row['filename']}" for i, row in size_df.iterrows()
                ]
                size_chart = size_df.set_index("label")[["original_size", "compressed_size"]]
                st.bar_chart(size_chart)

            st.subheader("Elapsed Time by Operation (seconds)")
            time_df = df.reset_index(drop=True).copy()
            time_df["label"] = [
                f"#{i + 1} {row['operation']}: {row['filename']}" for i, row in time_df.iterrows()
            ]
            time_chart = time_df.set_index("label")[["elapsed_s"]]
            st.bar_chart(time_chart)

            st.subheader("Operation History")
            st.dataframe(df, use_container_width=True, hide_index=True)

    with tab_saved:
        reports = list_saved_benchmark_reports()
        if not reports:
            st.info("No saved JSON benchmark reports found under `benchmarks/results/`. Run `python benchmarks/benchmark_dfc.py` to generate one.")
            return

        selected = st.selectbox(
            "Select saved benchmark report",
            reports,
            format_func=lambda p: p.name,
        )
        try:
            payload = load_benchmark_report(selected)
        except Exception as exc:
            st.error(f"Could not read benchmark report: {exc}")
            return

        env = payload.get("environment", {})
        st.caption(
            f"Recorded: `{env.get('timestamp_utc', 'unknown')}` | "
            f"Python `{env.get('python_version', '?')}` | "
            f"OS `{env.get('os', '?')} {env.get('os_release', '')}` | "
            f"Memory note: `{env.get('memory_metric', 'tracemalloc')}`"
        )
        rows = payload.get("codec_results", [])
        if rows:
            bdf = pd.DataFrame(rows)
            datasets = sorted(bdf["dataset"].unique().tolist())
            ds_pick = st.selectbox("Filter dataset", datasets)
            sub = bdf[bdf["dataset"] == ds_pick].copy()
            sub["label"] = sub["codec"] + " L" + sub["level"].astype(str)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Compression Ratio (lower is better)**")
                st.bar_chart(sub.set_index("label")[["compression_ratio"]])
            with c2:
                st.markdown("**Throughput (MB/s)**")
                st.bar_chart(sub.set_index("label")[["compress_mb_s", "decompress_mb_s"]])

            st.dataframe(bdf, use_container_width=True, hide_index=True)

        arc_cmp = payload.get("archive_comparison")
        if arc_cmp:
            st.subheader("Archive vs. Individual Small Files")
            ind = arc_cmp.get("individual")
            arc = arc_cmp.get("archive_tar_zst")
            a_cols = st.columns(2)
            if ind:
                a_cols[0].metric(
                    f"Individual ({ind['codec']} L{ind['level']})",
                    f"{ind['total_compressed_bytes']} B",
                    delta=f"ratio {ind['compression_ratio']:.4f}",
                    delta_color="off",
                )
            if arc:
                a_cols[1].metric(
                    f"TAR+Zstd ({arc['codec']} L{arc['level']})",
                    f"{arc['total_compressed_bytes']} B",
                    delta=f"ratio {arc['compression_ratio']:.4f}",
                    delta_color="off",
                )


def main() -> None:
    st.set_page_config(
        page_title="DFC — Dynamic File Compression Utility",
        page_icon="📦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _init_session_state()

    page = _render_sidebar()
    if page == "Overview":
        _render_overview()
    elif page == "Compress File":
        _render_compress()
    elif page == "Decompress & Verify":
        _render_decompress_verify()
    elif page == "Dictionary Training":
        _render_dictionary_training()
    elif page == "Folder Archive":
        _render_folder_archive()
    elif page == "Statistics & Benchmarks":
        _render_analytics()


if __name__ == "__main__":
    main()
