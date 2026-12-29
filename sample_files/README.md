# Sample Files for Testing DFC

Ready-to-upload sample files organized by Streamlit page (and CLI command).

| Folder | Files | Upload To | What It Demonstrates |
| --- | --- | --- | --- |
| `compress/` | `app.log`, `sales.csv`, `users.json`, `events.ndjson`, `notes.txt` | **Compress File** | Content detection (`log`, `csv`, `json`, `ndjson`, `text`), auto codec selection, compression ratio & space saved. |
| `compress/` | `already_compressed.gz` | **Compress File** | Magic-byte detection selects `store` automatically to avoid wasted recompression. |
| `compress/` | `random_data.bin` | **Compress File** | High-entropy binary without a compressed signature (conservative handling). |
| `compress/` | `empty.txt` | **Compress File** | Empty file edge case (`store`, ratio `0.000`, no divide-by-zero). |
| `verify_and_decompress/` | `valid_demo.log.zst` + `valid_demo.log.zst.dfc` | **Decompress & Verify** | Valid SHA-256 verification (`VERIFIED`) and byte-exact restoration. |
| `verify_and_decompress/` | `tampered_demo.txt.dfcstore` + `tampered_demo.txt.dfcstore.dfc` | **Decompress & Verify** | Same-size 1-byte tamper caught by SHA-256 (`FAILED`). |
| `dictionary_corpus/` | `events_01.ndjson` … `events_08.ndjson` | **Dictionary Training** | Train a Zstandard `.dict` file (try dict size `8192`, sample size `2048`). |
| `dictionary_corpus/` | `target_events.ndjson` | **Compress File** | Compress with the `.dict` file you just trained and downloaded. |
| `archive_bundle/` | `readme.txt`, `service.log`, `metrics.csv`, `config.json` | **Folder Archive** | Upload all 4 together to build and verify a `.tar.zst` archive (try subfolder paths like `logs/service.log`). |
