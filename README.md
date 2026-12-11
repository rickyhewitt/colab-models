# Colab Models Archiver

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rickyhewitt/colab-models/blob/master/download_and_verify.ipynb)
[![CI](https://github.com/rickyhewitt/colab-models/actions/workflows/ci.yml/badge.svg)](https://github.com/rickyhewitt/colab-models/actions/workflows/ci.yml)

A Google Colab workflow and curated model manifest for downloading, verifying, and smoke-testing a self-contained offline archive of open-weight LLMs (GGUF weights + multimodal `mmproj-F16.gguf` projectors) organized by target system RAM tier, using `llama.cpp` and cryptographic SHA256 checksums.

* **Notebook:** [download_and_verify.ipynb](download_and_verify.ipynb)
* **Model catalog:** [models.json](models.json) (32 models across 9 RAM tiers, ~723 GiB total)

---

## Features

* **Manifest-driven downloads:** Reads every model directly from `models.json` and fetches matching quantized GGUF shards, `mmproj-F16.gguf` projectors (for multimodal models), and model `README.md` files from Hugging Face.
* **End-to-end integrity verification:** Checks file sizes, upstream Hugging Face LFS SHA256 hashes, and `GGUF v3` headers, then verifies checksums again after copying to your destination drive and updates `SHA256SUMS.txt`.
* **Automatic repair:** Re-downloads any missing, truncated, or SHA256-mismatched file one shard at a time via a local staging directory.
* **Automatic `llama.cpp` setup & live smoke tests:** Automatically downloads the configured `llama.cpp` release (CUDA 12.8 + `cudart` on GPU runtimes, or CPU build otherwise) from GitHub Releases if not already cached in `tools/llama.cpp/`, and runs a short generation test on every model that fits in VRAM or RAM.
* **Run logging & optional auto-shutdown:** Appends a summary table to `verify_log.txt` and can automatically terminate the Colab runtime (`AUTO_UNASSIGN = True`) to save compute credits during unattended runs.

---

## Quick Start (Google Colab)

1. Open [download_and_verify.ipynb](download_and_verify.ipynb) using the **Open in Colab** button above.
2. *(Recommended)* Add a Hugging Face access token as a Colab Secret named `HF_TOKEN` for higher rate limits and access to gated repositories.
3. Configure the form options at the top of Cell 1 (storage location, RAM tiers to download, inference tests, etc.).
   * If you want to customize which models are downloaded, place your own `models.json` in your archive folder before running; otherwise the notebook downloads the default [models.json](models.json) from this repository.
4. Run all cells. For live GPU smoke tests, choose a GPU runtime (e.g., T4, L4, or A100); for download & verification only, a CPU runtime with `RUN_INFERENCE_TESTS = False` is sufficient.

### Configuration Options

| Parameter | Default | Description |
| --- | --- | --- |
| `USE_GOOGLE_DRIVE` | `True` | Mount Google Drive and store the archive in `My Drive/<DRIVE_ARCHIVE_DIR>`. Set `False` to use `LOCAL_ARCHIVE_DIR`. |
| `DRIVE_ARCHIVE_DIR` | `"llm-archive"` | Subfolder inside Google Drive (`My Drive`) when `USE_GOOGLE_DRIVE` is `True`. |
| `LOCAL_ARCHIVE_DIR` | `"/content/llm-archive"` | Destination directory when `USE_GOOGLE_DRIVE` is `False` (also usable for local Linux runs). |
| `TIERS_FILTER` | `""` | Comma-separated RAM tiers to process (e.g., `"8gb-ram, 12gb-ram"`). Leave empty to process all tiers in `models.json`. |
| `AUTO_REPAIR` | `True` | Automatically download missing files and re-download corrupted files. Set `False` for a read-only audit. |
| `RUN_INFERENCE_TESTS` | `True` | Run a short `llama-cli` smoke test on each model that fits in available VRAM/RAM. |
| `LLAMA_BUILD` | `"b13132"` | `llama.cpp` GitHub release tag to download and run. |
| `SAVE_LLAMA_TO_ARCHIVE` | `True` | Cache downloaded `llama.cpp` tarballs inside `tools/llama.cpp/` for reuse and offline storage. |
| `AUTO_UNASSIGN` | `False` | Flush disk and terminate the Colab runtime automatically after finishing (useful for unattended runs). |

---

## Model Catalog (`models.json`)

The included [models.json](models.json) organizes 32 open-weight models by target system memory:

| RAM Tier | Models | Approx. Size |
| --- | ---: | ---: |
| `8gb-ram` | 4 | 21.5 GiB |
| `12gb-ram` | 4 | 31.3 GiB |
| `16gb-ram` | 5 | 41.8 GiB |
| `24gb-ram` | 4 | 59.0 GiB |
| `32gb-ram` | 5 | 91.7 GiB |
| `48gb-ram` | 3 | 86.9 GiB |
| `64gb-ram` | 3 | 127.1 GiB |
| `96gb-ram` | 2 | 121.8 GiB |
| `128gb-ram` | 2 | 142.1 GiB |

To customize the archive, edit `models.json`—each entry requires `tier`, `slug`, `repo`, `quant`, and `multimodal`:

```json
{
  "tier": "8gb-ram",
  "slug": "qwen3.5-9b",
  "name": "Qwen3.5-9B",
  "lab": "Alibaba",
  "role": "Multimodal Chat/Code",
  "multimodal": true,
  "quant": "Q4_K_M",
  "size_gib": 6.15,
  "repo": "unsloth/Qwen3.5-9B-GGUF",
  "folder": "models/8gb-ram/qwen3.5-9b",
  "status": "pending"
}
```

---

## Archive Directory Layout

Once populated, your archive directory looks like this:

```text
<ARCHIVE_ROOT>/
├── models.json            # Model manifest (status updated to "verified" as models pass)
├── SHA256SUMS.txt         # Auto-generated SHA256 checksums for all verified files
├── verify_log.txt         # Timestamped audit & smoke-test summaries
├── models/
│   └── <tier>/<slug>/     # GGUF model shards, optional mmproj-F16.gguf, and README.md
└── tools/
    └── llama.cpp/         # Cached llama.cpp runtime archives (when SAVE_LLAMA_TO_ARCHIVE=True)
```

---

## Verifying Archive Integrity Offline

Once synced or copied to a local machine, verify all checksums against the generated `SHA256SUMS.txt`:

```bash
cd /path/to/your/llm-archive

# macOS
shasum -a 256 -c SHA256SUMS.txt

# Linux
sha256sum -c SHA256SUMS.txt
```

---

## Running Models Offline (`llama.cpp`)

Download a matching prebuilt binary (or source tarball) for your platform from [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) (or extract an Ubuntu build already cached in `tools/llama.cpp/`):

```bash
# 1. Extract the runtime (macOS Apple Silicon example for build b13132)
mkdir -p ~/llama-cpp && tar -xzf llama-b13132-bin-macos-arm64.tar.gz -C ~/llama-cpp

# 2. Run a text model
~/llama-cpp/llama-b13132/llama-cli \
  -m models/8gb-ram/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf

# 3. Run a multimodal model as a local OpenAI-compatible server
~/llama-cpp/llama-b13132/llama-server \
  -m models/8gb-ram/ministral-3-8b-instruct/Ministral-3-8B-Instruct-2512-UD-Q4_K_XL.gguf \
  --mmproj models/8gb-ram/ministral-3-8b-instruct/mmproj-F16.gguf \
  --port 8080
```

---

## Testing

The repository includes an offline standard-library unit test suite ([tests/test_archive.py](tests/test_archive.py)) with no third-party dependencies. It validates notebook structure and cleanliness, checks [models.json](models.json) integrity, guards against accidental personal data leaks, and exercises the notebook's verification, download, repair, and smoke-test logic against mocked Hugging Face and `llama.cpp` endpoints.

Run locally with Python 3.12+:

```bash
python3 -m unittest discover -s tests -v
```

These tests also run automatically on every push and pull request via [GitHub Actions](.github/workflows/ci.yml).

---

## License

MIT — see [LICENSE](LICENSE).
