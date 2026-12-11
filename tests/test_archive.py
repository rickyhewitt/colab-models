import ast
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "download_and_verify.ipynb"
MANIFEST_PATH = REPO_ROOT / "models.json"
README_PATH = REPO_ROOT / "README.md"


def load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def get_code_cells(nb: dict) -> list[dict]:
    return [c for c in nb["cells"] if c["cell_type"] == "code"]


def load_cell_functions(cell_source: str, extra_globals: dict | None = None) -> dict:
    """Execute only imports and top-level function definitions from a notebook cell."""
    tree = ast.parse(cell_source)
    selected_nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
    ]
    mod = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(mod)

    ns: dict = {}
    if extra_globals:
        ns.update(extra_globals)

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.HfApi = object
    fake_hf.hf_hub_download = lambda **kwargs: None

    with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
        exec(compile(mod, str(NOTEBOOK_PATH), "exec"), ns)
    return ns


def make_gguf_bytes(version: int = 3, n_tensors: int = 16, n_kv: int = 8, payload: bytes = b"weights") -> bytes:
    return struct.pack("<4sIQQ", b"GGUF", version, n_tensors, n_kv) + payload


class FakeLfs:
    def __init__(self, sha256: str):
        self.sha256 = sha256


class FakeSibling:
    def __init__(self, rfilename: str, size: int, sha256: str | None = None):
        self.rfilename = rfilename
        self.size = size
        self.lfs = FakeLfs(sha256) if sha256 is not None else None


class FakeModelInfo:
    def __init__(self, siblings: list[FakeSibling]):
        self.siblings = siblings


class TestRepositoryHygiene(unittest.TestCase):
    def test_notebook_valid_nbformat_and_clean(self):
        nb = load_notebook()
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(nb.get("nbformat_minor", 0), 0)
        self.assertNotIn("widgets", nb.get("metadata", {}))

        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 3)

        code_cells = get_code_cells(nb)
        self.assertEqual(len(code_cells), 2)

        for idx, cell in enumerate(code_cells):
            meta = cell.get("metadata", {})
            self.assertNotIn("executionInfo", meta, f"Cell {idx} leaks executionInfo")
            self.assertNotIn("outputId", meta, f"Cell {idx} leaks outputId")
            self.assertNotIn("referenced_widgets", meta.get("colab", {}))
            self.assertEqual(cell.get("outputs"), [], f"Cell {idx} should not have saved outputs")
            self.assertIsNone(cell.get("execution_count"), f"Cell {idx} execution_count should be null")

            src = "".join(cell["source"])
            ast.parse(src)

    def test_no_personal_data_or_paths(self):
        files_to_scan = [
            README_PATH,
            MANIFEST_PATH,
            NOTEBOOK_PATH,
            REPO_ROOT / ".gitignore",
        ]
        patterns = [
            ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
            ("personal path", re.compile(r"/Users/|/home/|CloudStorage|GoogleDrive-|gdrive://|colab/models", re.I)),
            ("colab user metadata", re.compile(r"userId|displayName|executionInfo|outputId")),
            ("token", re.compile(r"hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|AIza[A-Za-z0-9_-]{20,}")),
        ]
        findings = []
        for path in files_to_scan:
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), 1):
                for label, rx in patterns:
                    if rx.search(line):
                        findings.append(f"{path.name}:{lineno} [{label}]: {line.strip()}")
        self.assertEqual(findings, [], f"Found sensitive/personal strings:\n" + "\n".join(findings))

    def test_readme_links_and_permissions(self):
        readme = README_PATH.read_text(encoding="utf-8")
        for rel in ("download_and_verify.ipynb", "models.json", "LICENSE"):
            self.assertIn(f"({rel})", readme)
            self.assertTrue((REPO_ROOT / rel).exists(), f"Missing file referenced by README: {rel}")

        mode = README_PATH.stat().st_mode
        self.assertEqual(mode & 0o111, 0, "README.md should not have executable permission bits set")


class TestModelsManifest(unittest.TestCase):
    def test_manifest_structure_and_totals(self):
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertNotIn("archive_root", data)
        models = data.get("models")
        self.assertIsInstance(models, list)
        self.assertGreater(len(models), 0)
        self.assertEqual(data.get("total_models"), len(models))

        computed_total = round(sum(m["size_gib"] for m in models), 2)
        self.assertEqual(data.get("total_size_gib"), computed_total)

    def test_manifest_entries_valid(self):
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        required_keys = {
            "tier",
            "slug",
            "name",
            "lab",
            "role",
            "multimodal",
            "quant",
            "size_gib",
            "repo",
            "folder",
            "status",
        }
        seen_ids = set()
        for m in data["models"]:
            self.assertTrue(required_keys.issubset(m.keys()), f"Missing keys in {m.get('slug')}")
            key = (m["tier"], m["slug"])
            self.assertNotIn(key, seen_ids, f"Duplicate model entry: {key}")
            seen_ids.add(key)

            self.assertEqual(m["folder"], f"models/{m['tier']}/{m['slug']}")
            self.assertRegex(m["repo"], r"^[^/\s]+/[^/\s]+$")
            self.assertIsInstance(m["multimodal"], bool)
            self.assertGreater(m["size_gib"], 0)
            self.assertIn(m["status"], {"pending", "verified"})


class TestNotebookFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nb = load_notebook()
        code_cells = get_code_cells(nb)
        cls.cell1_src = "".join(code_cells[0]["source"])
        cls.cell2_src = "".join(code_cells[1]["source"])

    def test_sha256_file(self):
        ns = load_cell_functions(self.cell2_src)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.bin"
            payload = b"hello open-weight archive"
            p.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.assertEqual(ns["sha256_file"](p), expected)

    def test_check_gguf_valid_and_invalid(self):
        ns = load_cell_functions(self.cell2_src)
        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.gguf"
            good.write_bytes(make_gguf_bytes(version=3, n_tensors=427, n_kv=46))
            self.assertEqual(ns["check_gguf"](good), "GGUF v3 (427 tensors, 46 kv)")

            bad = Path(td) / "bad.gguf"
            bad.write_bytes(b"NOPE" + b"\x00" * 24)
            with self.assertRaises(ValueError):
                ns["check_gguf"](bad)

    def test_resolve_expected_files(self):
        ns = load_cell_functions(self.cell2_src)
        siblings = [
            FakeSibling("README.md", 100),
            FakeSibling("mmproj-F16.gguf", 500, "a" * 64),
            FakeSibling("Model-Q4_K_M.gguf", 1000, "b" * 64),
            FakeSibling("Model-Q8_0.gguf", 2000, "c" * 64),
            FakeSibling("MTP/Model-Q4_K_M.gguf", 1000, "d" * 64),
            FakeSibling("Shard_Rewrite/Model-Q4_K_M.gguf", 1000, "e" * 64),
        ]
        api = mock.Mock()
        api.model_info.return_value = FakeModelInfo(siblings)

        with_mm = [s.rfilename for s in ns["resolve_expected_files"](api, "org/model", "Q4_K_M", True)]
        self.assertEqual(with_mm, ["Model-Q4_K_M.gguf", "README.md", "mmproj-F16.gguf"])

        no_mm = [s.rfilename for s in ns["resolve_expected_files"](api, "org/model", "Q4_K_M", False)]
        self.assertEqual(no_mm, ["Model-Q4_K_M.gguf", "README.md"])

        # Multi-shard GGUF matching
        sharded = [
            FakeSibling("README.md", 50),
            FakeSibling("Q4_K_M/Model-Q4_K_M-00002-of-00002.gguf", 600, "2" * 64),
            FakeSibling("Q4_K_M/Model-Q4_K_M-00001-of-00002.gguf", 600, "1" * 64),
        ]
        api.model_info.return_value = FakeModelInfo(sharded)
        shard_names = [s.rfilename for s in ns["resolve_expected_files"](api, "org/sharded", "Q4_K_M", False)]
        self.assertEqual(
            shard_names,
            [
                "Q4_K_M/Model-Q4_K_M-00001-of-00002.gguf",
                "Q4_K_M/Model-Q4_K_M-00002-of-00002.gguf",
                "README.md",
            ],
        )

        # Missing quant raises AssertionError
        with self.assertRaises(AssertionError):
            ns["resolve_expected_files"](api, "org/sharded", "Q6_K", False)

    def test_update_manifests_creates_and_merges(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = {
                "models": [
                    {"tier": "8gb-ram", "slug": "m1", "status": "pending"},
                    {"tier": "8gb-ram", "slug": "m2", "status": "pending"},
                ]
            }
            (root / "models.json").write_text(json.dumps(manifest), encoding="utf-8")
            (root / "SHA256SUMS.txt").write_text("0" * 64 + "  models/other/file.gguf\n", encoding="utf-8")

            ns = load_cell_functions(self.cell2_src, {"ARCHIVE_ROOT": root, "os": os})
            with mock.patch("os.sync"):
                ns["update_manifests"](
                    "8gb-ram",
                    "m1",
                    [(Path("models/8gb-ram/m1/model.gguf"), "f" * 64)],
                )

            sums_lines = (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                sums_lines,
                [
                    "f" * 64 + "  models/8gb-ram/m1/model.gguf",
                    "0" * 64 + "  models/other/file.gguf",
                ],
            )
            updated = json.loads((root / "models.json").read_text(encoding="utf-8"))
            statuses = {m["slug"]: m["status"] for m in updated["models"]}
            self.assertEqual(statuses, {"m1": "verified", "m2": "pending"})

    def test_fetch_llama_tarball_cached_and_download(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "archive"
            work = Path(td) / "work"
            work.mkdir()
            asset = "llama-b13132-bin-ubuntu-x64.tar.gz"

            # 1. Cached asset is reused without calling curl
            cached = root / "tools" / "llama.cpp" / asset
            cached.parent.mkdir(parents=True)
            cached.write_bytes(b"cached-tarball")

            ns = load_cell_functions(
                self.cell1_src,
                {
                    "ARCHIVE_ROOT": root,
                    "RUNTIME_WORK_DIR": work,
                    "LLAMA_BUILD": "b13132",
                    "SAVE_LLAMA_TO_ARCHIVE": True,
                },
            )
            with mock.patch("subprocess.run") as mock_run, contextlib.redirect_stdout(io.StringIO()):
                path, should_delete = ns["fetch_llama_tarball"](asset)
                self.assertEqual(path, cached)
                self.assertFalse(should_delete)
                mock_run.assert_not_called()

            # 2. Missing asset downloads via curl and caches when SAVE_LLAMA_TO_ARCHIVE=True
            cached.unlink()

            def fake_curl(cmd, check=True):
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"downloaded-tarball")
                return subprocess.CompletedProcess(cmd, 0)

            with (
                mock.patch("subprocess.run", side_effect=fake_curl) as mock_run,
                mock.patch("os.sync"),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                path, should_delete = ns["fetch_llama_tarball"](asset)
                self.assertEqual(path, work / asset)
                self.assertTrue(should_delete)
                self.assertTrue(cached.exists())
                self.assertEqual(cached.read_bytes(), b"downloaded-tarball")
                called_url = mock_run.call_args[0][0][-1]
                self.assertEqual(
                    called_url,
                    f"https://github.com/ggml-org/llama.cpp/releases/download/b13132/{asset}",
                )

            # 3. SAVE_LLAMA_TO_ARCHIVE=False does not cache to archive
            cached.unlink()
            (work / asset).unlink()
            ns["SAVE_LLAMA_TO_ARCHIVE"] = False
            with mock.patch("subprocess.run", side_effect=fake_curl), contextlib.redirect_stdout(io.StringIO()):
                path, should_delete = ns["fetch_llama_tarball"](asset)
                self.assertEqual(path, work / asset)
                self.assertTrue(should_delete)
                self.assertFalse(cached.exists())

    def test_extract_tar_gz(self):
        ns = load_cell_functions(self.cell1_src)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            src_file = td_path / "hello.txt"
            src_file.write_text("ok", encoding="utf-8")
            tar_path = td_path / "test.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                tf.add(src_file, arcname="sub/hello.txt")

            out_dir = td_path / "out"
            ns["extract_tar_gz"](tar_path, out_dir)
            self.assertEqual((out_dir / "sub" / "hello.txt").read_text(encoding="utf-8"), "ok")

    def test_run_smoke_test_outcomes(self):
        ns = load_cell_functions(
            self.cell2_src,
            {
                "os": os,
                "LLAMA_CLI": Path("/fake/llama-cli"),
                "LLAMA_LIB_DIR": Path("/fake"),
            },
        )
        # Success with GPU flag
        with mock.patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, stdout="Working.\n[ Prompt: 40.0 t/s | Generation: 25.0 t/s ]", stderr=""),
        ) as mock_run:
            ok, detail = ns["run_smoke_test"](Path("/fake/model.gguf"), use_gpu=True)
            self.assertTrue(ok)
            self.assertEqual(detail, "[ Prompt: 40.0 t/s | Generation: 25.0 t/s ]")
            cmd = mock_run.call_args[0][0]
            self.assertIn("-ngl", cmd)

        # CPU mode omits -ngl
        with mock.patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, stdout="Working.", stderr=""),
        ) as mock_run:
            ok, detail = ns["run_smoke_test"](Path("/fake/model.gguf"), use_gpu=False)
            self.assertTrue(ok)
            self.assertEqual(detail, "OK")
            self.assertNotIn("-ngl", mock_run.call_args[0][0])

        # Non-zero exit
        with mock.patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="failed to load model"),
        ):
            ok, detail = ns["run_smoke_test"](Path("/fake/model.gguf"), use_gpu=False)
            self.assertFalse(ok)
            self.assertIn("exit=1", detail)

        # Timeout
        with mock.patch(
            "subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["llama-cli"], timeout=5, stderr=b"stuck"),
        ):
            ok, detail = ns["run_smoke_test"](Path("/fake/model.gguf"), use_gpu=False, timeout_s=5)
            self.assertFalse(ok)
            self.assertIn("timeout after 5s", detail)


class TestNotebookPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        nb = load_notebook()
        code_cells = get_code_cells(nb)
        cls.cell1_src = "".join(code_cells[0]["source"])
        cls.cell2_src = "".join(code_cells[1]["source"])

    def test_cell1_local_setup_skips_llama_when_tests_disabled(self):
        with tempfile.TemporaryDirectory() as td:
            archive_dir = Path(td) / "archive"
            patched_src = (
                self.cell1_src
                .replace("USE_GOOGLE_DRIVE = True", "USE_GOOGLE_DRIVE = False", 1)
                .replace('LOCAL_ARCHIVE_DIR = "/content/llm-archive"', f'LOCAL_ARCHIVE_DIR = "{archive_dir}"', 1)
                .replace("RUN_INFERENCE_TESTS = True", "RUN_INFERENCE_TESTS = False", 1)
            )
            ns: dict = {}
            old_cwd = os.getcwd()
            try:
                os.chdir(REPO_ROOT)
                with (
                    mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    exec(compile(patched_src, "cell1", "exec"), ns)
            finally:
                os.chdir(old_cwd)

            self.assertEqual(ns["ARCHIVE_ROOT"], archive_dir)
            self.assertTrue((archive_dir / "models").is_dir())
            self.assertTrue((archive_dir / "tools").is_dir())
            self.assertTrue((archive_dir / "models.json").is_file())
            self.assertIsNone(ns["LLAMA_CLI"])

    def test_cell2_full_download_verify_and_repair_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            archive_root = td_path / "archive"
            stage_root = td_path / "stage"
            archive_root.mkdir()
            stage_root.mkdir()

            gguf_bytes = make_gguf_bytes(version=3, n_tensors=12, n_kv=6, payload=b"tiny-gguf-payload")
            readme_bytes = b"# Tiny Test Model\n"
            gguf_sha = hashlib.sha256(gguf_bytes).hexdigest()
            readme_sha = hashlib.sha256(readme_bytes).hexdigest()

            repo_files = {
                "Tiny-Q4_K_M.gguf": gguf_bytes,
                "README.md": readme_bytes,
            }
            manifest = {
                "models": [
                    {
                        "tier": "8gb-ram",
                        "slug": "tiny-test",
                        "name": "Tiny Test",
                        "lab": "Test",
                        "role": "Unit Test",
                        "multimodal": False,
                        "quant": "Q4_K_M",
                        "size_gib": 0.01,
                        "repo": "test-org/tiny-test-GGUF",
                        "folder": "models/8gb-ram/tiny-test",
                        "status": "pending",
                    }
                ]
            }
            (archive_root / "models.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            # Tiny executable stub acting as llama-cli
            fake_cli = td_path / "llama-cli"
            fake_cli.write_text(
                "#!/bin/sh\n"
                "echo 'Working.'\n"
                "echo '[ Prompt: 50.0 t/s | Generation: 25.0 t/s ]'\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IEXEC)

            downloads = []

            class StubHfApi:
                def model_info(self, repo, files_metadata=True):
                    return FakeModelInfo(
                        [
                            FakeSibling("Tiny-Q4_K_M.gguf", len(gguf_bytes), gguf_sha),
                            FakeSibling("README.md", len(readme_bytes), None),
                        ]
                    )

            def stub_download(repo_id, filename, local_dir):
                downloads.append(filename)
                out = Path(local_dir) / filename
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(repo_files[filename])
                return str(out)

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.HfApi = StubHfApi
            fake_hf.hf_hub_download = stub_download

            def run_cell2(auto_repair: bool = True):
                ns = {
                    "os": os,
                    "ARCHIVE_ROOT": archive_root,
                    "STAGE_ROOT": stage_root,
                    "TIERS_FILTER": "",
                    "AUTO_REPAIR": auto_repair,
                    "RUN_INFERENCE_TESTS": True,
                    "AUTO_UNASSIGN": False,
                    "IN_COLAB": False,
                    "USE_CUDA": False,
                    "LLAMA_CLI": fake_cli,
                    "LLAMA_LIB_DIR": td_path,
                    "get_avail_ram_gib": lambda: 16.0,
                    "get_gpu_vram_gib": lambda: 0.0,
                }
                fake_usage = shutil._ntuple_diskusage(100 * 1024**3, 10 * 1024**3, 90 * 1024**3)
                with (
                    mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}),
                    mock.patch("shutil.disk_usage", return_value=fake_usage),
                    mock.patch("os.sync"),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    exec(compile(self.cell2_src, "cell2", "exec"), ns)
                return ns["results"]

            # Pass 1: initial download, verification, and smoke test
            res1 = run_cell2(auto_repair=True)
            self.assertEqual(
                res1,
                [("8gb-ram", "tiny-test", "DOWNLOADED", "PASS [CPU] [ Prompt: 50.0 t/s | Generation: 25.0 t/s ]")],
            )
            self.assertEqual(sorted(downloads), ["README.md", "Tiny-Q4_K_M.gguf"])

            sums_text = (archive_root / "SHA256SUMS.txt").read_text(encoding="utf-8")
            self.assertIn(f"{gguf_sha}  models/8gb-ram/tiny-test/Tiny-Q4_K_M.gguf", sums_text)
            self.assertIn(f"{readme_sha}  models/8gb-ram/tiny-test/README.md", sums_text)

            updated_manifest = json.loads((archive_root / "models.json").read_text(encoding="utf-8"))
            self.assertEqual(updated_manifest["models"][0]["status"], "verified")
            self.assertIn("PASS [CPU]", (archive_root / "verify_log.txt").read_text(encoding="utf-8"))

            # Pass 2: already valid -> OK without re-downloading
            downloads.clear()
            res2 = run_cell2(auto_repair=True)
            self.assertEqual(res2[0][2], "OK")
            self.assertTrue(res2[0][3].startswith("PASS [CPU]"))
            self.assertEqual(downloads, [])

            # Pass 3: corrupt a byte with AUTO_REPAIR=False -> detected as MISSING, test skipped
            gguf_dest = archive_root / "models" / "8gb-ram" / "tiny-test" / "Tiny-Q4_K_M.gguf"
            corrupted = bytearray(gguf_bytes)
            corrupted[-1] ^= 0xFF
            gguf_dest.write_bytes(bytes(corrupted))

            res3 = run_cell2(auto_repair=False)
            self.assertEqual(res3[0][2], "MISSING")
            self.assertEqual(res3[0][3], "SKIPPED (missing weights)")
            self.assertEqual(downloads, [])

            # Pass 4: AUTO_REPAIR=True -> automatically re-downloads and restores valid file
            res4 = run_cell2(auto_repair=True)
            self.assertEqual(res4[0][2], "DOWNLOADED")
            self.assertTrue(res4[0][3].startswith("PASS [CPU]"))
            self.assertEqual(downloads, ["Tiny-Q4_K_M.gguf"])
            self.assertEqual(gguf_dest.read_bytes(), gguf_bytes)


if __name__ == "__main__":
    unittest.main()
