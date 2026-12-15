"""Offline checks for the public matrix interface and local documentation."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class EntryPoints(unittest.TestCase):
    def matrix(self, *args):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/run_matrix.py"), *args],
                cwd=directory, capture_output=True, text=True, check=True,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
            return result.stdout.splitlines()

    def test_all_platforms(self):
        for chip in ("Hopper", "910B2", "910C", "BW1000"):
            with self.subTest(chip=chip):
                paths = self.matrix(chip, "--list")
                self.assertEqual(len(paths), 24)
                self.assertEqual(len(set(paths)), 24)
                for path in paths:
                    self.assertEqual(Path(path).parent, Path("scripts") / chip)
                    self.assertTrue((ROOT / path).is_file(), path)

    def test_filter(self):
        pair = "Qwen3_5-4B:GRPO"
        self.assertEqual(
            self.matrix("910B2", "--pair", pair, "--pair", pair, "--list"),
            ["scripts/910B2/run_Qwen3_5-4B_GRPO.sh"],
        )
        self.assertEqual(len(self.matrix("910C", "--models", "Intern-S1-mini",
                                         "--algorithms", "GRPO", "DPO", "--list")), 2)

    def test_examples(self):
        for name in ("ascend", "bw1000"):
            profile = json.loads((ROOT / f"configs/examples/{name}.json").read_text())
            self.assertIn("qwen35-4b", profile["checkpoints"])

    def test_links(self):
        pages = [ROOT / "README.md"]
        for folder in ("docs", "scripts", "ascend", "native"):
            pages.extend((ROOT / folder).rglob("*.md"))
        for page in pages:
            for url in re.findall(r'\]\(([^)]+)\)', page.read_text()):
                path = url.split("#")[0]
                if path and "://" not in path:
                    self.assertTrue((page.parent / path).exists(), f"{page}: {url}")
