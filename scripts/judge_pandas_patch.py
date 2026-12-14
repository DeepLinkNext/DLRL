"""Score pandas 51605 patches in a fresh, offline x86-64 Docker container."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import uuid
from xml.etree import ElementTree

from pandas_patch_reward import CASE, COMMIT, MAX_PATCH_BYTES, SOURCE


INNER = """
import json
from pathlib import Path
import subprocess
import sys

root = Path("/judge")
case = json.loads((root / "case.json").read_text())
base = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
assert base == case["base_commit"], "unexpected repository revision"
candidate = root / "candidate.diff"
if candidate.stat().st_size:
    check = subprocess.run(["git", "apply", "--numstat", "-z", str(candidate)],
                           capture_output=True)
    paths = [entry.split(b"\\t", 2)[-1] for entry in check.stdout.split(b"\\0") if entry]
    if check.returncode or paths != [case["allowed_file"].encode()]:
        sys.exit(40)
    if subprocess.run(["git", "apply", "--check", str(candidate)]).returncode:
        sys.exit(40)
    subprocess.run(["git", "apply", str(candidate)], check=True)
    source = Path(case["allowed_file"])
    try:
        compile(source.read_bytes(), str(source), "exec")
    except (FileNotFoundError, SyntaxError):
        sys.exit(41)
subprocess.run(["git", "apply", str(root / "tests.diff")], check=True)
(Path("/output") / "pytest-started").touch()
raise SystemExit(subprocess.run([
    sys.executable, "-m", "pytest", "-q", "--junitxml=/output/tests.xml",
    "-W", "ignore:`cumproduct` is deprecated as of NumPy 1.25.0:DeprecationWarning",
    "-W", "ignore:`product` is deprecated as of NumPy 1.25.0:DeprecationWarning",
    "-W", "ignore:np.find_common_type is deprecated:DeprecationWarning",
    *case["tests"],
]).returncode)
"""


def run_judge(image, case, patch):
    test_groups = {key: case[key] for key in ("FAIL_TO_PASS", "PASS_TO_PASS")}
    tests = [item for group in test_groups.values() for item in group]
    if (case["instance_id"], case["base_commit"], *(len(v) for v in test_groups.values())) != (CASE, COMMIT, 1, 12):
        raise ValueError("judge case does not match pandas 51605 and its 13 pinned tests")
    with tempfile.TemporaryDirectory(prefix="dlrl-pandas-judge-") as stage:
        root = Path(stage)
        inputs = root / "input"
        outputs = root / "output"
        inputs.mkdir()
        outputs.mkdir()
        (inputs / "case.json").write_text(json.dumps({
            "base_commit": COMMIT, "allowed_file": SOURCE, "tests": tests,
        }))
        (inputs / "candidate.diff").write_text(patch)
        (inputs / "tests.diff").write_text(case["test_patch"])
        (inputs / "check.py").write_text(INNER)
        name = "dlrl-pandas-" + uuid.uuid4().hex
        command = [
            "docker", "run", "--rm", "--name", name, "--pull", "never", "--network", "none",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "128",
            "--cpus", "1", "--memory", "4g", "-v", f"{inputs}:/judge:ro",
            "-v", f"{outputs}:/output", "-w", "/testbed", image,
            "bash", "-lc", "source /opt/miniconda3/bin/activate testbed && exec python /judge/check.py",
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=20)
            raise
        if result.returncode == 40:
            return {"score": 0, "reason": "invalid_patch"}
        if result.returncode == 41:
            return {"score": 0, "reason": "invalid_python"}
        if result.returncode not in (0, 1, 2):
            raise RuntimeError((result.stderr + "\n" + result.stdout)[-4000:])
        junit = outputs / "tests.xml"
        if not junit.is_file():
            if patch and result.returncode in (1, 2) and (outputs / "pytest-started").is_file():
                return {"score": 0, "reason": "pytest_failed_without_report"}
            raise RuntimeError((result.stderr or result.stdout)[-2000:])
        rows = list(ElementTree.parse(junit).iter("testcase"))
        actual = {row.attrib["name"]: all(row.find(tag) is None for tag in ("failure", "error", "skipped"))
                  for row in rows}
        by_name = {test.rsplit("::", 1)[-1] for test in tests}
        if len(rows) != len(actual) or not actual.keys() <= by_name:
            if patch and result.returncode == 2:
                return {"score": 0, "reason": "pytest_collection_failed"}
            raise RuntimeError("pytest returned unexpected test results")
        groups = {
            group: {"passed": sum(actual.get(test.rsplit("::", 1)[-1], False) for test in members),
                    "total": len(members)}
            for group, members in test_groups.items()
        }
        passed = result.returncode == 0 and set(actual) == by_name and all(actual.values())
        return {"score": int(passed), "tests": groups, "pytest_exit": result.returncode}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="local pinned SWE-Gym Docker image or ID")
    parser.add_argument("--grader", type=Path, required=True)
    parser.add_argument("--control", choices=("baseline", "reference"))
    args = parser.parse_args()
    try:
        if platform.machine() != "x86_64" or platform.system() != "Linux":
            raise RuntimeError("the scorer requires Linux x86-64")
        case = json.loads(args.grader.read_text())
        if args.control:
            patch = case["patch"] if args.control == "reference" else ""
        else:
            request = json.load(sys.stdin)
            if request["case"] != CASE:
                raise ValueError("unexpected reward case")
            patch = request["patch"]
            if not patch or len(patch.encode("utf-8")) > MAX_PATCH_BYTES:
                raise ValueError("unexpected patch size")
        print(json.dumps(run_judge(args.image, case, patch)))
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError, ElementTree.ParseError) as error:
        print(json.dumps({"error": str(error)}))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
