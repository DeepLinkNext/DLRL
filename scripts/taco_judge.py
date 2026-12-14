"""Run TACO's pinned judge in disposable offline sandboxes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


IMAGE = "sha256:8ab6c9ffd56319c0eb3b72b0077a7a4a8f874cc9cce1bcd9690539727f3ce96b"
CONDA = "/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/ldlm"
RESULT = "DLRL_SCORE "
STARTED = "DLRL_JUDGE_STARTED"


def inside():
    import inspect
    from collections import namedtuple

    if not hasattr(inspect, "getargspec"):
        argspec = namedtuple("ArgSpec", ("args", "varargs", "keywords", "defaults"))

        def getargspec(fn):
            full = inspect.getfullargspec(fn)
            return argspec(full.args, full.varargs, full.varkw, full.defaults)

        inspect.getargspec = getargspec
    from taco_official.testing_util import run_test

    request = json.load(sys.stdin)
    tests = request["tests"]
    print(STARTED, flush=True)
    result = run_test({"input_output": json.dumps(tests)}, test=request["solution"])
    print(RESULT + json.dumps(len(result) == len(tests["inputs"]) and all(x is True for x in result)))


@contextmanager
def namespace_filter(enabled):
    if not enabled:
        yield None
        return

    class Argument(ctypes.Structure):
        _fields_ = [("index", ctypes.c_uint), ("operation", ctypes.c_int),
                    ("mask", ctypes.c_uint64), ("value", ctypes.c_uint64)]

    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    lib.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint, ctypes.POINTER(Argument),
    ]
    lib.seccomp_export_bpf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    context = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("Could not initialize TACO seccomp filter")
    fd = os.memfd_create("dlrl-taco-seccomp")
    try:
        deny = 0x50000 | errno.EPERM  # SCMP_ACT_ERRNO
        for name in (b"unshare", b"setns", b"mount", b"pivot_root", b"ptrace", b"bpf"):
            syscall = lib.seccomp_syscall_resolve_name(name)
            if syscall >= 0 and lib.seccomp_rule_add_array(context, deny, syscall, 0, None) != 0:
                raise RuntimeError(f"Could not restrict {name!r}")
        clone3 = lib.seccomp_syscall_resolve_name(b"clone3")
        if clone3 >= 0 and lib.seccomp_rule_add_array(context, 0x50000 | errno.ENOSYS, clone3, 0, None) != 0:
            raise RuntimeError("Could not restrict clone3")
        clone = lib.seccomp_syscall_resolve_name(b"clone")
        if clone < 0:
            raise RuntimeError("Could not resolve clone")
        for flag in (0x80, 0x20000, 0x2000000, 0x4000000, 0x8000000, 0x10000000, 0x20000000, 0x40000000):
            argument = Argument(0, 7, flag, flag)  # SCMP_CMP_MASKED_EQ, Linux clone flags argument.
            if lib.seccomp_rule_add_array(context, deny, clone, 1, ctypes.byref(argument)) != 0:
                raise RuntimeError(f"Could not restrict clone namespace flag {flag:#x}")
        if lib.seccomp_export_bpf(context, fd) != 0:
            raise RuntimeError("Could not export the TACO seccomp filter")
        os.lseek(fd, 0, os.SEEK_SET)
        yield fd
    finally:
        lib.seccomp_release(context)
        os.close(fd)


def bubblewrap_command(binary, code, seccomp):
    import numpy

    python = Path(sys.executable).resolve()
    numpy_dir = Path(numpy.__file__).resolve().parent
    command = [
        "prlimit", "--as=805306368", "--nproc=32", "--fsize=67108864", "--",
        str(binary), "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--seccomp", str(seccomp), "--uid", "65534", "--gid", "65534",
        "--ro-bind", "/lib", "/lib", "--ro-bind", "/usr/lib", "/usr/lib",
        "--ro-bind", str(python.parent.parent), str(python.parent.parent),
        "--ro-bind", str(numpy_dir), "/python/numpy",
        "--ro-bind", str(code / "taco_official"), "/judge/taco_official",
        "--ro-bind", str(Path(__file__).resolve()), "/judge/taco_judge.py",
        "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
        "--setenv", "HOME", "/tmp", "--setenv", "PYTHONPATH", "/python",
        "--setenv", "PATH", str(python.parent),
        "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
    ]
    numpy_libraries = numpy_dir.parent / "numpy.libs"
    if numpy_libraries.is_dir():
        command.extend(["--ro-bind", str(numpy_libraries), "/python/numpy.libs"])
    # NumPy is mounted explicitly. Keep the training environment's other
    # packages out of the sandbox, including TACO's optional IPython hook.
    return command + [str(python), "-S", "/judge/taco_judge.py", "inside"]


def grade(tests, solution, code, *, diagnostic=False, bubblewrap=None):
    if not solution:
        return False
    name = "dlrl-taco-" + uuid.uuid4().hex
    command = [
        "docker", "run", "--rm", "-i", "--name", name, "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
        "--pids-limit=32", "--memory=768m", "--cpus=1",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m", "--workdir", "/tmp",
        "-e", "HOME=/tmp", "-e", f"PATH={CONDA}/bin:/usr/bin:/bin",
        "-e", "OPENBLAS_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=1",
        "--mount", f"type=bind,src={CONDA},dst={CONDA},readonly",
        "--mount", f"type=bind,src={code / 'taco_official'},dst=/judge/taco_official,readonly",
        "--mount", f"type=bind,src={Path(__file__).resolve()},dst=/judge/taco_judge.py,readonly",
        "--entrypoint", f"{CONDA}/bin/python", IMAGE, "/judge/taco_judge.py", "inside",
    ]
    payload = json.dumps({"tests": tests, "solution": solution})
    for attempt in range(2):
        try:
            with namespace_filter(bubblewrap) as seccomp:
                isolated = bubblewrap_command(bubblewrap, code, seccomp) if bubblewrap else command
                result = subprocess.run(isolated, input=payload, capture_output=True, text=True,
                                        pass_fds=() if seccomp is None else (seccomp,),
                                        timeout=35 + 5 * len(tests["inputs"]))
            break
        except subprocess.TimeoutExpired as error:
            if not bubblewrap:
                try:
                    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30, check=False)
                except subprocess.TimeoutExpired:
                    print(f"TACO cleanup pending for {name}", flush=True)
            if STARTED.encode() in (error.stdout or b""):
                return False
            if attempt == 1:
                raise RuntimeError("TACO container did not start the judge") from error
    if diagnostic:
        print(f"TACO preflight exit={result.returncode} stdout={result.stdout[-300:]!r} stderr={result.stderr[-500:]!r}", flush=True)
    if not diagnostic and STARTED not in result.stdout.splitlines():
        raise RuntimeError(f"TACO sandbox did not start: {result.stderr[-500:]}")
    if result.returncode in (125, 126, 127) or "ModuleNotFoundError" in result.stderr:
        raise RuntimeError(result.stderr[-500:])
    return result.returncode == 0 and result.stdout.splitlines()[-1:] == [RESULT + "true"]


def load_cases(code):
    result = {}
    for split, name, id_key, cases_key in (
        ("train", "cases.jsonl", "id", "cases"), ("test", "test-100.jsonl", "row_index", "tests")
    ):
        with (code / name).open() as stream:
            for line in stream:
                item = json.loads(line)
                key = f"{split}/{item[id_key]}"
                if key in result:
                    raise ValueError(f"Duplicate TACO case ID: {key}")
                result[key] = item[cases_key]
    return result


def serve(code, completion_marker, workers, start_marker=None, bubblewrap=None, until_done=False,
          exchange=None):
    exchange = exchange if exchange is not None else code / "judge"
    exchange.mkdir(exist_ok=True)
    cases = load_cases(code)
    sample = {"inputs": ["2 5\n"], "outputs": ["7\n"]}
    for attempt in range(3):
        if grade(sample, "print(sum(map(int, input().split())))", code, diagnostic=True, bubblewrap=bubblewrap):
            break
        time.sleep(3)
    else:
        raise RuntimeError("TACO judge failed its known-correct preflight")
    assert not grade(sample, "print(0)", code, bubblewrap=bubblewrap)
    if start_marker is not None:
        (exchange / "ready").touch()
        wait_until = time.monotonic() + 24 * 3600
        while not start_marker.exists():
            if completion_marker.exists() or time.monotonic() >= wait_until:
                return
            time.sleep(2)
    (exchange / "ready").touch()
    print(f"TACO judge ready with {len(cases)} fixtures and {workers} isolated workers", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def process(path):
            started_at = time.time()
            queued_s = max(0, started_at - path.stat().st_mtime)
            request = json.loads(path.read_text())
            try:
                key = f"{request['split']}/{request['id']}"
                result = {"passed": grade(cases[key], request["solution"], code, bubblewrap=bubblewrap)}
            except Exception as error:
                result = {"error": str(error)}
            output = path.with_suffix(".result")
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(result))
            temp.replace(output)
            path.unlink()
            print(f"TACO {key} queue_s={queued_s:.2f} run_s={time.time() - started_at:.2f} "
                  f"passed={result.get('passed')} error={'error' in result}", flush=True)

        pending = {}
        started = time.monotonic()
        while not completion_marker.exists() and (until_done or time.monotonic() - started < 8 * 3600):
            pending = {path: job for path, job in pending.items() if not job.done()}
            remaining = workers - len(pending)
            queued = sorted(path for path in exchange.glob("*.request") if path not in pending)
            for path in queued[:remaining]:
                pending[path] = pool.submit(process, path)
            time.sleep(0.25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["inside", "serve", "check"])
    parser.add_argument("--code", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--done", type=Path)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--exchange", type=Path, help="directory for grader requests and responses")
    parser.add_argument("--until-done", action="store_true", help="run until the completion marker is written")
    parser.add_argument("--bubblewrap", type=Path, help="use an isolated Linux user namespace instead of Docker")
    args = parser.parse_args()
    if args.mode == "inside":
        inside()
    elif args.mode == "serve":
        if args.done is None:
            parser.error("serve requires --done")
        serve(args.code, args.done, args.workers, args.start, args.bubblewrap, args.until_done, args.exchange)
    else:
        assert grade({"inputs": ["2 5\n"], "outputs": ["7\n"]},
                     "print(sum(map(int, input().split())))", args.code, diagnostic=True, bubblewrap=args.bubblewrap)
        assert grade({"fn_name": "add", "inputs": [[2, 5]], "outputs": [7]},
                     "class Solution:\n    def add(self, a, b):\n        return a + b", args.code,
                     diagnostic=True, bubblewrap=args.bubblewrap)
        print("TACO sandbox preflight passed for stdin/stdout and function calling")
