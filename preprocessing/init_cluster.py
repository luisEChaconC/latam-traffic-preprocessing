import argparse
import base64
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen
from zipfile import ZipFile, ZipInfo

from ._slurm_helper import HOST, JobError, distribution_name, rsync, rsync_path

DEFAULT_PYTHON = (
    "/opt/spack/opt/spack/linux-rhel8-icelake/gcc-12.2.0/"
    "python-3.11.9-kywavjjrdbq6lvo42rijiatpn5ytkfwo/bin/python3"
)
SOURCE = Path(__file__).parent
RESPONSE = b"LATAM_CLUSTER_INIT_V1 "
REMOTE_WRAPPER = r"""
import base64, contextlib, io, json, os, sys, traceback
prefix = b"LATAM_CLUSTER_INIT_V1 "
stdout, stderr = io.StringIO(), io.StringIO()
status = 0
try:
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        exec(compile(sys.stdin.read(), "<cluster-initializer>", "exec"), globals())
except SystemExit as error:
    status = error.code if type(error.code) is int else (0 if error.code is None else 1)
except BaseException:
    status = 1
    traceback.print_exc(file=stderr)
username = os.environb.get(b"USER")
if not username or username in b"[REDACTED_USER]":
    status, internal, out, err = 1, b"", b"", b"remote USER could not be verified"
else:
    internal = globals().get("__cluster_internal_response__", b"")
    if isinstance(internal, str):
        internal = internal.encode("utf-8")
    if not isinstance(internal, bytes):
        status, internal = 1, b""
    out = stdout.getvalue().encode("utf-8").replace(username, b"[REDACTED_USER]")
    err = stderr.getvalue().encode("utf-8").replace(username, b"[REDACTED_USER]")
    if username in out or username in err:
        status, internal, out = 1, b"", b""
        err = b"remote literal replacement could not be verified"
payload = [
    status, base64.b64encode(internal).decode(),
    base64.b64encode(out).decode(), base64.b64encode(err).decode(),
]
sys.stdout.buffer.write(prefix + json.dumps(payload).encode("ascii") + b"\n")
"""
HEX = re.compile(r"[0-9a-f]{64}")
WHEEL = re.compile(
    r"([A-Za-z0-9_]+)-([A-Za-z0-9.!+_]+)(?:-[A-Za-z0-9_]+)?"
    r"-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+-[A-Za-z0-9_.]+\.whl"
)


def read_lock(path):
    lock = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(lock, dict) or set(lock) != {"pip", "wheels"}:
        raise JobError("lock must contain pip and wheels")
    wheels = lock["wheels"]
    if not isinstance(wheels, list) or not wheels:
        raise JobError("lock must contain a nonempty wheels list")

    artifacts = {}
    requirements = {}
    for entry, is_wheel in [(lock["pip"], False), *((wheel, True) for wheel in wheels)]:
        if (
            not isinstance(entry, dict) or set(entry) != {"url", "sha256"}
            or not isinstance(entry["url"], str) or not isinstance(entry["sha256"], str)
            or not HEX.fullmatch(entry["sha256"])
        ):
            raise JobError("each lock entry must contain an HTTPS URL and a SHA-256 hash")
        url = urlsplit(entry["url"])
        if url.scheme != "https" or not url.hostname or url.username is not None:
            raise JobError("artifact URL must use HTTPS and contain no credentials")
        name = unquote(url.path.rsplit("/", 1)[-1])
        if is_wheel:
            match = WHEEL.fullmatch(name)
            if match is None:
                raise JobError("wheel URLs must end in a wheel filename")
            distribution = distribution_name(match[1])
            if distribution in requirements:
                raise JobError(f"lock contains multiple wheels for {distribution}")
            requirements[distribution] = (
                f"{distribution}=={match[2]} --hash=sha256:{entry['sha256']}"
            )
            artifacts[f"wheelhouse/{name}"] = entry
        else:
            artifacts["pip.pyz"] = entry

    profile = "".join(requirements[name] + "\n" for name in sorted(requirements))
    return artifacts, profile.encode()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path, entry):
    if path.is_file() and digest(path) == entry["sha256"]:
        return

    name = path.name
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            with urlopen(entry["url"], timeout=60) as response:
                if urlsplit(response.geturl()).scheme != "https":
                    raise JobError(f"artifact redirected away from HTTPS: {name}")
                shutil.copyfileobj(response, pending)
            pending.close()
            if digest(temporary) != entry["sha256"]:
                raise JobError(f"SHA-256 mismatch: {name}")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def send_python(interpreter, source):
    command = shlex.join(["exec", interpreter, "-I", "-S", "-c", REMOTE_WRAPPER])
    try:
        result = subprocess.run(
            ["ssh", "-T", HOST, command], input=source.encode("utf-8"),
            capture_output=True, check=False,
        )
    except OSError:
        raise JobError("SSH transport failed") from None

    if result.returncode or not result.stdout.startswith(RESPONSE):
        raise JobError("SSH transport or remote execution failed")
    try:
        status, internal, stdout, stderr = json.loads(result.stdout[len(RESPONSE):])
        if type(status) is not int or status not in {0, 1}:
            raise ValueError("invalid status")
        internal = base64.b64decode(internal, validate=True)
        stdout = base64.b64decode(stdout, validate=True)
        stderr = base64.b64decode(stderr, validate=True)
    except (ValueError, TypeError):
        raise JobError("SSH transport or remote response failed") from None

    return status, internal, stdout, stderr


def initialize(args):
    artifacts, profile = read_lock(args.lock)
    hashes = {path: entry["sha256"] for path, entry in artifacts.items()}
    hashes["cuda-base.txt"] = hashlib.sha256(profile).hexdigest()
    identity = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    cache = args.cache.absolute() / "objects"
    cache.mkdir(parents=True, exist_ok=True)
    for relative, entry in artifacts.items():
        download(cache / hashes[relative], entry)
    profile_path = cache / hashes["cuda-base.txt"]
    if not profile_path.is_file() or digest(profile_path) != profile_path.name:
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as pending:
            path = Path(pending.name)
            try:
                pending.write(profile)
                pending.close()
                path.replace(profile_path)
            finally:
                path.unlink(missing_ok=True)

    modules = {
        f"preprocessing/{name}": (SOURCE / name).read_bytes()
        for name in ("__init__.py", "_slurm_helper.py", "bootstrap_cluster.py")
    }
    modules["__main__.py"] = (
        b"from preprocessing.bootstrap_cluster import main\nraise SystemExit(main())\n"
    )
    with tempfile.TemporaryDirectory() as scratch:
        bundle = Path(scratch) / "bootstrap.pyz"
        with ZipFile(bundle, "w") as archive:
            for name, data in modules.items():
                archive.writestr(ZipInfo(name), data)
        code_hash = digest(bundle)
        helper = modules["preprocessing/_slurm_helper.py"].decode()
        setup = f"""
import pwd
root = Path({args.shared_root!r} or
            (Path("/scratch/global") / pwd.getpwuid(os.getuid()).pw_name / "latam-traffic"))
mkdir(root)
storage = root / ".cluster-bootstrap"
assets = storage / "assets" / {identity!r}
code = storage / "code" / {code_hash!r}
objects = storage / "objects"
mkdir(objects)
mkdir(assets)
mkdir(assets / "wheelhouse")
mkdir(code)
for path in (*[objects / name for name in {sorted(set(hashes.values()))!r}],
             code / "bootstrap.pyz"):
    mode = checked_path(path, missing=True)
    if mode is not None and not stat.S_ISREG(mode):
        raise JobError("expected a regular file in bootstrap storage")
__cluster_internal_response__ = json.dumps(
    [str(root), str(assets), str(code), str(objects)]
)
"""
        status, internal, stdout, stderr = send_python(args.python, helper + setup)
        sys.stdout.buffer.write(stdout)
        sys.stderr.buffer.write(stderr)
        if status:
            raise JobError("remote staging failed")
        root, remote_assets, remote_code, remote_objects = json.loads(internal)
        files = Path(scratch) / "files.txt"
        files.write_text("\n".join(sorted(set(hashes.values()))) + "\n", encoding="ascii")
        rsync(f"{cache}/", rsync_path(f"{remote_objects}/"), "upload", files_from=files)
        rsync(str(bundle), rsync_path(f"{remote_code}/"), "upload")

    verify = f"""
import runpy
assets, bundle = Path({remote_assets!r}), Path({remote_code!r}) / "bootstrap.pyz"
objects = Path({remote_objects!r})
for file, expected in [(objects / value, value) for value in {sorted(set(hashes.values()))!r}] + [
    (bundle, {code_hash!r}),
]:
    with open_pinned(file, directory=False) as fd, open(fd, "rb", closefd=False) as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise JobError(f"transferred file failed SHA-256 verification: {{file.name}}")
for name, expected in {hashes!r}.items():
    source, target = objects / expected, assets / name
    mode = checked_path(target, missing=True)
    if mode is not None:
        require_kind(target, directory=False)
        if target.samefile(source):
            continue
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        pending = Path(directory) / target.name
        os.link(source, pending)
        pending.replace(target)
sys.argv = [str(bundle), "--python", {args.python!r}, "--shared-root", {root!r},
            "--artifact-root", str(assets), "--min-free-gib", {str(args.min_free_gib)!r}]
import contextlib
import io
config = io.StringIO()
with contextlib.redirect_stdout(config):
    try:
        runpy.run_path(str(bundle), run_name="__main__")
    except SystemExit as error:
        if error.code:
            raise
__cluster_internal_response__ = json.dumps(json.loads(config.getvalue()), indent=2) + chr(10)
"""
    status, internal, stdout, stderr = send_python(args.python, helper + verify)
    sys.stderr.buffer.write(stderr)
    if status:
        raise JobError("remote environment bootstrap failed")
    sys.stdout.buffer.write(internal)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download a locked CUDA wheelhouse and bootstrap the shared cluster environment.",
        epilog=(
            'Use a JSON lock with keys "pip" and "wheels". Each entry has "url" and "sha256". '
            'Include a single compatible wheel for every pinned distribution, including transitive '
            'dependencies. The "pip" entry pins the pip zipapp.'
        ),
    )
    parser.add_argument("--lock", type=Path, required=True, help="Trusted CUDA artifact lock")
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    parser.add_argument("--cache", type=Path, default=cache / "latam-traffic/cluster")
    parser.add_argument("--python", default=DEFAULT_PYTHON, help="Absolute cluster interpreter path")
    parser.add_argument("--shared-root", help="Default: /scratch/global/<cluster user>/latam-traffic")
    parser.add_argument("--min-free-gib", type=int, default=10)
    args = parser.parse_args(argv)

    for name, value in (("--python", args.python), ("--shared-root", args.shared_root)):
        if value is not None and (
            not Path(value).is_absolute() or ".." in Path(value).parts
            or value.startswith("//") or any(c in value for c in "\x00\r\n")
        ):
            parser.error(f"{name} must be an absolute path without parent traversal")
    if args.shared_root is not None and Path(args.shared_root) == Path("/"):
        parser.error("--shared-root must name a dedicated project directory")
    if args.min_free_gib < 1:
        parser.error("--min-free-gib must be positive")

    try:
        initialize(args)
    except (JobError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"cluster initialization: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
