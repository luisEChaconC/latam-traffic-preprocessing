import base64
import csv
import hashlib
import io
import json
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

HOST = "ucr.cluster"
MANIFEST = "sha256.json"
REPLACEMENT = b"[REDACTED_USER]"
RESPONSE = b"LATAM_SLURM_RESPONSE_V1 "
JOB_ID = r"[1-9][0-9]*"
TERMINAL = {
    b"BOOT_FAIL", b"CANCELLED", b"COMPLETED", b"DEADLINE", b"FAILED",
    b"NODE_FAIL", b"OUT_OF_MEMORY", b"PREEMPTED", b"TIMEOUT",
}
TEXT_SUFFIXES = {".txt", ".log", ".out", ".err", ".md", ".json", ".csv", ".tsv"}


class JobError(Exception):
    pass


def checked_path(path, *, missing=False):
    for current in (*reversed(path.parents), path):
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            if missing:
                return None
            raise

        if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
            raise JobError(f"symlink or special file at {current}")
        if current != path and not stat.S_ISDIR(mode):
            raise JobError(f"expected a directory at {current}")

    return mode


def require_kind(path, *, directory):
    mode = checked_path(path)
    matches = stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)
    if not matches:
        raise JobError(f"unexpected file type at {path}")


@contextmanager
def open_pinned(path, *, directory):
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, directory_flags)
    try:
        for part in path.parts[1:-1]:
            selected = os.open(part, directory_flags, dir_fd=fd)
            os.close(fd)
            fd = selected

        if len(path.parts) > 1:
            flags = directory_flags if directory else os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            selected = os.open(path.name, flags, dir_fd=fd)
            os.close(fd)
            fd = selected

        if not directory and not stat.S_ISREG(os.fstat(fd).st_mode):
            raise JobError(f"expected a regular file at {path}")

        yield fd
    finally:
        os.close(fd)


def read_bytes(path):
    with open_pinned(path, directory=False) as fd, open(fd, "rb", closefd=False) as stream:
        return stream.read()


def tree(path):
    mode = checked_path(path)
    directory = stat.S_ISDIR(mode)
    yield path, directory
    if directory:
        with open_pinned(path, directory=True) as fd:
            children = sorted(os.listdir(fd))
        for name in children:
            yield from tree(path / name)


def mkdir(path):
    checked_path(path, missing=True)
    path.mkdir(parents=True, exist_ok=True)


def redact(data, username):
    censored = data.replace(username, REPLACEMENT)
    if username in censored:
        raise JobError("literal USER remains after replacement")
    return censored


def json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise JobError("duplicate JSON key")
    return result


def invalid_constant(_value):
    raise JobError("invalid JSON constant")


def json_shape(value):
    if isinstance(value, dict):
        return (dict, [json_shape(item) for item in value.values()])
    if isinstance(value, list):
        return (list, [json_shape(item) for item in value])
    return type(value)


def table_rows(text, delimiter):
    rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True))
    if rows and any(len(row) != len(rows[0]) for row in rows):
        raise JobError("inconsistent table row width")
    return rows


def censored_text(source, username):
    suffix = source.suffix.lower()
    if suffix not in TEXT_SUFFIXES:
        raise JobError(f"unsupported text format at {source}")

    original = read_bytes(source)
    censored = redact(original, username)
    before, after = original.decode("utf-8"), censored.decode("utf-8")
    if "\0" in before:
        raise JobError(f"NUL byte in text at {source}")

    if suffix == ".json":
        left, right = (
            json.loads(text, object_pairs_hook=json_object, parse_constant=invalid_constant)
            for text in (before, after)
        )
        if json_shape(left) != json_shape(right):
            raise JobError(f"redaction altered JSON structure at {source}")
    elif suffix in {".csv", ".tsv"}:
        delimiter = "," if suffix == ".csv" else "\t"
        left, right = (table_rows(text, delimiter) for text in (before, after))
        if [len(row) for row in left] != [len(row) for row in right]:
            raise JobError(f"redaction altered table structure at {source}")

    return censored


def inventory(root):
    directories = []
    files = {}
    for path, directory in tree(root):
        relative = path.relative_to(root).as_posix()
        if relative == "." or relative == MANIFEST and not directory:
            continue
        if directory:
            directories.append(relative)
        else:
            with (
                open_pinned(path, directory=False) as fd,
                open(fd, "rb", closefd=False) as stream,
            ):
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            files[relative] = digest.hexdigest()

    return {"directories": sorted(directories), "files": files}


def verify_copy(root, manifest_digest):
    data = read_bytes(root / MANIFEST)
    if hashlib.sha256(data).hexdigest() != manifest_digest:
        raise JobError("SHA-256 manifest digest verification failed")
    expected = json.loads(data, object_pairs_hook=json_object)
    if inventory(root) != expected:
        raise JobError("SHA-256 manifest verification failed")


def create_copy(pairs, root, username):
    targets = {}
    manifest = {"directories": [], "files": {}}
    for source, destination in pairs:
        for path, directory in tree(source):
            target = destination / path.relative_to(source)
            censored = Path(*(os.fsdecode(redact(os.fsencode(part), username))
                              for part in target.parts))
            if censored.parts[0] == MANIFEST or (
                destination.parts[0] != "logs" and censored.parts[0] == "logs"
            ):
                raise JobError("redacted name collides with a reserved collection path")
            if censored in targets:
                raise JobError("redacted collection paths collide")
            targets[censored] = (path, target, directory)

    parents = {}
    for censored, (_path, target, _directory) in targets.items():
        for prefix, original in zip(censored.parents, target.parents, strict=True):
            if prefix == Path("."):
                continue
            if prefix in parents and parents[prefix] != original:
                raise JobError("redacted collection directories collide")
            if prefix in targets and targets[prefix][1:] != (original, True):
                raise JobError("redacted collection paths collide")
            parents[prefix] = original

    for censored, (source, _target, directory) in targets.items():
        target = root / censored
        if directory:
            mkdir(target)
        else:
            mkdir(target.parent)
            data = censored_text(source, username)
            target.write_bytes(data)
            manifest["files"][censored.as_posix()] = hashlib.sha256(data).hexdigest()

    manifest["directories"] = sorted(
        path.as_posix() for path in targets.keys() | parents.keys()
        if path in parents or targets[path][2]
    )
    data = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if username in MANIFEST.encode() or username in data:
        raise JobError("generated manifest contains the literal USER")
    (root / MANIFEST).write_bytes(data)
    manifest_digest = hashlib.sha256(data).hexdigest()
    if username in manifest_digest.encode():
        raise JobError("generated digest contains the literal USER")
    verify_copy(root, manifest_digest)
    return manifest_digest


class RemoteJob:
    def __init__(self, config):
        self.config = config
        self.package = Path(config["package"])
        self.logs = Path(config["logs"])
        self.control = self.package / ".latam"
        self.record = self.control / "submission.id"
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.manifest_digest = None

    def command(self, argv, *, show=True, **options):
        result = subprocess.run(
            argv, stdin=subprocess.DEVNULL, capture_output=True, check=False, **options
        )
        if show or result.returncode:
            self.stdout.extend(result.stdout)
        self.stderr.extend(result.stderr)
        return result

    def hook(self, name, job_id=None, run=None):
        argv = self.config[name]
        if not argv:
            return
        env = os.environ | {"LATAM_JOB_PACKAGE": str(self.package)}
        if run is not None:
            env |= {"SLURM_JOB_ID": job_id, "LATAM_JOB_OUTPUT": str(run)}
        if self.command(argv, cwd=self.config["work"], env=env).returncode:
            raise JobError("consumer command failed")

    def bind(self):
        require_kind(self.control, directory=True)
        identity = self.control / "package.id"
        require_kind(identity, directory=False)
        if identity.read_text() != self.config["identity"]:
            raise JobError("remote package belongs to a different generated package")

    def initialize(self):
        if checked_path(self.package, missing=True) is None:
            mkdir(self.package.parent)
            self.package.mkdir(mode=0o700)
            self.control.mkdir(mode=0o700)
            (self.control / "package.id").write_text(self.config["identity"])

    def stage_begin(self, kinds):
        if checked_path(self.record, missing=True) is not None:
            raise JobError("submission already started. Generate a new package.")

        (self.control / "ready").unlink(missing_ok=True)

        mkdir(self.logs)
        mkdir(self.package / "runs")
        script = self.package / "job.sbatch"
        self.upload_file(script)
        for (_source, target), directory in zip(self.config["uploads"], kinds, strict=True):
            target = Path(target)
            if directory:
                mkdir(target)
            else:
                self.upload_file(target)

    @staticmethod
    def upload_file(target):
        mode = checked_path(target, missing=True)
        if mode is None:
            # Rsync only unescapes a protected glob when the complete remote path exists.
            mkdir(target.parent)
            target.touch(exist_ok=False)
        elif not stat.S_ISREG(mode):
            raise JobError(f"expected an upload file at {target}")

    def stage_end(self):
        require_kind(self.package / "job.sbatch", directory=False)
        self.hook("stage_argv")
        (self.control / "ready").touch()

    def submit(self):
        previous = checked_path(self.record, missing=True)
        if previous is not None:
            require_kind(self.record, directory=False)
            if re.fullmatch(JOB_ID + r"\n", self.record.read_text()):
                raise JobError("already submitted. Generate a new package.")
            raise JobError(
                f"submission outcome is uncertain. Check Slurm for {self.config['job_name']} "
                "before generating a new package."
            )

        require_kind(self.control / "ready", directory=False)
        require_kind(self.package / "job.sbatch", directory=False)
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("SBATCH_") and key != "SLURM_CLUSTERS"}

        # An empty record reserves the submission even if sbatch or SSH is interrupted.
        with self.record.open("x") as stream:
            result = self.command(
                ["sbatch", "--parsable", "job.sbatch"], show=False, cwd=self.package, env=env
            )
            match = re.fullmatch(rb"(" + JOB_ID.encode() + rb")(?:;[^;\s]+)?\n?", result.stdout)
            if result.returncode or match is None:
                if not result.returncode:
                    self.stdout.extend(result.stdout)
                raise JobError(
                    f"submission outcome is uncertain. Check Slurm for {self.config['job_name']} "
                    "before generating a new package."
                )
            job_id = match[1].decode("ascii")
            stream.write(job_id + "\n")
            stream.flush()
            os.fsync(stream.fileno())

        self.stdout.extend(job_id.encode("ascii") + b"\n")

    def scheduler(self, job_id, *, status=False):
        env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("SQUEUE_", "SACCT_")) and key != "SLURM_CLUSTERS"
        }
        # A finished ID may make squeue --jobs fail. Inspect this user's live queue instead.
        queue = self.command([
            "squeue", "--local", "--all", "--me", "--noheader", "--states=all",
            "--format=%i|%T|%R",
        ], show=False, env=env)
        job_bytes = job_id.encode("ascii")
        matching = [row for row in queue.stdout.splitlines(keepends=True)
                    if row.split(b"|", 1)[0] == job_bytes]
        queue_states = [row.rstrip(b"\r\n").split(b"|", 2) for row in matching]
        active = any(len(fields) != 3 or fields[1] not in TERMINAL for fields in queue_states)
        if status and not queue.returncode:
            self.stdout.extend(b"".join(matching))

        accounting = self.command([
            "sacct", "--local", "--allocations", "--noheader", "--parsable2", "--duplicates",
            f"--jobs={job_id}", "--format=JobIDRaw,State%64,ExitCode",
        ], show=status, env=env)
        if queue.returncode or accounting.returncode:
            raise JobError("Slurm query failed")
        if status:
            return

        rows = [row.split(b"|") for row in accounting.stdout.splitlines()]
        exact = [row for row in rows if row[0] == job_bytes]
        if active or len(exact) != 1 or len(exact[0]) != 3:
            raise JobError("Slurm did not confirm a unique terminal job")
        state = exact[0][1].strip()
        if re.fullmatch(rb"CANCELLED by [0-9]+", state):
            state = b"CANCELLED"
        if state not in TERMINAL:
            raise JobError("Slurm did not confirm a terminal job")

    def collect(self, job_id, token, username):
        require_kind(self.record, directory=False)
        if self.record.read_text() != job_id + "\n":
            raise JobError("job ID does not match this package's submission record")
        self.scheduler(job_id)

        run = self.package / "runs" / job_id
        require_kind(run, directory=True)
        logs = [self.logs / f"slurm-{job_id}.{suffix}" for suffix in ("out", "err")]
        for log in logs:
            require_kind(log, directory=False)

        pairs = [(log, Path("logs") / log.name) for log in logs]
        for relative, local, checksums in self.config["downloads"]:
            if checksums:
                raise JobError("download requires a compatible export without embedded checksums")
            source = run / relative
            if checked_path(source, missing=True) is not None:
                for _ in tree(source):
                    pass
            pairs.append((source, Path(local)))

        self.hook("collect_argv", job_id, run)
        for log in logs:
            require_kind(log, directory=False)

        transfer = self.control / f"transfer-{token}"
        transfer.mkdir(mode=0o700)
        try:
            self.manifest_digest = create_copy(pairs, transfer, username)
        except BaseException:
            shutil.rmtree(transfer)
            raise

    def run(self, action, args, username):
        if action == "status":
            self.scheduler(args[0], status=True)
            return

        if action == "stage_begin":
            self.stage_begin(*args)
        elif action == "stage_end":
            self.stage_end(*args)
        elif action == "submit":
            self.submit()
        elif action == "collect":
            self.collect(*args, username)
        elif action == "cleanup":
            transfer = self.control / f"transfer-{args[0]}"
            if checked_path(transfer, missing=True) is not None:
                require_kind(transfer, directory=True)
                shutil.rmtree(transfer)


def remote_entry(config, action, args):
    username = os.environb.get(b"USER")
    job = RemoteJob(config)
    status = 1
    if not username:
        job.stderr.extend(b"remote action requires a nonempty USER\n")
    elif username in REPLACEMENT:
        job.stderr.extend(b"remote literal replacement cannot be verified\n")
    else:
        try:
            if action == "stage_begin":
                job.initialize()
            if action != "status":
                job.bind()
            job.run(action, args, username)
            status = 0
        except (JobError, ValueError, OSError, RecursionError, csv.Error) as error:
            job.stderr.extend(os.fsencode(str(error)) + b"\n")

    try:
        out, err = (
            redact(bytes(data), username) if username else bytes(data)
            for data in (job.stdout, job.stderr)
        )
    except JobError:
        status, out, err = 1, b"", b""
    payload = json.dumps([
        status, base64.b64encode(out).decode(), base64.b64encode(err).decode(),
        job.manifest_digest if status == 0 else None,
    ])
    sys.stdout.buffer.write(RESPONSE + payload.encode("ascii") + b"\n")


def remote(runtime, config, action, *args):
    source = runtime + f"\nremote_entry({config!r}, {action!r}, {args!r})\n"
    command = f"exec {shlex.quote(config['remote_python'])} -I -S -"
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
        status, out, err, digest = json.loads(result.stdout[len(RESPONSE):])
        if type(status) is not int or status not in {0, 1}:
            raise ValueError("invalid status")
        if action == "collect" and status == 0:
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("invalid manifest digest")
        elif digest is not None:
            raise ValueError("unexpected manifest digest")
        out = base64.b64decode(out, validate=True)
        err = base64.b64decode(err, validate=True)
    except (ValueError, TypeError):
        raise JobError("SSH transport or remote response failed") from None

    sys.stdout.buffer.write(out)
    sys.stderr.buffer.write(err)
    return (digest or True) if status == 0 else False


def rsync_path(path):
    # Protected arguments avoid shell expansion. Rsync itself still expands remote globs.
    if any(char in path for char in "[*?"):
        path = re.sub(r"([\\*?\[])", r"\\\1", path)
    return f"{HOST}:{path}"


def rsync(source, target, operation):
    options = ["--recursive", "--times", "-s", "--rsh=ssh -T"]
    if operation == "upload":
        options.extend(("--checksum", "--perms"))
    env = {key: value for key, value in os.environ.items() if key != "RSYNC_OLD_ARGS"}
    try:
        result = subprocess.run(
            ["rsync", *options, "--", source, target], env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
    except OSError:
        raise JobError(f"rsync {operation} failed") from None
    if result.returncode:
        raise JobError(f"rsync {operation} failed")


def stage(runtime, config, directory):
    kinds = []
    require_kind(directory / "job.sbatch", directory=False)
    for source, _target in config["uploads"]:
        try:
            entries = tree(Path(source))
            _, is_directory = next(entries)
            for _ in entries:
                pass
            kinds.append(is_directory)
        except (OSError, JobError):
            raise JobError("upload source is missing or contains unsupported paths") from None

    if not remote(runtime, config, "stage_begin", kinds):
        raise JobError("remote staging setup failed")
    rsync(
        str(directory / "job.sbatch"),
        rsync_path(f"{config['package']}/job.sbatch"),
        "upload",
    )
    for (source, target), is_directory in zip(config["uploads"], kinds, strict=True):
        suffix = "/" if is_directory else ""
        rsync(source + suffix, rsync_path(target + suffix), "upload")
    if not remote(runtime, config, "stage_end"):
        raise JobError("remote staging failed")


def download(runtime, config, directory, job_id):
    final = directory / f"collected-{job_id}"
    if os.path.lexists(final):
        raise JobError("local collection destination already exists")

    token = secrets.token_hex(16)
    transfer = f"{config['package']}/.latam/transfer-{token}/"
    try:
        digest = remote(runtime, config, "collect", job_id, token)
        if not digest:
            raise JobError("remote collection or verification failed")
        with tempfile.TemporaryDirectory(prefix=".collect-", dir=directory) as staging:
            rsync(rsync_path(transfer), staging + "/", "download")
            try:
                verify_copy(Path(staging), digest)
            except (JobError, ValueError, OSError, RecursionError):
                raise JobError("local SHA-256 manifest verification failed") from None
            if os.path.lexists(final):
                raise JobError("local collection destination already exists")
            Path(staging).rename(final)
    finally:
        try:
            if not remote(runtime, config, "cleanup", token):
                raise JobError("missing cleanup confirmation")
        except JobError:
            print("collect: remote transfer cleanup failed", file=sys.stderr)


def main(config):
    script, *args = sys.argv[1:]
    if (
        len(args) == 1 and args[0] in {"prepare", "submit"}
        or len(args) == 2 and args[0] in {"status", "collect"} and re.fullmatch(JOB_ID, args[1])
    ):
        action = args[0]
    else:
        print("Usage: ./job.sh {prepare|submit|status JOB_ID|collect JOB_ID}", file=sys.stderr)
        raise SystemExit(2)

    try:
        script = Path(script).resolve()
        runtime = script.read_text(encoding="utf-8").split("\n", 2)[2].rsplit("\nmain(", 1)[0]
        if action == "prepare":
            stage(runtime, config, script.parent)
        elif action == "collect":
            download(runtime, config, script.parent, args[1])
        elif not remote(runtime, config, action, *args[1:]):
            raise JobError("remote operation failed")
    except JobError as error:
        print(f"{action}: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    except (OSError, ValueError, IndexError, RecursionError):
        print(f"{action}: local package operation failed", file=sys.stderr)
        raise SystemExit(1) from None
