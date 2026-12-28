"""Run generated Python in a disposable offline container on the local Docker engine."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import stat
import tarfile
import tempfile

# Multi-architecture manifest of the official python:3.12-slim-bookworm image.
# Provision separately. Jobs never fetch runtimes or select their own image.
IMAGE = "python@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2"
DOCKER = ("/usr/bin/docker", "--host=unix:///var/run/docker.sock")
_MAX_INPUT = 8 * 1024 * 1024
_MAX_FILES = 512
_EXCLUDE = {"venv", "node_modules", "__pycache__", "credentials", "secrets"}
# The host creates a fresh archive of regular files. Paths inside it never
# become Docker options or host mounts. Extract only in the private tmpfs.
_BOOTSTRAP = """
import os, sys, tarfile
from pathlib import Path
with tarfile.open(mode='r|', fileobj=sys.stdin.buffer) as archive:
    archive.extractall('/tmp/playground', filter='data')
os.chdir('/tmp/playground')
if sys.argv[1] == 'sandbox/run.py':
    # The wrapper runs in isolated Python mode and sets PYTHONSAFEPATH
    # for its child. Expose only this snapshot's script and goal directories.
    script_dir = os.path.dirname(sys.argv[2])
    work = Path.cwd() / 'work'
    goal_dir = str(work / Path(sys.argv[2]).relative_to(work).parts[0])
    os.environ['PYTHONPATH'] = os.pathsep.join(dict.fromkeys([script_dir, goal_dir]))
os.execv(sys.executable, [sys.executable, '-I', '-B', *sys.argv[1:]])
"""


@contextmanager
def _directory(path, parent_fd=None):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    try:
        yield fd
    finally:
        os.close(fd)


def _copy_file(archive, parent_fd, name, destination, remaining):
    """Read one ordinary file through its open parent. Never dereference a link."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=parent_fd), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Sandbox inputs must be regular files without links")
        if info.st_size > remaining:
            raise ValueError("Sandbox inputs exceed 8 MiB")
        member = tarfile.TarInfo(str(destination))
        member.size = info.st_size
        archive.addfile(member, stream)
        return info.st_size


def _snapshot(archive, root: Path, relative: Path):
    """Send the Playground wrapper and one goal, excluding private and build files."""
    goal = Path(*relative.parts[:2])
    with _directory(root) as root_fd:
        with _directory("sandbox", root_fd) as runner_fd:
            used = _copy_file(archive, runner_fd, "run.py", "sandbox/run.py", _MAX_INPUT)
        with _directory("work", root_fd) as work_fd, _directory(goal.name, work_fd) as goal_fd:
            count = 0
            folders = 0
            found = False
            for folder, dirs, files, fd in os.fwalk(".", dir_fd=goal_fd):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d.casefold() not in _EXCLUDE]
                folders += len(dirs)
                if folders > 512 or len(Path(folder).parts) > 32:
                    raise ValueError("Sandbox goal has too many directories or nesting levels")
                for name in files:
                    if name.startswith(".") or name.endswith((".key", ".pem", ".bak", ".pyc")):
                        continue
                    if any(word in name.casefold() for word in ("secret", "credential", "private_key", "token")):
                        continue
                    count += 1
                    if count > _MAX_FILES:
                        raise ValueError("Sandbox goal exceeds 512 files")
                    dest = goal / folder / name
                    used += _copy_file(archive, fd, name, dest, _MAX_INPUT - used)
                    found |= dest == relative
            if not found:
                raise ValueError("Requested script is missing from the sandbox snapshot")


def run_isolated(path: Path, args: list[str], timeout: int, run_bounded, *, playground: Path | None):
    """Run an approved standalone script or a Playground goal, with no host fallback."""
    with tempfile.TemporaryFile() as inputs:
        with tarfile.open(fileobj=inputs, mode="w") as archive:
            if playground is not None:
                relative = path.relative_to(playground)
                if (len(relative.parts) < 3 or relative.parts[0] != "work"
                        or ".." in relative.parts or os.pathsep in str(relative)):
                    raise ValueError("Invalid Playground script path")
                _snapshot(archive, playground, relative)
                target = ["sandbox/run.py", f"/tmp/playground/{relative}", "--timeout", str(timeout), "--", *args]
            else:
                # Interactive standalone checks receive only their approved source file.
                _copy_file(archive, None, str(path), "main.py", _MAX_INPUT)
                target = ["main.py", *args]
        inputs.seek(0)
        # The in-container deadline also covers a disconnected client. The host
        # deadline bounds Docker startup and pipe draining independently.
        wall = timeout + 2 if playground is not None else timeout
        command = [
            *DOCKER, "run", "--rm", "--pull=never", "--interactive", "--runtime=runc",
            "--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--pids-limit=16", "--memory=128m",
            "--memory-swap=128m", "--cpus=0.75", "--log-driver=none", "--ipc=none",
            "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=24m,mode=1777",
            "--ulimit=nofile=128:128", "--ulimit=core=0:0",
            "--entrypoint=/usr/bin/timeout", IMAGE, "-k", "1s", str(wall),
            "/usr/local/bin/python", "-I", "-B", "-c", _BOOTSTRAP, *target,
        ]
        try:
            result = run_bounded(
                command, stdin=inputs, env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"},
                output_chars=65536 if playground is not None else 2000, timeout=wall + 10,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("Docker is required for isolated Python execution") from exc
        if result.returncode in (124, 137):
            raise RuntimeError("Sandbox reached its time or memory limit")
        if result.returncode in (125, 126, 127):
            raise RuntimeError("Isolated runtime unavailable. Check the local Docker service and pinned Python image.")
        return result
