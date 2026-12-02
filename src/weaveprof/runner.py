"""Capability: build a copy and run the program under test (Spec 4.1 item 3).

Responsible for: copying the source and the input files into a working copy;
running the `build` commands; starting one run with an allow-listed
environment, the caller's `wrap` outermost, and a timeout; collecting what
each tested process reported; looking for secrets in what a run left;
removing the working directory.
Not responsible for: choosing GPUs, queueing or locking. Those belong to the
caller and arrive through `wrap` and `env` (Spec 5.3). What a run measures
is decided by the plan it is given (pipeline).

The working directory, one per profile call:

    WEAVEPROF_WORK      marks it as the engine's: `clean` removes nothing else
    <copy>/             a copy of the source plus the input files, built there
    home-<copy>/        HOME of everything run in that copy, kept across its runs,
                        so that a kernel compiled at run time (and cached under
                        HOME) is compiled once per build, not once per run
    helper/weaveprof/   the helper library only, put on PYTHONPATH
    lib/                where the helper compiles its C core

It is readable by its owner only (0700), and so are the copy's HOME and each
run's out_dir (`private_dir`), and the collector's raw directory in it (capture
does the same): on a shared machine, other users must not read a run's logs,
results or the collector's report, which can hold other processes' environments.

The environment the build and the tested program get is not the engine's
own: only the allow-list below from it, then HOME and TMPDIR of the copy,
then run.json's `env`, then what the engine adds. The login environment of a
shared machine holds real keys; nothing else reaches the program.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import weaveprof
from weaveprof.formats.feedback import Problem, Rejected
from weaveprof.formats.probe import FILE_NAME as PROBE_FILE
from weaveprof.formats.run import FILE_NAME as RUN_FILE
from weaveprof.formats.run import RunSpec
from weaveprof.formats.vocab import Action, Check
from weaveprof.model import RunOutcome, RunPlan
from weaveprof.platforms import VENDORS

# The allow-list: these, and what each vendor names (a name ending in "_" is a prefix).
ALLOWED = ("PATH", "LD_LIBRARY_PATH", "LANG", "LC_ALL", "TZ") + tuple(
    name for vendor in VENDORS for name in vendor.environment
)
MARK = "WEAVEPROF_WORK"
PLAN_VARIABLE = "WEAVEPROF_RUNONCE"  # the helper reads its plan from the file this names
# Names that look like a secret's: never passed on, even when a vendor's prefix lets them in,
# and their values must not turn up in anything a run leaves. XAUTHORITY is a path.
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|(?<!X)AUTH|COOKIE", re.IGNORECASE)
# Between `wrap` and the program: note when the program really starts, and its process.
_STARTER = 'echo "$$" > "$0"; exec "$@"'
_CHUNK = 64 << 20  # bytes of a file searched at a time
_GRACE_S = 10  # after SIGTERM, how long the command and the program get to end


def make_copy(source_dir: Path, input_dir: Path, work_dir: Path, name: str) -> Path:
    """Copy the source directory, then the input files into the copy's root.

    Raises Rejected when an input file has the same name as a source file,
    or when `input_dir` is inside `source_dir` (UI 3.1).
    """
    source, inputs = source_dir.resolve(), input_dir.resolve()
    if inputs == source or source in inputs.parents:
        raise _rejected(
            f"the input directory {input_dir} is inside the source directory; put it outside",
            "input_dir",
        )
    if work_dir.is_dir() and any(work_dir.iterdir()) and not (work_dir / MARK).is_file():
        # `clean` removes whatever carries the mark: never put it on someone else's directory
        raise ValueError(f"{work_dir} is not empty and not a working directory of the engine")
    private_dir(work_dir)
    (work_dir / MARK).touch()
    copy = work_dir / name
    if copy.exists():
        shutil.rmtree(copy)
    shutil.copytree(source, copy, symlinks=True)
    extra = [f for f in sorted(inputs.iterdir()) if f.name not in (PROBE_FILE, RUN_FILE)]
    clashes = [f.name for f in extra if (copy / f.name).exists() or (copy / f.name).is_symlink()]
    if clashes:
        raise _rejected(
            "input files with the names of files in the source directory: " + ", ".join(clashes),
            "input_dir",
            names=clashes,
        )
    for f in extra:
        if f.is_dir():
            shutil.copytree(f, copy / f.name, symlinks=True)
        else:
            shutil.copy2(f, copy / f.name)
    return copy


def private_dir(path: Path) -> Path:
    """Make the directory `path` (and missing parents), readable by its owner only.
    `chmod` again after `mkdir`: mkdir's mode is narrowed by the umask, and does
    nothing to a directory that is already there."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def build(copy_dir: Path, spec: RunSpec, log: Path) -> int:
    """Run the `build` commands in order; return the first non-zero exit status, else 0.

    Each is one shell command line, run with bash at the root of the copy,
    outside `wrap`, with the same environment the tested program gets, and
    nothing on its standard input (the engine's may be the MCP connection).
    """
    env = _environment(spec, copy_dir, {})
    shell = shutil.which("bash") or "/bin/sh"
    with log.open("a") as out:
        for command in spec.build:
            out.write(f"$ {command}\n")
            out.flush()
            done = subprocess.run(
                [shell, "-c", command],
                cwd=copy_dir,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
            if done.returncode != 0:
                out.write(f"[exit status {done.returncode}]\n")
                return done.returncode
    return 0


def run(
    copy_dir: Path,
    spec: RunSpec,
    plan: RunPlan,
    command_prefix: list[str],
    extra_env: dict[str, str],
    out_dir: Path,
) -> RunOutcome:
    """Run the tested program once.

    The command is `spec.wrap + command_prefix + spec.run`: `wrap` stays
    outermost so that whatever it selects is already decided when the
    collector in `command_prefix` starts (UI 1.4). The timeout counts from
    the moment the tested process starts, not from when `wrap` was started:
    a one-line shell between the two notes that moment. `wrap` must run the
    command on this machine, its arguments as they are ("$@").

    When the run ends, whatever is left of the command's process group and
    of the program's is killed. The program's group is noted once, at the
    first check (every 0.2 s) that finds it running, and never read again.
    """
    work_dir = copy_dir.parent
    if work_dir.resolve() not in out_dir.resolve().parents:
        # The run's files, the collector's report among them, stay in the working
        # directory, which is the owner's only and removed by `clean` (review 18).
        raise ValueError(f"{out_dir} is not inside the working directory {work_dir}")
    private_dir(out_dir)
    plan_file = out_dir / "plan.json"
    fields = asdict(plan) | {"out_dir": str(out_dir), "lib_dir": str(work_dir / "lib")}
    plan_file.write_text(json.dumps(fields, indent=1))
    env = _environment(spec, copy_dir, extra_env)
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(_helper(work_dir)), env.get("PYTHONPATH")])
    )
    env[PLAN_VARIABLE] = str(plan_file)
    started = out_dir / "started"
    started.unlink(missing_ok=True)
    command = [*spec.wrap, *command_prefix, "/bin/sh", "-c", _STARTER, str(started), *spec.run]
    log = out_dir / "run.log"
    began = time.time()
    timed_out = False
    with log.open("wb") as out:
        process = subprocess.Popen(
            command,
            cwd=copy_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        groups = {process.pid}  # start_new_session: the command leads a group of its own
        program: set[int] = set()
        while process.poll() is None:
            # Noted once, while the program runs: after it ends, the number in `started`
            # may be another process's, whose group must never be killed.
            program = program or _group_of(started)
            groups |= program
            if started.exists() and time.time() - started.stat().st_mtime > spec.timeout_s:
                timed_out = True
                _stop(process, groups)
                break
            time.sleep(0.2)
        exit_code = process.wait()
        _signal(groups, signal.SIGKILL)  # what is left of either group: a run leaves nothing
    ended = time.time()
    start = started.stat().st_mtime if started.exists() else None
    results = sorted(out_dir.glob("process-*/result.json"))
    files = [p for p in out_dir.rglob("*") if p.is_file()]
    unread: list[Path] = []
    found = leaked(files, os.environ, unread)
    return RunOutcome(
        exit_code=None if timed_out else exit_code,
        started=start is not None,
        timed_out=timed_out,
        queued_s=round((start or ended) - began, 3),
        ran_s=round(ended - start, 3) if start else 0.0,
        processes=tuple(json.loads(path.read_text()) for path in results),
        log=log,
        leaked=found,
        unread=tuple(str(p) for p in unread),
    )


def clean(work_dir: Path) -> None:
    """Remove a working directory `make_copy` made, and nothing else."""
    if not (work_dir / MARK).is_file():
        raise ValueError(f"{work_dir} is not a working directory of the engine; not removed")
    shutil.rmtree(work_dir)


def leaked(
    files: list[Path],
    environ: os._Environ | dict[str, str],
    skipped: list[Path] | None = None,
) -> tuple[str, ...]:
    """Names (never values) of the engine's secret-looking environment
    variables whose values turn up in any of these files.

    Every file is searched whatever its size, a piece at a time, except the
    saved outputs and records (`*.bin`): raw numbers, and the largest files.
    A file this user cannot read (a raised collector's, 0600) is passed by and,
    when `skipped` is given, put in it: not searched is not "holds nothing".
    """
    secrets = _secrets(environ)
    found: set[str] = set()
    overlap = max((len(form) for forms in secrets.values() for form in forms), default=0)
    for path in files:
        if not secrets or path.suffix == ".bin":
            continue
        try:
            f = path.open("rb")
        except OSError:
            if skipped is not None:
                skipped.append(path)
            continue
        with f:
            tail = b""
            while piece := f.read(_CHUNK):
                data = tail + piece  # a value across two pieces is found too
                found |= {n for n, forms in secrets.items() if any(f in data for f in forms)}
                tail = data[-overlap:]
    return tuple(sorted(found))


def secret_count(environ: os._Environ | dict[str, str]) -> int:
    """How many values `leaked` knows to look for: 0 means a search finds nothing because
    there is nothing to look for, not because nothing is there (review 24)."""
    return len(_secrets(environ))


def mask(files: list[Path], environ: os._Environ | dict[str, str]) -> dict[Path, tuple[str, ...]]:
    """In these files, replace each value of the engine's secret-looking environment
    variables with `[NAME removed]`; per file changed, the names (never the values).

    For the small files a call keeps (log tails, summary, feedback, the diff, the
    inputs): each is read whole. Saved outputs and records (`*.bin`) are not read, as
    in `leaked`. A value is looked for as it is and as JSON escapes it (a value with a
    quote, a backslash or a non-ASCII letter is written differently in summary.json).
    A file with a NUL byte is binary, whatever its name: editing it would break it, so
    one that holds a value is deleted (the caller sees it gone), not edited.
    """
    secrets = _secrets(environ)
    changed: dict[Path, tuple[str, ...]] = {}
    for path in files:
        if not secrets or path.suffix == ".bin" or not path.is_file():
            continue
        data = path.read_bytes()
        found = tuple(sorted(n for n, forms in secrets.items() if any(f in data for f in forms)))
        if not found:
            continue
        changed[path] = found
        if b"\0" in data:
            path.unlink()
            continue
        path.write_bytes(_replace(data, {n: secrets[n] for n in found}))
    return changed


def mask_text(text: str, environ: os._Environ | dict[str, str]) -> str:
    """`text` with each value of the engine's secret-looking variables replaced by
    `[NAME removed]`: for what is returned rather than written (an error message)."""
    secrets = _secrets(environ)
    return _replace(text.encode(), secrets).decode("utf-8", errors="replace")


def _replace(data: bytes, secrets: dict[str, tuple[bytes, ...]]) -> bytes:
    for name, forms in secrets.items():
        for form in sorted(forms, key=len, reverse=True):
            data = data.replace(form, f"[{name} removed]".encode())
    return data


def _secrets(environ: os._Environ | dict[str, str]) -> dict[str, tuple[bytes, ...]]:
    """Per secret-looking name, its value as bytes and as JSON writes it (both escaped
    forms: with non-ASCII kept and escaped). Values shorter than 8 characters are not
    searched: too likely to turn up by chance."""
    found = {}
    for name, value in environ.items():
        if SECRET_NAME.search(name) and len(value) >= 8:
            forms = {
                value.encode(),
                json.dumps(value)[1:-1].encode(),
                json.dumps(value, ensure_ascii=False)[1:-1].encode(),
            }
            found[name] = tuple(sorted(forms))
    return found


def _environment(spec: RunSpec, copy_dir: Path, extra: dict[str, str]) -> dict[str, str]:
    """The allow-list from the engine's environment, the copy's HOME and
    TMPDIR, run.json's `env`, then what the engine adds."""
    home = copy_dir.parent / f"home-{copy_dir.name}"
    private_dir(home)
    private_dir(home / "tmp")
    env = {name: value for name, value in os.environ.items() if _allowed(name)}
    env |= {"HOME": str(home), "TMPDIR": str(home / "tmp")}
    return env | dict(spec.env) | extra


def _allowed(name: str) -> bool:
    listed = any(name.startswith(a) if a.endswith("_") else name == a for a in ALLOWED)
    return listed and not SECRET_NAME.search(name)


def _helper(work_dir: Path) -> Path:
    """A directory holding the helper library and nothing else of the engine:
    put on the tested program's PYTHONPATH, it cannot bring the engine's own
    packages (numpy, pydantic) into the program's Python."""
    root = work_dir / "helper"
    target = root / "weaveprof"
    if not target.exists():
        package = Path(weaveprof.__file__).parent
        target.mkdir(parents=True)
        shutil.copy2(package / "__init__.py", target / "__init__.py")
        ignore = shutil.ignore_patterns("__pycache__")
        shutil.copytree(package / "runonce", target / "runonce", ignore=ignore)
    return root


def _group_of(started: Path) -> set[int]:
    """The process group of the tested program, while it runs; empty before or after.
    It may differ from the command's: a lock script's `timeout` gives the program
    a group of its own."""
    try:
        group = os.getpgid(int(started.read_text().split()[0]))
    except (OSError, ValueError, IndexError):
        return set()
    return set() if group == os.getpgrp() else {group}  # never the engine's own


def _stop(process: subprocess.Popen, groups: set[int]) -> None:
    """Ask the command and the program to end, and give both groups time to.
    `wrap` ending is not enough: the program may be in another group and ignore
    SIGTERM. What is still there afterwards, the caller kills."""
    _signal(groups, signal.SIGTERM)
    deadline = time.time() + _GRACE_S
    while time.time() < deadline and (process.poll() is None or any(map(_alive, groups))):
        time.sleep(0.1)


def _signal(groups: set[int], sig: signal.Signals) -> None:
    """Signal the caller's process groups. A group left with only another user's processes
    (a collector raised by sudo, which ends by itself when the program does) answers
    PermissionError: nothing of the caller's is left to signal there."""
    for group in groups:
        try:
            os.killpg(group, sig)
        except (ProcessLookupError, PermissionError):
            pass


def _alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # only another user's processes are left (see `_signal`)
        return False
    return True


def _rejected(what: str, where: str, **measured) -> Rejected:
    problem = Problem(
        check=Check.INPUT,
        what=what,
        measured=measured,
        where=where,
        action=Action.FIX_INPUT,
        who="agent",
    )
    return Rejected([problem], next="Fix the input directory and call again.")
