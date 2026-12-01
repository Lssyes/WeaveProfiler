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
# Names of variables whose values must not turn up in anything a run leaves.
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE", re.IGNORECASE)
# Between `wrap` and the program: note when the program really starts, and its process.
_STARTER = 'echo "$$" > "$0"; exec "$@"'
_SCAN_LIMIT = 64 << 20  # bytes; larger files (saved outputs, records) are not searched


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
    work_dir.mkdir(parents=True, exist_ok=True)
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


def build(copy_dir: Path, spec: RunSpec, log: Path) -> int:
    """Run the `build` commands in order; return the first non-zero exit status, else 0.

    Each is one shell command line, run with bash at the root of the copy,
    outside `wrap`, with the same environment the tested program gets.
    """
    env = _environment(spec, copy_dir, {})
    shell = shutil.which("bash") or "/bin/sh"
    with log.open("a") as out:
        for command in spec.build:
            out.write(f"$ {command}\n")
            out.flush()
            done = subprocess.run(
                [shell, "-c", command], cwd=copy_dir, env=env, stdout=out, stderr=subprocess.STDOUT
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
    command on this machine.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = copy_dir.parent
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
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while process.poll() is None:
            if started.exists() and time.time() - started.stat().st_mtime > spec.timeout_s:
                timed_out = True
                _stop(process, started)
                break
            time.sleep(0.2)
        exit_code = process.wait()
    ended = time.time()
    start = started.stat().st_mtime if started.exists() else None
    results = sorted(out_dir.glob("process-*/result.json"))
    files = [p for p in out_dir.rglob("*") if p.is_file()]
    return RunOutcome(
        exit_code=None if timed_out else exit_code,
        started=start is not None,
        timed_out=timed_out,
        queued_s=round((start or ended) - began, 3),
        ran_s=round(ended - start, 3) if start else 0.0,
        processes=tuple(json.loads(path.read_text()) for path in results),
        log=log,
        leaked=leaked(files, os.environ),
    )


def clean(work_dir: Path) -> None:
    """Remove a working directory `make_copy` made, and nothing else."""
    if not (work_dir / MARK).is_file():
        raise ValueError(f"{work_dir} is not a working directory of the engine; not removed")
    shutil.rmtree(work_dir)


def leaked(files: list[Path], environ: os._Environ | dict[str, str]) -> tuple[str, ...]:
    """Names (never values) of the engine's secret-looking environment
    variables whose values turn up in any of these files."""
    secrets = {
        name: value.encode()
        for name, value in environ.items()
        if SECRET_NAME.search(name) and len(value) >= 8
    }
    found = set()
    for path in files:
        if not secrets or path.stat().st_size > _SCAN_LIMIT:
            continue
        data = path.read_bytes()
        found |= {name for name, value in secrets.items() if value in data}
    return tuple(sorted(found))


def _environment(spec: RunSpec, copy_dir: Path, extra: dict[str, str]) -> dict[str, str]:
    """The allow-list from the engine's environment, the copy's HOME and
    TMPDIR, run.json's `env`, then what the engine adds."""
    home = copy_dir.parent / f"home-{copy_dir.name}"
    (home / "tmp").mkdir(parents=True, exist_ok=True)
    env = {name: value for name, value in os.environ.items() if _allowed(name)}
    env |= {"HOME": str(home), "TMPDIR": str(home / "tmp")}
    return env | dict(spec.env) | extra


def _allowed(name: str) -> bool:
    return any(name.startswith(a) if a.endswith("_") else name == a for a in ALLOWED)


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


def _stop(process: subprocess.Popen, started: Path) -> None:
    """Stop the command and the tested program with everything it started.
    They may be in different process groups: a lock script's `timeout` puts
    the program in a group of its own."""
    groups = {process.pid}
    try:
        groups.add(os.getpgid(int(started.read_text().split()[0])))
    except (OSError, ValueError, IndexError):
        pass
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for group in groups:
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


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
