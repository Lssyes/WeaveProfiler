"""Orchestration: one profile call from input directory to artifact directory (Spec 3).

Responsible for: the order of steps: load the input, plan the injection,
build the original and the instrumented copy, run each the planned number of
times, decode, check, summarise, export; turning the problems any step
raises into feedback.json and the result line; the artifact directory.
Not responsible for: how any step is done. Every step is one call into a
capability module. This is the only module that calls more than one of them.

The command line and the MCP server both end up here: there is one pipeline
and one set of checks (UI 3.6).

Three builds and six runs (UI 1.5), each run wrapped in run.json's `wrap`:

    build  original; instrumented, counting (probes count, write nothing)
    run 1  original, timed: 3 warm-up + 16 timed calls, outputs saved after calls 4, 5
    run 2  counting: 3 calls; the records' headers give each warp's count and the
           launch's size, which fix the capacity of a segment and their number
    build  the same instrumented copy with those constants (final)
    run 3  final, timed, outputs saved after calls 4, 5
    run 4  final, timed
    run 5  original, timed, outputs saved after calls 4, 5
    run 6  final, records kept after call 4

With the collector's trace available (only the trace: hardware counters come
with PR 14), runs 1, 3, 4 and 5 are traced over their timed calls, for the
profiled kernel's own durations (UI 1.7), and run 6 over call 4, for the
kernel's window on each GPU.

Every run's files stay in the working directory (a new one under the system's
temporary directory, the owner's only), never in the artifact directory: the
collector's report can hold other processes' environments. The working
directory is removed at the end, whatever happened. Not done yet, and said in
summary.json: the register-spill flags, the Perfetto file, the seal.
"""

import hashlib
import json
import math
import os
import shutil
import socket
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import weaveprof
from weaveprof import capture, checks, decode, inject, runner
from weaveprof.export import Selection, figure, select
from weaveprof.formats import probe as probe_format
from weaveprof.formats import records
from weaveprof.formats import run as run_format
from weaveprof.formats.feedback import Feedback, Problem, Rejected
from weaveprof.formats.probe import ProbeSpec
from weaveprof.formats.result import ProfileResult
from weaveprof.formats.run import RunSpec
from weaveprof.formats.vocab import Action, Check, ExitCode, HardwareMode
from weaveprof.frontends import get as frontend_of
from weaveprof.frontends.base import RecorderConstants
from weaveprof.model import CaptureData, RunPlan
from weaveprof.platforms import known, vendor_of
from weaveprof.platforms import load as load_platform
from weaveprof.platforms.base import Platform

DEFAULT_RUNS = Path.home() / ".weaveprof" / "runs"
WARMUP, TIMED = 3, 16
SAVED = (4, 5)  # calls after which the outputs are saved (UI 1.6)
COUNT_CALLS = 3
RECORD_CALL = 4
# Segments the counting build maps: 16 bytes each, so 16 MiB. A launch with more
# warps has the ones beyond uncounted; the final build maps one per warp it has.
COUNT_SEGMENTS = 1 << 20
HEADROOM = 1.25  # on the most records a warp wrote in the counting run (UI 1.5)
LOG_LINES = 200  # of each log kept in the artifact directory (UI 4.1)
NOT_DONE = ("register-spill flags", "Perfetto trace", "seal")


def profile(
    source_dir: Path,
    input_dir: Path,
    hardware: HardwareMode,
    out_dir: Path | None,
    known_full_sudo: tuple[bool, str] | None = None,
) -> ProfileResult:
    """Profile the kernel named in `<input_dir>/probe.json` (UI 3.1).

    `known_full_sudo`, for the sudo mode: (whether the caller has full password-free sudo,
    when that was listed), from a `sudo -n -l` already asked on this machine for the same
    approval; then it is not asked again, and the summary says whose answer it reused. Only
    for a person's own driver script: not on the command line or through MCP, never for an
    agent. `when` is an ISO 8601 time with its offset, or `<start>/<end>`, the latest at
    most a day ago (`_reused_when`); otherwise the call fails (code 3).

    `source_dir` is only read and copied. `input_dir` holds what the agent
    wrote and must be outside `source_dir`. `out_dir` defaults to a new
    directory under the default run directory.

    Never raises: the engine's own failures come back as a result with
    code 3 and the message in `error`, so that both the command line and an
    MCP call have something to show (UI 3.2).
    """
    host = socket.gethostname()
    artifacts = work = call = None
    try:
        if known_full_sudo is not None:
            _reused_when(known_full_sudo[1])
        artifacts = _artifact_dir(input_dir, out_dir)
        work = runner.private_dir(Path(tempfile.mkdtemp(prefix="weaveprof-")))
        call = _Call(Path(source_dir), Path(input_dir), hardware, artifacts, work, known_full_sudo)
        code = call.run()
        _keep_secrets_out(artifacts, code)
        return _result(code, host, artifacts, call.failed)
    except Rejected as rejected:
        code = _write_feedback(artifacts, rejected.problems, rejected.next)
        _keep_secrets_out(artifacts, code)
        return _result(code, host, artifacts, ())
    except Exception as error:  # the engine's own: said, never raised (UI 3.2)
        if artifacts is not None:  # a minimal account in the directory too (review 21)
            problem = Problem(
                check=Check.ENVIRONMENT,
                what=f"the tool itself failed: {type(error).__name__}: {error}",
                action=Action.NONE,
                who="user",
            )
            feedback = Feedback(
                code=ExitCode.INTERNAL,
                problems=(problem,),
                next="Tell the user the tool failed; this is not the input's fault.",
            )
            (artifacts / "feedback.json").write_text(
                feedback.model_dump_json(by_alias=True, indent=1, exclude_none=True)
            )
            _keep_secrets_out(artifacts, ExitCode.INTERNAL)
        files = _files(artifacts) if artifacts else {}
        return ProfileResult(
            code=ExitCode.INTERNAL,
            who=None,
            host=host,
            out=str(artifacts) if artifacts else None,
            failed=(),
            flagged=0,
            read=None,
            files=files,
            error=runner.mask_text(f"{type(error).__name__}: {error}", os.environ),
        )
    finally:
        # Kept when a raised collector of this call was still running (review 24 recheck):
        # removing its directory under it would send what it writes elsewhere.
        if work is not None and not (call is not None and call.keep_work):
            shutil.rmtree(work, ignore_errors=True)


def export_trace(out_dir: Path, gpu: int, shown: Selection, path: Path | None) -> Path:
    """Export a Perfetto trace again from the records kept in `out_dir` (UI 4.5)."""
    raise NotImplementedError("pipeline.export_trace is not implemented yet")


def clean() -> int:
    """Delete the default run directory's contents; return the bytes freed (UI 3.6).

    The engine never deletes passed artifacts on its own.
    """
    freed = 0
    if DEFAULT_RUNS.is_dir():
        for entry in DEFAULT_RUNS.iterdir():
            files = [entry] if entry.is_file() else entry.rglob("*")
            freed += sum(p.lstat().st_size for p in files if p.is_file() or p.is_symlink())
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
    return freed


class _Call:
    """One profile call's state while its steps run."""

    def __init__(
        self,
        source: Path,
        inputs: Path,
        hardware: HardwareMode,
        artifacts: Path,
        work: Path,
        known_full_sudo: tuple[bool, str] | None = None,
    ) -> None:
        self.known_full_sudo = known_full_sudo
        self.protected: dict = {}  # fs.protected_*, read once (env.hardware.fs_protected)
        self.source, self.inputs, self.hardware = source, inputs, hardware
        self.artifacts, self.work = artifacts, work
        self.logs = runner.private_dir(artifacts / "logs")
        self.notices: list[str] = []
        self.failed: tuple[Check, ...] = ()
        # Per run, the names whose values the collector's report held, and those whose
        # values were in the run's own files (log, results, outputs).
        self.leaks: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        # Hardware counters with sudo: whether the caller has full password-free sudo (asked
        # once per call, here, and passed to the launcher), and what the launcher found
        # about the raised collector in run 6 (summary.json's env.hardware).
        self.full_sudo = False
        self.collector_facts: dict = {}
        self.hardware_why: str | None = None
        self.hardware_measured: dict = {}  # what a failed run 6 with hardware found
        self.raised_checks: dict = {}  # env.hardware.checks_after_run (review 24)
        self.keep_work = False  # a raised collector outlived its run: its directory is kept

    def run(self) -> ExitCode:
        spec = run_format.load(self.inputs)
        probe = probe_format.load(self.inputs, self.source)
        shutil.copytree(self.inputs, self.artifacts / "input", dirs_exist_ok=True)
        platform = _platform()
        traced, why = capture.available(platform, HardwareMode.OFF)
        if not traced:
            self.notices.append(f"no collector trace ({why}): overhead on the call basis")
        # Hardware counters (PR 14): run 6 only; asked for and not possible: everything
        # else as usual, the call ends with code 2 saying what is missing (UI 3.4).
        hardware_why = None
        if self.hardware != HardwareMode.OFF:
            if self.hardware == HardwareMode.SUDO:
                if capture.sudo_off() is None:
                    if self.known_full_sudo is not None:  # an answer already listed: not asked
                        self.full_sudo, when = self.known_full_sudo
                        said = "full" if self.full_sudo else "not full"
                        self.notices.append(
                            f"sudo -n -l not asked: the result of {when} is reused: {said}"
                        )
                    else:
                        self.full_sudo = capture.full_sudo(platform)  # the call's one listing
                # What needs no sudo first; the protections (with sudo, where they must be)
                # only when nothing else stands in the way (review 24, fifth recheck).
                ok, why_not = capture.sudo_ready(platform, self.full_sudo)
                if ok:
                    self.protected = capture.protected_status(platform, self.full_sudo)
                    ok, why_not = capture.available(
                        platform, self.hardware, self.full_sudo, self.protected
                    )
            else:
                ok, why_not = capture.available(platform, self.hardware, self.full_sudo)
            hardware_why = None if ok else f"not collected: {why_not}"
            if not ok and self.hardware == HardwareMode.SUDO:
                self.collector_facts = {"refused": why_not}
        plan = inject.plan(probe, self.source)
        frontend = frontend_of(plan.frontend)
        orig = runner.make_copy(self.source, self.inputs, self.work, "orig")
        inst = runner.make_copy(self.source, self.inputs, self.work, "inst")
        self._build(orig, spec, "orig", original=True)
        counting = RecorderConstants(True, COUNT_SEGMENTS, probe.launch or 0, 0, 1)
        inject.write(plan, inst, counting)
        self._build(inst, spec, "inst-counting", original=False)

        timed = RunPlan(
            calls=WARMUP + TIMED,
            save_outputs=SAVED,
            mark_calls=(WARMUP + 1, WARMUP + TIMED) if traced else None,
        )
        run1 = self._run(orig, spec, timed, "run1-orig", platform, traced, original=True)
        count_plan = RunPlan(
            calls=COUNT_CALLS,
            record_call=COUNT_CALLS,
            buffer_bytes=records.buffer_bytes(0, COUNT_SEGMENTS),
        )
        run2 = self._run(inst, spec, count_plan, "run2-count", platform, False, original=False)
        final = _final_constants(run2[0], probe, platform)
        inject.write(plan, inst, final)
        (self.artifacts / "injected.diff").write_text(inject.diff(self.source, inst, plan))
        self._build(inst, spec, "inst-final", original=False)

        size = records.buffer_bytes(final.segment_log2, final.n_segments)
        inst_timed = RunPlan(
            calls=WARMUP + TIMED,
            save_outputs=SAVED,
            mark_calls=timed.mark_calls,
            buffer_bytes=size,
        )
        run3 = self._run(inst, spec, inst_timed, "run3-inst", platform, traced, original=False)
        inst_timed = RunPlan(calls=WARMUP + TIMED, mark_calls=timed.mark_calls, buffer_bytes=size)
        run4 = self._run(inst, spec, inst_timed, "run4-inst", platform, traced, original=False)
        run5 = self._run(orig, spec, timed, "run5-orig", platform, traced, original=True)
        record = RunPlan(
            calls=RECORD_CALL,
            record_call=RECORD_CALL,
            mark_calls=(RECORD_CALL, RECORD_CALL) if traced else None,
            buffer_bytes=size,
        )
        mode = self.hardware if hardware_why is None else HardwareMode.OFF
        try:
            run6 = self._run(
                inst, spec, record, "run6-record", platform, traced, original=False, mode=mode
            )
        except Rejected as failed:
            if mode == HardwareMode.OFF:
                raise
            hardware_why = f"not collected: run 6 with the hardware counters failed: {failed}"
            self.hardware_measured = {k: v for p in failed.problems for k, v in p.measured.items()}
            record = RunPlan(
                calls=RECORD_CALL,
                record_call=RECORD_CALL,
                mark_calls=(RECORD_CALL, RECORD_CALL) if traced else None,
                buffer_bytes=size,
            )
            run6 = self._run(
                inst, spec, record, "run6-record-again", platform, traced, original=False
            )

        vendor = vendor_of(platform)
        found = [
            vendor.read_binaries(frontend.find_binaries(copy, _home(copy), probe.kernel))
            for copy in (orig, inst)
        ]
        kernel = checks.compiled_kernel(found[0], found[1], plan, platform)
        extra: list[Problem] = []
        runs = [run1, run3, run4, run5]
        if traced:
            names = (kernel[0].name, kernel[1].name, kernel[1].name, kernel[0].name)
            runs, extra = _with_kernel_times(runs, names, probe)

        timelines = {
            gpu: decode.read_timeline(p.directory / "records.bin", final, plan)
            for gpu, p in run6[0].items()
        }
        hardware_rows = self._hardware(run6, kernel[1].name, timelines, probe, hardware_why)
        missing = [b["why"] for _, b in hardware_rows.values() if b.get("not_collected")]
        if self.hardware != HardwareMode.OFF and missing:
            extra.append(
                Problem(
                    check=Check.ENVIRONMENT,
                    what=f"hardware data was asked for ({self.hardware.value}) and {missing[0]}",
                    measured={"hardware": self.hardware.value} | self.hardware_measured,
                    action=Action.NONE,
                    who="user",
                )
            )
        evidence = checks.Evidence(
            probe=probe,
            plan=plan,
            tolerance=spec.tolerance,
            warmup=WARMUP,
            original=(runs[0][0], runs[3][0]),
            instrumented=(runs[1][0], runs[2][0]),
            records=timelines,
            platform=platform,
            kernel=kernel,
        )
        results = [check(evidence) for check in checks.CHECKS]
        problems = [p for r in results if not r.passed for p in r.problems] + extra
        self.failed = tuple(
            dict.fromkeys([r.check for r in results if not r.passed] + [p.check for p in extra])
        )
        code = _code(problems) if problems else ExitCode.PASS

        ordered = [timelines[g] for g in sorted(timelines, key=int)]
        shown = select(ordered, Selection(None, None))
        try:
            figure.write(
                ordered,
                probe,
                run6[1],
                shown,
                self.artifacts / "overview.png",
                sm_count=platform.compute_units,
                hardware=hardware_rows[min(hardware_rows, key=int)][0],
                hardware_why=hardware_rows[min(hardware_rows, key=int)][1].get("why"),
            )
        except Exception as error:  # the numbers stand without the picture (review 21)
            self.notices.append(f"the figure could not be drawn: {type(error).__name__}: {error}")
        if code == ExitCode.PASS:  # only a passed call keeps the full records (UI 4.1)
            for gpu, p in run6[0].items():
                name = "records.bin" if len(timelines) == 1 else f"records-{gpu}.bin"
                shutil.copy2(p.directory / "records.bin", self.artifacts / name)
        summary = self._summary(
            code,
            probe,
            spec,
            plan,
            platform,
            final,
            kernel,
            evidence,
            results,
            extra,
            timelines,
            run6[1],
            {1: run1, 2: run2, 3: run3, 4: run4, 5: run5, 6: run6},
            shown,
            hardware_rows,
        )
        (self.artifacts / "summary.json").write_text(json.dumps(summary, indent=1))
        if problems:
            nexts = [r.next for r in results if not r.passed and r.next]
            if any(p.check != Check.ENVIRONMENT for p in extra):
                nexts.append(_LAUNCHES_NEXT)
            if any(p.check == Check.ENVIRONMENT for p in extra):
                nexts.append(_HARDWARE_NEXT)
            _write_feedback(self.artifacts, problems, " ".join(dict.fromkeys(nexts)))
        return code

    # -- steps ---------------------------------------------------------------

    def _build(self, copy: Path, spec: RunSpec, name: str, original: bool) -> None:
        log = self.work / f"build-{name}.log"
        status = runner.build(copy, spec, log)
        self._keep(log, f"build-{name}.log")
        if status == 0:
            return
        tail = _tail(log, 30)
        if original:
            missing = status == 127  # the command itself was not found (UI 3.2)
            raise Rejected(
                [
                    Problem(
                        check=Check.BUILD,
                        what=f"the original copy does not build: run.json's build exited {status}",
                        measured={"exit": status, "log_tail": tail},
                        where="run.json:/build",
                        action=Action.NONE if missing else Action.FIX_BUILD,
                        who="user" if missing else "agent",
                    )
                ],
                "Read the end of the build log and fix run.json's build; then call again.",
            )
        raise Rejected(
            [
                Problem(
                    check=Check.BUILD,
                    what=f"the instrumented copy does not build ({name}), the original does",
                    measured={"exit": status, "log_tail": tail},
                    where="injected.diff",
                    action=Action.NONE,
                    who="user",
                )
            ],
            "Tell the user the instrumented copy does not build; injected.diff shows what "
            "the tool inserted.",
        )

    def _run(
        self,
        copy: Path,
        spec: RunSpec,
        plan: RunPlan,
        name: str,
        platform: Platform,
        traced: bool,
        original: bool,
        mode: HardwareMode = HardwareMode.OFF,
    ) -> tuple[dict[str, checks.Process], CaptureData | None]:
        """One run: its processes by GPU label, and the trace of it if it was traced (with
        the hardware counters, in `mode`, when that is not off)."""
        out_dir = self.work / "runs" / name
        if mode != HardwareMode.OFF:  # hardware counters: run 6 only
            prefix = capture.command_prefix(platform, mode, False, out_dir, self.full_sudo)
        elif traced:
            prefix = capture.command_prefix(platform, HardwareMode.OFF, True, out_dir)
        else:
            prefix = []
        raised = mode == HardwareMode.SUDO
        before: dict = {}
        watch = None
        if raised:  # review 24 and its rechecks: watched while it lasts, checked after
            runner.private_dir(self.work / "runs")  # every level up to the work dir: 0700
            before = capture.root_entries(self.work)
            watch = capture.RaisedWatch(platform, self.work, _values).start()
        findings: list[dict] = []
        outcome = None
        try:
            outcome = runner.run(copy, spec, plan, prefix, {}, out_dir)
        except Exception as error:
            if not raised:
                raise
            # Review 24, third recheck: the run itself failing is one more finding; the
            # checks, the removal and turning the sudo mode off still follow.
            findings.append({"what": f"the run itself failed: {type(error).__name__}: {error}"})
        finally:
            running = capture.wait_raised(out_dir) if raised else []
            watch_error = watch.stop() if watch is not None else None
        if running:  # not checked, not removed: the collector could still write
            self.keep_work = True
            what = f"root's processes of this run were still running {capture.WAIT_S} s after "
            what += f"it ended: {running}; its working directory {self.work} is kept as it is"
            raise _raised_failed(name, [{"what": what, "path": str(self.work)}], {})
        if watch_error:
            findings.append({"what": f"the watch while the run lasted failed: {watch_error}"})

        def step(what: str, do):
            """A step after the run; with a raised collector, a failure is a finding."""
            if not raised:
                return do()
            try:
                return do()
            except Exception as error:  # noqa: BLE001 - said, and nothing of the run is used
                findings.append({"what": f"{what} failed: {type(error).__name__}: {error}"})
                return None

        step("keeping the log", lambda: self._keep(out_dir / "run.log", f"{name}.log"))
        report = {}
        if raised:
            report = (
                step(
                    "the checks after the run",
                    lambda: capture.after_raised(platform, out_dir, before, self.work, watch.seen),
                )
                or {}
            )
            findings += report.get("findings", [])
        if outcome is not None and outcome.leaked:  # the report is deleted, the rest may be kept
            step("searching the run's files for values", lambda: self._leaks(name, out_dir))
        facts = out_dir / capture.COLLECTOR_FILE
        if raised and facts.exists():  # found by the launcher in run 6
            self.collector_facts = (
                step("reading collector.json", lambda: json.loads(facts.read_text()))
                or self.collector_facts
            )
        data = None
        if (
            not findings
            and (traced or mode != HardwareMode.OFF)
            and (out_dir / capture.RAW_DIR / capture.LAUNCH_FILE).exists()
        ):
            data = step("reading the collection", lambda: capture.read(platform, out_dir))
        if raised:
            left, kept = step(
                "removing the raw directory",
                lambda: capture.remove_raw(platform, out_dir, self.work),
            ) or ([], [])
            findings += left
            notices = report.get("notices", []) + kept
            for n in notices:
                self.notices.append(f"{name}: {n['what']}")
            unread = outcome.unread if outcome is not None else ()
            self.raised_checks = _checks_after_run(findings, report, kept, unread)
            if findings:
                raise _raised_failed(name, findings, report)
        assert outcome is not None  # a raised run whose runner failed has raised above
        errors = [p["error"] for p in outcome.processes if p.get("error")]
        if outcome.timed_out or outcome.exit_code != 0 or not outcome.processes or errors:
            raise _run_failed(name, outcome, errors, original)
        me = os.getuid()
        other = [p for p in outcome.processes if p.get("uid", me) != me or p.get("euid", me) != me]
        if other:  # the program must run as the caller, never raised with the collector
            p = other[0]
            raise Rejected(
                [
                    Problem(
                        check=Check.ENVIRONMENT,
                        what=f"{name}: the program ran as uid {p.get('uid')}, "
                        f"euid {p.get('euid')}, not as the caller (uid {me}); its results "
                        "are not used",
                        measured={"uid": p.get("uid"), "euid": p.get("euid"), "caller": me},
                        action=Action.NONE,
                        who="user",
                    )
                ],
                "Tell the user the program did not run as the caller; nothing of this run is kept.",
            )
        by_ordinal = sorted(
            outcome.processes, key=lambda p: ((p.get("device") or {}).get("ordinal", 0), p["pid"])
        )
        processes = {
            str(i): checks.Process(out_dir / f"process-{p['pid']}", p)
            for i, p in enumerate(by_ordinal)
        }
        return processes, data

    def _hardware(
        self, run6, mangled: str, timelines, probe: ProbeSpec, why: str | None
    ) -> dict[str, tuple[Any, dict[str, Any]]]:
        """Per GPU label: its hardware samples on its records' axis (or None), and the
        summary's `hardware` part. `not_collected` marks what makes a call that asked
        for hardware end with code 2 (a curve that is collected but cannot be placed,
        beyond the alignment limit, does not)."""
        processes, data = run6
        hw = data.hardware if data is not None else None
        rows: dict[str, tuple[Any, dict[str, Any]]] = {}
        for gpu, timeline in timelines.items():
            if self.hardware == HardwareMode.OFF:
                rows[gpu] = (None, {"available": False, "why": "not asked for (hardware off)"})
                continue
            if why or hw is None:
                why_here = why or "not collected: the collection holds no GPU metrics"
                rows[gpu] = (None, {"available": False, "why": why_here, "not_collected": True})
                continue
            result = processes[gpu].result
            uuid = str((result.get("device") or {}).get("uuid", "")).replace("-", "").lower()
            index = next((i for i, u in hw.uuids.items() if u.endswith(uuid) and uuid), None)
            if index is None and len(hw.samples) == 1:
                index = next(iter(hw.samples))
            if index not in hw.samples:
                found = {"available": False, "why": "not collected: no GPU metrics for this GPU"}
                rows[gpu] = (None, found | {"not_collected": True})
                continue
            windows = capture.profiled_windows(data, mangled, int(result["pid"]))
            launch = probe.launch or 0
            window = windows[launch] if len(windows) > launch else None
            rows[gpu] = decode.align_hardware(timeline, window, hw.samples[index], hw.source)
        return rows

    def _leaks(self, name: str, out_dir: Path) -> None:
        """Which secret-looking values the run's files hold: the collector's raw files (deleted)
        apart from the rest (which may be kept)."""
        raw = set(capture.raw_files(out_dir))
        own = [p for p in out_dir.rglob("*") if p.is_file() and p not in raw]
        self.leaks[name] = (
            runner.leaked(sorted(raw), os.environ),
            runner.leaked(own, os.environ),
        )

    def _keep(self, log: Path, name: str) -> None:
        if log.exists():
            (self.logs / name).write_text("\n".join(_tail(log, LOG_LINES)) + "\n")

    def _summary(
        self,
        code,
        probe,
        spec,
        plan,
        platform,
        final,
        kernel,
        evidence,
        results,
        extra,
        timelines,
        trace,
        runs,
        shown,
        hardware_rows,
    ) -> dict[str, Any]:
        run6_processes = runs[6][0]
        first = timelines[min(timelines, key=int)]
        overhead = next(r for r in results if r.check == Check.OVERHEAD).summary
        call = overhead.get("call_by_gpu") or overhead.get("by_gpu") or {}
        worst_call = max(call.values(), key=lambda r: abs(r["overhead_pct"]), default=None)
        time_part: dict[str, Any] = {"runs_each": 2 * TIMED}
        if worst_call:
            time_part["call_us"] = {
                "orig_median": worst_call["orig_median_us"],
                "inst_median": worst_call["inst_median_us"],
                "orig_drift_pct": worst_call["orig_drift_pct"],
            }
        if overhead.get("basis") == "kernel":
            row = max(overhead["by_gpu"].values(), key=lambda r: abs(r["overhead_pct"]))
            time_part["kernel_us"] = {
                "orig": row["orig_median_us"],
                "inst": row["inst_median_us"],
                "source": trace.source if trace else None,
            }
        time_part["overhead_pct"] = {
            "kernel": overhead.get("overhead_pct") if overhead.get("basis") == "kernel" else None,
            "call": overhead.get("call_overhead_pct"),
            "basis": overhead.get("basis"),
        }
        per_gpu = []
        for gpu in sorted(timelines, key=int):
            aligned, block = hardware_rows[gpu]
            row = {"gpu": int(gpu), **decode.summarize(timelines[gpu], plan, probe, trace, aligned)}
            process = run6_processes.get(gpu)
            row["device"] = process.result.get("device") if process else None
            row["hardware"] = {k: v for k, v in block.items() if k != "not_collected"}
            per_gpu.append(row)
        check_part = {r.check.value: r.summary for r in results}
        for p in (p for p in extra if p.check != Check.ENVIRONMENT):
            check_part.setdefault("launches", {"pass": False, "problems": []})
            check_part["launches"]["problems"].append(p.what)
        cards, by_run, moved = _gpus_used({n: r[0] for n, r in runs.items()})
        if moved:
            self.notices.append(
                "the runs did not all get the same GPUs (the lock in `wrap` chose them): the "
                "overhead and the original's drift compare different physical GPUs; "
                "env.gpus_by_run lists the GPUs of each run, in the order of their GPU labels"
            )
        self.notices += _leak_notices(self.leaks)
        return {
            "schema": 1,
            "code": int(code),
            "kernel": {
                "name": probe.kernel,
                "compiled": kernel[1].name,
                "launch": probe.launch or 0,
                "grid": list(first.grid),
                "block": list(first.block),
                "ctas_started": int(len(set(first.warps["cta"].tolist())))
                if len(first.warps)
                else 0,
                "warps_per_cta": final.warps_per_cta,
                "segment_records": 1 << final.segment_log2,
            },
            "env": {
                "device": platform.name,
                "sm_count": platform.compute_units,
                "gpus_used": cards,
                "gpus_by_run": by_run,
                "weaveprof": getattr(weaveprof, "__version__", None),
                # The mode, and for a raised collector which file and what of its way root
                # does not own (user's decision 29: said, not hidden).
                "hardware": {"mode": self.hardware.value}
                | self.collector_facts
                | ({"fs_protected": self.protected} if self.protected else {})
                | ({"full_sudo_from": self.known_full_sudo[1]} if self.known_full_sudo else {})
                | ({"checks_after_run": self.raised_checks} if self.raised_checks else {}),
                "collector": trace.source if trace else None,
                "wrap": list(spec.wrap),
            },
            "time": time_part,
            "per_gpu": per_gpu,
            "checks": check_part,
            "flags": [],
            "not_done": list(NOT_DONE),
            "notices": self.notices,
            "inputs": {
                "probe_sha256": _sha256(self.inputs / probe_format.FILE_NAME),
                "run_sha256": _sha256(self.inputs / run_format.FILE_NAME),
                "sources": dict(probe.sources),
            },
            "shown_in_figure": {"sm": list(shown.sms or ()), "cta": list(shown.ctas or ())},
            "files": {"host": socket.gethostname(), "dir": str(self.artifacts)},
        }


def _gpus_used(
    runs: dict[int, dict[str, checks.Process]],
) -> tuple[list[dict], dict[str, list[str | None]], bool]:
    """Each physical GPU any run used, once (UUID, PCI bus; no ordinal: that is the
    run's own numbering); per run, its GPUs' buses in the order of the GPU labels; and
    whether the runs did not all get the same GPUs. A lock in `wrap` may give each run
    other GPUs: labels go by the order a run saw its GPUs in (review 21)."""
    cards: dict[str, dict[str, Any]] = {}
    by_run: dict[str, list[str | None]] = {}
    sets = set()
    for number, processes in sorted(runs.items()):
        mine = []
        for label in sorted(processes, key=int):
            device = processes[label].result.get("device") or {}
            key = str(device.get("uuid") or device.get("pci_bus") or f"label {label}")
            cards.setdefault(key, {"uuid": device.get("uuid"), "pci_bus": device.get("pci_bus")})
            mine.append(device.get("pci_bus") or device.get("uuid"))
        by_run[str(number)] = mine
        sets.add(tuple(mine))
    return sorted(cards.values(), key=lambda c: str(c["pci_bus"])), by_run, len(sets) > 1


def _leak_notices(leaks: dict[str, tuple[tuple[str, ...], tuple[str, ...]]]) -> list[str]:
    """One sentence per source, names only (appendix 52). The collector's report is
    deleted with the working directory; what of a run's own files is kept in the
    artifacts is masked and reported in feedback.json (`_keep_secrets_out`)."""
    found = []
    report = {run: names for run, (names, _) in leaks.items() if names}
    if report:
        names = sorted({n for ns in report.values() for n in ns})
        found.append(
            f"the collector's report of {', '.join(report)} held the values of {names}: it "
            "records the environments of the same user's other processes on this machine "
            "(appendix 52); the reports are deleted and nothing of them is kept. Not finding a "
            "name does not mean a report held no secret: only the tool's own values are known"
        )
    own = {run: names for run, (_, names) in leaks.items() if names}
    if own:
        names = sorted({n for ns in own.values() for n in ns})
        found.append(
            f"the values of {names} turned up in what the program or wrap wrote itself in "
            f"{', '.join(own)} (log, results): those files stay in the working directory, "
            "which is deleted; copies kept here are masked (feedback.json)"
        )
    return found


def _keep_secrets_out(artifacts: Path, code: ExitCode) -> None:
    """No secret value stays in the artifact directory (review 21; initial intent 25).
    Every file kept there is searched for the values of the tool's secret-like variables;
    a value is replaced by its name in brackets (a binary file is deleted). Said, never
    a verdict: the code stays what the measurement earned (review 21 recheck; appendix
    58 item 9), and a reminder goes into summary.json's notices and feedback.json
    (written for this even when the call passed), `who: user`, names and files only:
    what printed the values is the program or `wrap`, and the user decides about it."""
    changed = runner.mask(sorted(p for p in artifacts.rglob("*") if p.is_file()), os.environ)
    if not changed:
        return
    names = sorted({n for ns in changed.values() for n in ns})
    files = sorted(str(p.relative_to(artifacts)) for p in changed)
    removed = sorted(str(p.relative_to(artifacts)) for p in changed if not p.exists())
    what = (
        f"values of the tool's secret-like variables {names} turned up in what this call keeps "
        f"({', '.join(files)}): replaced by the names"
        + (f"; {', '.join(removed)} not kept (binary)" if removed else "")
        + ". The measurement is not affected"
    )
    problem = Problem(
        check=Check.ENVIRONMENT,
        what=what,
        measured={"names": names, "files": files, "removed": removed},
        action=Action.NONE,
        who="user",
    )
    feedback_file = artifacts / "feedback.json"
    problems: list[Problem] = [problem]
    then = (
        "Tell the user that the program (or wrap) printed the values of these variables; the "
        "copies kept here have them replaced. Nothing else needs to change for the measurement."
    )
    if feedback_file.exists():
        earlier = Feedback.model_validate_json(feedback_file.read_text())
        problems = [*earlier.problems, problem]
        then = f"{earlier.next} {then}"
    feedback = Feedback(code=code, problems=tuple(problems), next=then)
    feedback_file.write_text(feedback.model_dump_json(by_alias=True, indent=1, exclude_none=True))
    summary_file = artifacts / "summary.json"
    if summary_file.exists():
        summary = json.loads(summary_file.read_text())
        summary.setdefault("notices", []).append(what)
        summary_file.write_text(json.dumps(summary, indent=1))


_HARDWARE_NEXT = (
    "Hardware data was asked for and not collected: everything else is in the artifacts. "
    "Tell the user what is missing (see the problem); do not change the input for it."
)
_LAUNCHES_NEXT = (
    "The profiled kernel's launches in the trace do not fit the traced calls; read the "
    "problems: fix probe.json's launch if asked, otherwise tell the user."
)


def _final_constants(
    counted: dict[str, checks.Process], probe: ProbeSpec, platform: Platform
) -> RecorderConstants:
    """The final build's constants from the counting run (UI 1.5): one segment per
    warp of the launch, each holding the most a warp wrote plus a quarter."""
    most, segments, warps_per_cta, per_call = 0, 0, 0, 0
    for p in counted.values():
        buffer = records.split((p.directory / "records.bin").read_bytes(), 0, COUNT_SEGMENTS)
        if not any(buffer.grid):
            continue
        threads = math.prod(buffer.block)
        warps = math.ceil(threads / platform.warp_size)
        warps_per_cta = max(warps_per_cta, warps)
        segments = max(segments, math.prod(buffer.grid) * warps)
        most = max(most, int(buffer.count.max()))
        per_call = max(per_call, int(buffer.launches.max()))
    if not segments:
        raise Rejected(
            [
                Problem(
                    check=Check.RECORDS,
                    what="in the counting run no warp of the profiled launch opened its records",
                    measured={"processes": len(counted)},
                    where="probe.json:/kernel",
                    action=Action.NONE,
                    who="agent",
                )
            ],
            "Check that `call` launches the kernel probe.json names (and `entry`, if "
            "written, is in it), then call again.",
        )
    _, launch_problems = checks.launches_per_call({0: per_call}, 1, probe.launch)
    inputs = [p for p in launch_problems if p.check == Check.INPUT]
    if inputs:
        raise Rejected(inputs, "Write probe.json's launch, then call again.")
    need = math.ceil(most * HEADROOM) + 1
    log2 = max(3, math.ceil(math.log2(need)))
    return RecorderConstants(False, segments, probe.launch or 0, log2, warps_per_cta)


def _with_kernel_times(runs, names, probe: ProbeSpec):
    """Each process with its profiled kernel's durations from the run's trace; the
    problems when the launches do not fit the traced calls (then no durations)."""
    out, problems = [], []
    for (processes, data), name in zip(runs, names, strict=True):
        if data is None:
            out.append((processes, data))
            continue
        pids = {int(p.result["pid"]): gpu for gpu, p in processes.items()}
        durations = capture.profiled_launches(data, name, list(pids))
        _, found = checks.launches_per_call(
            {pid: len(d) for pid, d in durations.items()}, TIMED, probe.launch
        )
        problems += found
        if found:
            out.append((processes, data))
            continue
        launch = probe.launch or 0
        per_call = {pid: len(d) // TIMED for pid, d in durations.items()}
        timed = {
            gpu: _replace(processes[gpu], durations[pid][launch :: per_call[pid]])
            for pid, gpu in pids.items()
        }
        out.append((timed, data))
    unique = list({(p.what, json.dumps(p.measured, sort_keys=True)): p for p in problems}.values())
    return out, unique


def _replace(process: checks.Process, kernel_ns) -> checks.Process:
    return checks.Process(process.directory, process.result, kernel_ns)


REUSED_MAX_S = 24 * 3600  # how old a reused `sudo -n -l` answer may be


def _reused_when(when: str) -> None:
    """`known_full_sudo`'s time: one ISO 8601 time with its offset, or `<start>/<end>`; the
    latest no more than a day ago, and not in the future. Raises ValueError otherwise."""
    parts = [p.strip() for p in when.split("/")]
    if len(parts) > 2:
        raise ValueError(f"known_full_sudo: {when!r} is not a time or a <start>/<end> range")
    try:
        times = [datetime.fromisoformat(p) for p in parts]
    except ValueError as error:
        raise ValueError(f"known_full_sudo: {when!r} is not an ISO 8601 time: {error}") from None
    if any(t.tzinfo is None for t in times) or (len(times) == 2 and times[0] > times[1]):
        raise ValueError(f"known_full_sudo: {when!r} needs offsets, and start before end")
    age = time.time() - times[-1].timestamp()
    if age > REUSED_MAX_S or age < -300:
        raise ValueError(
            f"known_full_sudo: {when!r} is {age / 3600:.1f} h ago: a reused sudo -n -l answer "
            "must be from the last day (ask again instead)"
        )


def _values(path: Path) -> tuple[tuple[str, ...], int]:
    """For the watch of a raised run: which secret-looking values a file outside the run's
    directory holds (names), and how many values were known to look for (0: not checkable)."""
    unread: list[Path] = []
    names = runner.leaked([path], os.environ, unread)
    if unread:
        raise PermissionError(f"{path} cannot be read")
    return names, runner.secret_count(os.environ)


def _checks_after_run(findings, report, kept, unread) -> dict:
    """env.hardware.checks_after_run: whether a raised run passed its checks, what the watch
    saw of the collector's accepted transient files, how many values the search knew, and
    whether the directories made beforehand were used as they were."""
    transient = [
        {
            k: t.get(k)
            for k in ("path", "uid", "mode", "first_seen_s", "values_held", "values_checked")
        }
        for t in report.get("transient", [])
    ]
    counts = {t.get("values_checked") for t in report.get("transient", [])} - {None}
    checked = max(counts) if counts else None
    found = {
        "passed": not findings,
        "findings": [f["what"] for f in findings],
        "transient_seen": transient,
        "values_checked": checked,
        "precreated_kept": not report.get("precreated_not_kept"),
        "precreated_not_kept": report.get("precreated_not_kept", []),
        "left_for_root": [n["what"] for n in kept],
        "other_root_entries": [n["what"] for n in report.get("notices", [])],
        "sudo_said": report.get("sudo", []),
        "files_not_searched": list(unread),
    }
    if checked == 0:
        found["values_note"] = "no secret-looking values were known to look for: not checkable"
    return found


def _raised_failed(name: str, findings: Sequence[dict], report: dict) -> Rejected:
    """A raised run that failed its checks (review 24): the sudo mode is turned off here, and
    the problem says what was found, where, who may read it, what root must remove, what
    sudo itself said, and how to turn the mode back on. code 2, who: user (run 6 is then
    done again, trace only)."""
    try:
        mark: str | None = str(capture.turn_sudo_off(findings))
        off = f"The sudo mode is now off on this machine; delete {mark} to turn it back on"
    except OSError as error:
        mark = None
        off = f"The mark that turns the sudo mode off could NOT be written ({error}): it is not off"
    remove = [f["path"] for f in findings if f.get("root_must_remove")]
    what = f"{name}: the raised collector's checks failed: " + "; ".join(
        f["what"] + (f" (mode {f['mode']}, readable by {f['readable_by']})" if "mode" in f else "")
        for f in findings
    )
    if remove:
        what += f". Someone with root must remove {remove}"
    if report.get("sudo"):
        what += f". sudo said: {report['sudo']}"
    what += f". {off}"
    problem = Problem(
        check=Check.ENVIRONMENT,
        what=what,
        measured={
            "raised_run": list(findings),
            "sudo_off_mark": mark,
            "sudo_said": report.get("sudo", []),
        },
        action=Action.NONE,
        who="user",
    )
    return Rejected([problem], "Tell the user what root must remove; nothing of this run is used.")


def _run_failed(name: str, outcome, errors: Sequence[str], original: bool) -> Rejected:
    if outcome.timed_out:
        what = f"{name} ran longer than run.json's timeout_s and was stopped"
    elif not outcome.started:
        what = f"{name}: the program never started (`wrap` ended first, exit {outcome.exit_code})"
    elif errors:
        what = f"{name}: the program reported an error: {errors[0][-300:]}"
    elif not outcome.processes:
        what = f"{name}: no process called wp.run (exit {outcome.exit_code})"
    else:
        what = f"{name} exited {outcome.exit_code}"
    problem = Problem(
        check=Check.BUILD,
        what=what,
        measured={"exit": outcome.exit_code, "log_tail": _tail(outcome.log, 30)},
        where="run.json:/run" if original else None,
        action=Action.FIX_RUN if original else Action.NONE,
        who="agent" if original else "user",
    )
    then = (
        "Read the end of the run log; fix run.json or run_once.py, then call again."
        if original
        else "Tell the user the instrumented build fails to run while the original runs."
    )
    return Rejected([problem], then)


def _stop(check: Check, what: str) -> Rejected:
    problem = Problem(check=check, what=what, action=Action.NONE, who="user")
    return Rejected([problem], "Tell the user; changing the input will not help.")


def _code(problems: Sequence[Problem]) -> ExitCode:
    """1 when every problem is the agent's to fix, otherwise 2 (UI 3.2)."""
    return ExitCode.AGENT_CAN_FIX if all(p.who == "agent" for p in problems) else ExitCode.STOP


def _write_feedback(artifacts: Path | None, problems, next_: str) -> ExitCode:
    code = _code(problems)
    if artifacts is not None:
        feedback = Feedback(code=code, problems=tuple(problems), next=next_ or "Read the problems.")
        (artifacts / "feedback.json").write_text(
            feedback.model_dump_json(by_alias=True, indent=1, exclude_none=True)
        )
    return code


def _result(code: ExitCode, host: str, artifacts: Path, failed: Sequence[Check]) -> ProfileResult:
    feedback = (artifacts / "feedback.json").exists()
    who = None
    if code != ExitCode.PASS:
        who = "agent" if code == ExitCode.AGENT_CAN_FIX else "user"
    return ProfileResult(
        code=code,
        who=who,
        host=host,
        out=str(artifacts),
        failed=tuple(failed),
        flagged=0,
        read="feedback.json" if feedback and code != ExitCode.PASS else "summary.json",
        files=_files(artifacts),
    )


def _artifact_dir(input_dir: Path, out_dir: Path | None) -> Path:
    """`out_dir`, or a new one under the default run directory named after the kernel."""
    named = _name_of(input_dir)
    if out_dir is not None:
        out = Path(out_dir)
        if not out.exists():
            return runner.private_dir(out)
        if not any(out.iterdir()):  # the caller's: used as it is, its permissions kept
            return out
        return runner.private_dir(out / named)  # not empty: a new directory inside it
    return runner.private_dir(DEFAULT_RUNS / named)


def _name_of(input_dir: Path) -> str:
    """`<kernel>-<MMDD-HHMM>-<4 hex>`, the kernel as probe.json names it if it can be read."""
    try:
        kernel = str(json.loads((Path(input_dir) / probe_format.FILE_NAME).read_text())["kernel"])
    except (OSError, ValueError, KeyError, TypeError):
        kernel = "profile"
    kernel = "".join(c for c in kernel if c.isalnum() or c == "_")[:40] or "profile"
    stamp = datetime.now().strftime("%m%d-%H%M")
    suffix = hashlib.sha256(f"{time.time_ns()}{os.getpid()}".encode()).hexdigest()[:4]
    return f"{kernel}-{stamp}-{suffix}"


def _platform() -> Platform:
    """The one device description there is. Telling devices apart is doctor's, not done
    yet: with several descriptions the call stops."""
    names = known()
    if len(names) != 1:
        raise _stop(
            Check.ENVIRONMENT,
            f"device descriptions {list(names)}: telling which one this machine has is not "
            "implemented yet",
        )
    return load_platform(names[0])


def _home(copy: Path) -> Path:
    return copy.parent / f"home-{copy.name}"


def _files(artifacts: Path) -> dict[str, int]:
    return {
        str(p.relative_to(artifacts)): p.stat().st_size
        for p in sorted(artifacts.rglob("*"))
        if p.is_file()
    }


def _tail(log: Path, lines: int) -> list[str]:
    if not log.exists():
        return []
    with log.open("rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 256 * 1024))
        text = f.read().decode("utf-8", errors="replace")
    return text.splitlines()[-lines:]


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
