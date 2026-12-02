"""Closed vocabularies used across the file formats.

Responsible for: the allowed values of `code`, `who`, `check`, `action` and
`hardware`. A value that is not listed here cannot appear in any file.
Not responsible for: deciding which value applies in a given situation.

A word is listed here by the change that first produces it (UI 4.3 has the
whole list the engine will end up with).
"""

from enum import Enum, IntEnum
from typing import Literal


class ExitCode(IntEnum):
    """Outcome of one profile call; also the process exit status (UI 3.2)."""

    PASS = 0  # every check passed
    AGENT_CAN_FIX = 1  # the agent can fix this by changing its input files
    STOP = 2  # changing the input will not help; stop
    INTERNAL = 3  # the engine itself failed


# Whose move it is after a failed call (UI 3.2).
Who = Literal["agent", "user"]


class HardwareMode(str, Enum):
    """How hardware counters are collected; chosen by the caller (Spec 4.3, UI 3.4)."""

    OFF = "off"  # software timeline only
    DIRECT = "direct"  # collect without elevated privileges
    SUDO = "sudo"  # elevate the collector only, never the program under test


class Check(str, Enum):
    """What a problem is about: a blocking check (Spec 4.4) or an earlier step."""

    INPUT = "input"
    BUILD = "build"  # run.json's build, or the program, did not run through (UI 4.3)
    ENVIRONMENT = "environment"  # the machine cannot do what was asked
    OUTPUT = "output"
    RECORDS = "records"
    OVERHEAD = "overhead"
    STRUCTURE = "structure"
    OCCUPANCY = "occupancy"


class Action(str, Enum):
    """What the engine suggests doing about a problem (UI 4.3)."""

    FIX_INPUT = "fix_input"  # the file itself is malformed
    MOVE = "move"  # the declared lines are not a place a probe can go
    SET_ROLE = "set_role"
    ADD_SOURCE = "add_source"
    WIDEN = "widen"  # record less often: put the probe around a loop instead of inside it
    REMOVE = "remove"
    MAKE_CALL_REPEATABLE = "make_call_repeatable"  # `call` changes what it reads (UI 1.6)
    DECLARE_TOLERANCE = "declare_tolerance"  # a human decides how much difference is allowed
    FIX_BUILD = "fix_build"  # the original does not build: run.json's `build`
    FIX_RUN = "fix_run"  # the original does not run: run.json's `run` or run_once.py
    NONE = "none"
