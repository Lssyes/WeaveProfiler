"""Closed vocabularies used across the file formats.

Responsible for: the allowed values of `code`, `who`, `check`, `action` and
`hardware`. A value that is not listed here cannot appear in any file.
Not responsible for: deciding which value applies in a given situation.
"""

from enum import Enum, IntEnum
from typing import Literal


class ExitCode(IntEnum):
    """Outcome of one profile call; also the process exit status (UI 3.2)."""

    PASS = 0  # every check passed
    FIX_INPUT = 1  # the agent can fix this by changing its input files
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
    BUILD = "build"
    ENVIRONMENT = "environment"
    OUTPUT = "output"
    RECORDS = "records"
    OVERHEAD = "overhead"
    STRUCTURE = "structure"
    OCCUPANCY = "occupancy"


class Action(str, Enum):
    """What the engine suggests doing about a problem (UI 4.3)."""

    FIX_INPUT = "fix_input"  # the file itself is malformed
    WIDEN = "widen"
    REMOVE = "remove"
    MOVE = "move"
    SET_ROLE = "set_role"
    ADD_SOURCE = "add_source"
    MAKE_CALL_REPEATABLE = "make_call_repeatable"
    LAUNCH_INSIDE_CALL = "launch_inside_call"
    FIX_BUILD = "fix_build"
    FIX_RUN = "fix_run"
    SET_GPU = "set_gpu"
    DECLARE_TOLERANCE = "declare_tolerance"
    NONE = "none"
