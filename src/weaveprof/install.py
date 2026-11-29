"""Access: register the engine with an agent host (Spec 4.1 item 11, UI 7).

Responsible for: registering the skill, the MCP server (by absolute path)
and the hooks in the configuration of one agent host, at user level; at
system level only when an administrator runs it that way.
Not responsible for: installing the engine itself (that is `uv tool
install`), elevating privileges, or touching shell start-up files.

One adapter per host; adding a host is adding an adapter here and in hooks
(Spec 9).

Not implemented yet: arrives after the first end-to-end run.
"""

from enum import Enum


class Agent(str, Enum):
    CLAUDE_CODE = "claude-code"
    QWEN = "qwen"
    ANTIGRAVITY = "antigravity"


def install(agent: Agent, system: bool) -> None:
    """Register skill, MCP server and hooks for `agent`."""
    raise NotImplementedError("install.install arrives after the first end-to-end run")
