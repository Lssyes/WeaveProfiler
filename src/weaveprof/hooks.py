"""Access: the hook an agent host runs before a tool call (Spec 6).

Responsible for: refusing tool calls that would change what the engine
relies on: the engine and its configuration, the sealing key, and the source
directory being profiled; leaving a mark on every call, so that `doctor`
can tell whether the hooks are in effect in this session (UI 3.3).
Not responsible for: protecting anything else. The user's own files and
secrets are not the engine's business (Spec 5.3).

Not implemented yet: arrives after the first end-to-end run, together with
how each host invokes it.
"""

from typing import Any

from weaveprof.install import Agent


def decide(agent: Agent, event: dict[str, Any]) -> dict[str, Any]:
    """Allow or refuse one tool call, in the reply format of `agent`'s host."""
    raise NotImplementedError("hooks.decide arrives after the first end-to-end run")
