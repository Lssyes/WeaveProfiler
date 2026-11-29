"""Access: the MCP server an agent on the GPU machine talks to (Spec 5.1, UI 3.1).

Responsible for: exposing four tools (`profile`, `doctor`, `verify` and
`export_trace`) and passing their arguments to the same functions the
command line calls.
Not responsible for: any logic of its own.

Not implemented yet: arrives after the first end-to-end run.
"""


def serve() -> None:
    """Serve MCP on standard input and output until the host closes it."""
    raise NotImplementedError("mcp_server.serve arrives after the first end-to-end run")
