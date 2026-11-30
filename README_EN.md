# WeaveProfiler

[中文](README.md)

See how time is spent **inside** a GPU kernel: what each warp is doing and when, how long it waits, how many asynchronous loads are in flight, and what the hardware utilisation is at the same moment. Give it the kernel's source and a command that runs it; it gives back a checked timeline figure, a numeric summary, and a file to explore in Perfetto.

It is a tool for coding agents: you hand the kernel-optimisation task to your agent, the agent calls the tool and brings you the figure and its conclusions.

> **Status: rewrite in progress.** This branch holds the skeleton only: the directory structure, the interface of every module, and the definitions and validation of the four file formats. The `weaveprof` commands do not work yet and say "not implemented yet" when run.

## Scope (first version)

| | |
|---|---|
| Device | NVIDIA H20 |
| Kernel language | CUDA C++ |
| Scale | one machine, one or several GPUs (one process per GPU) |
| Agents | Claude Code, Qwen Code, Antigravity |

## Install

Requires [uv](https://docs.astral.sh/uv/).

```
uv tool install <this repository's URL>
<absolute path printed by the first command>/weaveprof install --agent claude-code|qwen|antigravity
```

The first command installs the engine into an environment of its own and leaves other Python environments alone. The second registers the instructions, the tools and the protection rules with your agent.

## Use

Once installed, ask your agent to use it. For example: "Use WeaveProfiler to show where this kernel spends its time."

The agent reads the source, writes the input files, calls the tool, checks the result, and hands you the figure. Where a decision is yours (for example whether you agree to running the collector with sudo to get hardware counters), it stops and asks.

## Development and troubleshooting

```
uv sync            # create the environment and install dependencies
uv run pytest      # run the tests (no GPU needed)
uv run ruff check  # lint
```

The `weaveprof` command is the engine's internal entry point; agents do not normally call it directly:

| Command | What it does |
|---|---|
| `weaveprof profile <source dir> <input dir> --hardware off\|direct\|sudo [--out <dir>]` | profile once; the last line of standard output is the JSON result |
| `weaveprof doctor` | report facts about this machine |
| `weaveprof verify <artifact dir>` | verify a seal |
| `weaveprof trace <artifact dir> --sm 3,17` | export a Perfetto file again from the records that were kept |
| `weaveprof clean` | empty the default run directory |
| `weaveprof mcp`, `weaveprof install` | called by the agent host and by installation |

For how the code is layered, see the top of `src/weaveprof/__init__.py`; every module starts by saying what it is and is not responsible for.

The design documents are under `docs/` (in Chinese): `spec.md` is the design spec, `ui.md` defines the interfaces (the three input files, the `profile` call, the artifact directory, the feedback). "Spec N" and "UI N" in the code mean section N of these two files.

## License

[Apache License 2.0](LICENSE).
