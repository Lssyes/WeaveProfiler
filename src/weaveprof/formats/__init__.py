"""File formats: every JSON file the engine reads or writes.

Responsible for: shapes, validation, reading and writing.
Not responsible for: whether the values match the kernel source (inject) or
any measurement.

    vocab     closed vocabularies shared by the files below
    probe     probe.json    written by the agent: where to probe (UI 2)
    run       run.json      written by the agent: how to build and run (UI 1.4)
    feedback  feedback.json written by the engine: what went wrong (UI 4.3)
    result    the one-line result of a profile call (UI 3.2)
    summary   summary.json  written by the engine: the numbers (UI 4.2)

The binary layout of probe records joins this package with the recorder.
"""
