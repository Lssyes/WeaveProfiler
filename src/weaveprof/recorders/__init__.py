"""Recorders: the code that runs inside the kernel, one per frontend (Spec 4.1 item 2).

Responsible for: writing one record per probe with one clock read and one
store; keeping all mutable state in a single register; knowing where the
record buffer is, so that no function signature of the kernel changes.
Not responsible for: the host side: creating the buffer, saving records
(runonce); deciding where probes go (frontends).

Nothing here yet: the CUDA C++ recorder header arrives in rw/04-recorder.
"""
