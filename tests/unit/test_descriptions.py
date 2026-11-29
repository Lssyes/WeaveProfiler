"""Device descriptions and the choice of frontend."""

import re

import pytest

from weaveprof import frontends, platforms
from weaveprof.formats import probe
from weaveprof.formats.feedback import Rejected


def test_h20_description_loads():
    h20 = platforms.load("h20")
    assert (h20.name, h20.arch, h20.sm_count, h20.warp_size) == ("H20", "sm_90a", 78, 32)
    for pattern in (*h20.main_instructions, h20.stack_read, h20.stack_write):
        re.compile(pattern)


def test_device_names_its_vendor():
    assert platforms.vendor_of(platforms.load("h20")).name == "nvidia"


def test_examples_use_the_cuda_cpp_frontend(example_dir):
    spec = probe.load(example_dir)
    frontend = frontends.for_sources(spec.sources)
    assert frontend.name == "cuda_cpp"
    assert frontends.get("cuda_cpp") is frontend


def test_unsupported_language_is_for_the_user_to_decide():
    with pytest.raises(Rejected) as rejected:
        frontends.for_sources(["kernel.cu", "kernel.py"])
    (problem,) = rejected.value.problems
    assert problem.who == "user"
    assert problem.measured["suffixes"] == [".cu", ".py"]
