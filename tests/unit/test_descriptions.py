"""Device descriptions and the choice of frontend."""

import json

import pytest

from weaveprof import frontends, platforms
from weaveprof.formats.feedback import Rejected


def test_h20_description_loads_and_names_its_vendor():
    h20 = platforms.load("h20")
    assert (h20.name, h20.vendor) == ("H20", "nvidia")
    assert platforms.vendor_of(h20).name == "nvidia"


def test_unknown_device_and_vendor_say_what_is_wrong():
    with pytest.raises(ValueError, match="no device description named 'b300'"):
        platforms.load("b300")
    orphan = platforms.load("h20").model_copy(update={"name": "X1", "vendor": "acme"})
    with pytest.raises(ValueError, match="names vendor 'acme'; known: \\['nvidia'\\]"):
        platforms.vendor_of(orphan)


def test_examples_use_the_cuda_cpp_frontend(example_dir):
    sources = json.loads((example_dir / "probe.json").read_text())["sources"]
    frontend = frontends.for_sources(sources)
    assert frontend.name == "cuda_cpp"
    assert frontends.get("cuda_cpp") is frontend


def test_headers_of_every_usual_spelling_are_c_or_cpp():
    names = ["k.cu", "a.cuh", "b.inl", "c.hxx", "d.cxx", "e.c", "f.ipp", "g.hh", "h.tpp"]
    assert frontends.for_sources(names).name == "cuda_cpp"


def test_unsupported_language_is_for_the_user_to_decide():
    with pytest.raises(Rejected) as rejected:
        frontends.for_sources(["kernel.cu", "kernel.py"])
    (problem,) = rejected.value.problems
    assert problem.who == "user" and rejected.value.next.startswith("Ask the user")
    assert problem.measured["suffixes"] == [".cu", ".py"]
