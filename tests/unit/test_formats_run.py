"""run.json: the three examples load, defaults are as documented, bad files are rejected."""

import pytest

from tests.conftest import DATA
from weaveprof.formats import run
from weaveprof.formats.feedback import Rejected


def test_examples_load(example_dir):
    spec = run.load(example_dir)
    assert spec.build


def test_defaults(write_input):
    spec = run.load(write_input("run.json", {}))
    assert spec.build == () and spec.wrap == () and spec.env == {}
    assert spec.run == ("python", "run_once.py")
    assert spec.timeout_s == 600
    assert spec.tolerance is None and spec.binary is None


def test_multi_gpu_example_sets_gpus_through_env():
    spec = run.load(DATA / "examples" / "03-megamoe")
    assert spec.build == ("bash develop.sh",)
    assert spec.env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"


@pytest.mark.parametrize(
    ("content", "where"),
    [
        ({"gpus": [0]}, "run.json:/gpus"),
        ({"timeout_s": 0}, "run.json:/timeout_s"),
        ({"run": []}, "run.json:/run"),
        ({"build": "make"}, "run.json:/build"),
        ({"tolerance": {"rtol": -1, "atol": 0}}, "run.json:/tolerance/rtol"),
        ({"tolerance": {"rtol": 1e-6}}, "run.json:/tolerance/atol"),
        ({"env": {"PORT": 23641}}, "run.json:/env/PORT"),
    ],
    ids=["gpus", "timeout", "empty-run", "build-not-list", "negative", "half-tolerance", "env-int"],
)
def test_violation_is_reported_at_its_field(write_input, content, where):
    with pytest.raises(Rejected) as rejected:
        run.load(write_input("run.json", content))
    assert [p.where for p in rejected.value.problems] == [where]
