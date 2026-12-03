"""Decoding records made by hand in the recorder's layout (formats.records)."""

import numpy as np
import pytest

from weaveprof import decode
from weaveprof.formats import records
from weaveprof.formats.probe import ProbeSpec
from weaveprof.frontends.base import InjectionPlan, Mark, ProbeSite, ScopeSite, SiteKind

END = 0x8000_0000
K = 6  # 64 records a segment
# Probe ids: region A 1/2, region B 3/4, region C 5/6 (inside B), issue 7, wait 8/9.
A, A_, B, B_, C, C_, ISSUE, WAIT, WAIT_ = 1, 2 | END, 3, 4 | END, 5, 6 | END, 7, 8, 9 | END


def site(id_, line, before, *marks):
    return ProbeSite(
        id_, "k.cu", line, before, tuple(Mark(k, r, f"text {line}") for k, r in marks), None, ()
    )


PLAN = InjectionPlan(
    "cuda_cpp",
    (
        site(1, 10, True, (SiteKind.REGION_BEGIN, "/regions/0")),
        site(2, 12, False, (SiteKind.REGION_END, "/regions/0")),
        site(3, 20, True, (SiteKind.REGION_BEGIN, "/regions/1")),
        site(4, 30, False, (SiteKind.REGION_END, "/regions/1")),
        site(5, 22, True, (SiteKind.REGION_BEGIN, "/regions/2")),
        site(6, 24, False, (SiteKind.REGION_END, "/regions/2")),
        site(7, 14, True, (SiteKind.ISSUE, "/async/0/issue")),
        site(8, 26, True, (SiteKind.WAIT_BEGIN, "/async/0/wait/0")),
        site(9, 26, False, (SiteKind.WAIT_END, "/async/0/wait/0")),
    ),
    (ScopeSite("k", "k.cu", 9, True, (), (5, 40), 0),),
    {},
)
PROBE = ProbeSpec.model_validate(
    {
        "kernel": "k",
        "sources": {"k.cu": "sha256:" + "0" * 64},
        "regions": [
            {"name": "load", "file": "k.cu", "lines": [10, 12], "role": "producer"},
            {"name": "math", "file": "k.cu", "lines": [20, 30], "role": "consumer"},
            {"name": "wait_data", "file": "k.cu", "lines": [22, 24], "waiting": True},
        ],
        "async": [
            {
                "name": "tile",
                "issue": {"file": "k.cu", "line": 14},
                "wait": [{"file": "k.cu", "line": 26}],
                "slot": "s",
            }
        ],
    }
)


def make(
    segments: dict,
    n_segments: int = 4,
    size_log2: int = K,
    grid=(0, 0, 0),
    block=(0, 0, 0),
    dynamic_shared: int = 0,
) -> records.Buffer:
    """segments: segment -> dict(t0 (ns), c0 (cycles), rate (ns per cycle), sm,
    records [(cycles, tag, aux)], end (cycles), closed, and for the header: full,
    flags, launches, lost). `grid`, `block` and `dynamic_shared` go after the
    segments, as the recorder writes them for the recorded launch."""
    raw = np.zeros(records.buffer_bytes(size_log2, n_segments), np.uint8)
    body = raw[: n_segments * 16 << size_log2]
    rows = body.view(records.RECORD).reshape(n_segments, 1 << size_log2)
    header = body.view("<u4").reshape(n_segments, -1)
    for segment, d in segments.items():
        rec, t0, c0, rate = rows[segment], d.get("t0", 1000), d.get("c0", 100), d.get("rate", 2.0)
        rec[1] = (t0, records.TAG_OPEN, d.get("sm", 0))
        rec[2] = (c0, records.TAG_CLOCK, 0)
        i = 3
        for cycles, tag, aux in d["records"]:
            rec[i] = (cycles, tag, aux)
            i += 1
        closed = d.get("closed", True)  # with its exit anchor
        if closed:
            # in integers: t0 may be ns since the epoch, beyond what a float holds exactly
            rec[i] = (t0 + int((d["end"] - c0) * rate), records.TAG_CLOSE, d.get("sm", 0))
            rec[i + 1] = (d["end"], records.TAG_CLOCK, 0)
            i += 2
        # A full segment is closed without an exit anchor ("full"); flags go into the state word.
        state = records.STATE_CLOSED if closed or d.get("full") else records.STATE_OPEN
        header[segment, :4] = [state | d.get("flags", 0), i, d.get("launches", 1), d.get("lost", 0)]
    raw[-28:] = np.array([*grid, *block, dynamic_shared], "<u4").view(np.uint8)
    return records.split(raw.tobytes(), size_log2, n_segments)


def two_warps():
    """Warp 0 (producer) loads twice and issues; warp 1 (consumer) does math
    with a wait inside it, and waits on the issues. One CTA of 2 warps."""
    return make(
        {
            0: {
                "records": [
                    (110, A, 0),
                    (120, ISSUE, 0),
                    (130, A_, 0),
                    (140, A, 0),
                    (145, ISSUE, 1),
                    (160, A_, 0),
                ],
                "end": 200,
            },
            1: {
                "records": [
                    (105, B, 0),
                    (125, C, 0),
                    (126, WAIT, 0),
                    (135, WAIT_, 0),
                    (150, C_, 0),
                    (151, WAIT, 1),
                    (155, WAIT_, 1),
                    (170, B_, 0),
                ],
                "end": 200,
                "c0": 100,
                "t0": 1000,
            },
        }
    )


def test_times_are_nanoseconds_on_each_warps_own_line():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    a = t.spans["/regions/0"]
    assert list(a["start"]) == [20.0, 80.0] and list(a["end"]) == [60.0, 120.0]  # (c - 100) * 2 ns
    assert list(t.warps["start"]) == [0.0, 0.0] and list(t.warps["end"]) == [200.0, 200.0]
    assert t.out_of_order == 0 and set(t.unpaired.values()) == {0}


def test_a_region_inside_another_knows_its_parent():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    (b,) = t.spans["/regions/1"]
    (c,) = t.spans["/regions/2"]
    assert b["parent"] == -1 and t.nested[c["parent"]]["ref"] == t.refs.index("/regions/1")


def test_summary_of_regions_groups_and_waits():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    s = decode.summarize(t, PLAN, PROBE, None)
    assert s["kernel_window_us"] == [0.0, 0.2]
    groups = {g["name"]: g for g in s["groups"]}
    assert groups["producer"]["warps"] == "0" and groups["producer"]["covered_pct"] == 40.0
    consumer = next(g for n, g in groups.items() if "consumer" in n)
    assert consumer["covered_pct"] == 65.0  # math 130 of 200 ns
    load, math, wait = s["phases"]
    assert (load["count"], load["total_pct"], load["mean_us"]) == (2, 40.0, 0.04)
    assert math["total_pct"] == 65.0 and math["self_pct"] == 40.0  # minus wait_data's 50 ns
    assert wait["waiting"] and wait["count_by_warp"] == {"1": 1}
    assert load["first_line"] == "10: text 10" and load["call_sites"] == 1
    (op,) = s["async"]
    assert op["issued"] == 2 and op["issued_by"] == "producer"
    (consumer_waits,) = op["consumers"]
    assert consumer_waits["waits"] == 2 and consumer_waits["unpaired"] == 0
    assert consumer_waits["exposed_wait"]["mean_us"] == 0.013  # (18 + 8) ns / 2


def test_a_begin_without_its_end_is_counted_not_paired():
    buffer = make(
        {0: {"records": [(110, A, 0), (120, A, 0), (130, A_, 0), (140, A_, 0)], "end": 200}}
    )
    t = decode.timeline_of(buffer, 2, PLAN)
    assert len(t.spans["/regions/0"]) == 1 and t.unpaired["/regions/0"] == 2


def test_records_going_back_in_time_are_counted():
    buffer = make({0: {"records": [(110, A, 0), (105, A_, 0)], "end": 200}})
    assert decode.timeline_of(buffer, 2, PLAN).out_of_order == 1


def test_a_warp_without_its_exit_anchor_uses_the_others_rate():
    buffer = make(
        {
            0: {"records": [(110, A, 0), (120, A_, 0)], "end": 200, "rate": 3.0},
            1: {"records": [(110, A, 0), (130, A_, 0)], "closed": False},
        }
    )
    t = decode.timeline_of(buffer, 2, PLAN)
    late = t.spans["/regions/0"][t.spans["/regions/0"]["segment"] == 1]
    assert late["end"][0] - late["start"][0] == 60.0 and not t.warps["closed"][1]


def test_waits_pair_with_issues_of_their_slot_in_their_cta():
    buffer = make(
        {
            0: {"records": [(110, ISSUE, 0), (111, ISSUE, 1)], "end": 200},
            1: {
                "records": [
                    (120, WAIT, 0),
                    (121, WAIT_, 0),
                    (122, WAIT, 1),
                    (123, WAIT_, 1),
                    (124, WAIT, 1),
                    (125, WAIT_, 1),
                ],
                "end": 200,
            },  # a second wait on slot 1
        }
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, PLAN), PLAN, PROBE, None)
    (consumer,) = s["async"][0]["consumers"]
    assert consumer["waits"] == 3 and consumer["unpaired"] == 1
    assert consumer["in_flight"] == {"mean": 1.0, "max": 2}  # 2-0, 2-1, 2-2


def test_two_regions_that_share_a_begin_nest_the_longer_outside():
    plan = InjectionPlan(
        "cuda_cpp",
        (
            site(
                1,
                10,
                True,
                (SiteKind.REGION_BEGIN, "/regions/0"),
                (SiteKind.REGION_BEGIN, "/regions/1"),
            ),
            site(2, 12, False, (SiteKind.REGION_END, "/regions/1")),
            site(3, 20, False, (SiteKind.REGION_END, "/regions/0")),
        ),
        (),
        {},
    )
    buffer = make({0: {"records": [(110, 1, 0), (120, 2 | END, 0), (150, 3 | END, 0)], "end": 200}})
    t = decode.timeline_of(buffer, 1, plan)
    (outer,), (inner,) = t.spans["/regions/0"], t.spans["/regions/1"]
    assert outer["parent"] == -1 and t.nested[inner["parent"]]["ref"] == t.refs.index("/regions/0")


def test_sms_report_how_busy_and_how_many_ctas_at_once():
    buffer = make(
        {
            0: {"records": [], "end": 150, "sm": 3},
            2: {
                "records": [],
                "end": 200,
                "c0": 100,
                "t0": 1050,
                "sm": 3,
            },  # CTA 1, same SM, overlapping
            4: {"records": [], "end": 120, "sm": 5},
        },
        n_segments=6,
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, PLAN), PLAN, PROBE, None)
    assert s["sm"]["ctas_per_sm"] == {"min": 1, "max": 2}
    assert s["sm"]["busy_pct"]["max"] == 100.0


def test_warp_lists_are_written_as_ranges():
    assert decode._warp_list([0, 1, 2, 5, 7, 8]) == "0-2,5,7-8"


def test_read_timeline_reads_a_file(tmp_path):
    from weaveprof.frontends.base import RecorderConstants

    raw = np.zeros(records.buffer_bytes(K, 4), np.uint8)
    path = tmp_path / "records.bin"
    path.write_bytes(raw.tobytes())
    constants = RecorderConstants(False, 4, 0, K, 2)
    t = decode.read_timeline(path, constants, PLAN)
    assert len(t.warps) == 0 and decode.summarize(t, PLAN, PROBE, None)["kernel_window_us"] == [
        0.0,
        0.0,
    ]


@pytest.mark.parametrize("ref", ["/regions/0", "/regions/1", "/regions/2", "/async/0/wait/0"])
def test_every_declaration_has_its_spans(ref):
    assert ref in decode.timeline_of(two_warps(), 2, PLAN).spans


def test_a_wait_inside_a_waiting_region_is_not_counted_twice():
    """Warp 1: math 105-170, wait_data 125-150 (waiting) holding a wait 126-135,
    and a second wait 151-155 outside it: waiting = 50 + 8 ns of 200."""
    s = decode.summarize(decode.timeline_of(two_warps(), 2, PLAN), PLAN, PROBE, None)
    consumer = next(g for g in s["groups"] if "consumer" in g["name"])
    assert consumer["waiting_pct"] == 29.0
    assert all(type(g["covered_pct"]) is float for g in s["groups"])


# Review-13: what real records do that the first tests did not make.


def test_a_full_segment_has_no_exit_anchor_and_keeps_its_last_records():
    """A full segment is marked closed, but its destructor wrote no exit anchor
    (only lost += 2): the last two records are probes, not anchors."""
    raw = np.zeros(records.buffer_bytes(K, 2), np.uint8)
    body = raw[: 2 * 16 << K]
    rows = body.view(records.RECORD).reshape(2, 1 << K)
    header = body.view("<u4").reshape(2, -1)
    rec = rows[0]
    rec[1], rec[2] = (1000, records.TAG_OPEN, 0), (100, records.TAG_CLOCK, 0)
    n = (1 << K) - 1  # the last usable index is 2^K - 2: count stops at 2^K - 1
    tags = [A, A_] * ((n - 3) // 2)
    for i, tag in enumerate(tags):
        rec[3 + i] = (110 + 10 * i, tag, 0)
    header[0, :4] = [records.STATE_CLOSED, 3 + len(tags), 1, 9]
    other = make({1: {"records": [(110, A, 0), (120, A_, 0)], "end": 200, "rate": 2.0}}, 2)
    rows[1] = other.records[1]
    header[1, :4] = [records.STATE_CLOSED, 7, 1, 0]
    t = decode.timeline_of(records.split(raw.tobytes(), K, 2), 2, PLAN)
    assert not t.warps["closed"][0] and t.warps["lost"][0] == 9
    assert (t.spans["/regions/0"]["segment"] == 0).sum() == len(tags) // 2  # every pair kept
    assert t.spans["/regions/0"][0]["end"] - t.spans["/regions/0"][0]["start"] == 20.0  # rate 2


def test_global_timer_in_ns_since_the_epoch_keeps_nanoseconds():
    epoch = 1_764_000_000_123_456_789  # about 1.76e18
    buffer = make(
        {
            0: {"records": [(110, A, 0), (120, A_, 0)], "end": 200, "t0": epoch},
            1: {"records": [(110, A, 0), (120, A_, 0)], "end": 200, "t0": epoch + 37},
        }
    )
    t = decode.timeline_of(buffer, 2, PLAN)
    assert list(t.warps["start"]) == [0.0, 37.0]
    assert list(t.spans["/regions/0"]["start"]) == [20.0, 57.0]


def shared_wait_plan():
    """Two async operations waited for at one point: one probe, marks for both."""
    sites = (
        site(7, 14, True, (SiteKind.ISSUE, "/async/0/issue")),
        site(10, 15, True, (SiteKind.ISSUE, "/async/1/issue")),
        site(
            8,
            26,
            True,
            (SiteKind.WAIT_BEGIN, "/async/0/wait/0"),
            (SiteKind.WAIT_BEGIN, "/async/1/wait/0"),
        ),
        site(
            9,
            26,
            False,
            (SiteKind.WAIT_END, "/async/0/wait/0"),
            (SiteKind.WAIT_END, "/async/1/wait/0"),
        ),
    )
    probe = ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "async": [
                {
                    "name": "a",
                    "issue": {"file": "k.cu", "line": 14},
                    "wait": [{"file": "k.cu", "line": 26}],
                },
                {
                    "name": "b",
                    "issue": {"file": "k.cu", "line": 15},
                    "wait": [{"file": "k.cu", "line": 26}],
                },
            ],
        }
    )
    return InjectionPlan("cuda_cpp", sites, (), {}), probe


def test_a_wait_shared_by_two_operations_is_counted_once():
    plan, probe = shared_wait_plan()
    buffer = make(
        {
            0: {"records": [(110, ISSUE, 0), (111, 10, 0)], "end": 200},
            1: {"records": [(120, WAIT, 0), (170, WAIT_, 0)], "end": 200},  # 100 of 200 ns
        }
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, plan), plan, probe, None)
    (group,) = s["groups"]  # neither warp runs a region: one group of both
    assert group["warps"] == "0-1" and group["waiting_pct"] == 25.0  # 100 of 400 ns, once


def test_a_waiting_region_two_levels_inside_another_is_counted_once():
    """drain (waiting) holds step, which holds poll (waiting): the time of poll
    is already in drain's."""
    plan = InjectionPlan(
        "cuda_cpp",
        tuple(
            site(i + 1, line, before, (kind, f"/regions/{i // 2}"))
            for i, (line, before, kind) in enumerate(
                [
                    (10, True, SiteKind.REGION_BEGIN),
                    (40, False, SiteKind.REGION_END),
                    (20, True, SiteKind.REGION_BEGIN),
                    (30, False, SiteKind.REGION_END),
                    (22, True, SiteKind.REGION_BEGIN),
                    (24, False, SiteKind.REGION_END),
                ]
            )
        ),
        (),
        {},
    )
    probe = ProbeSpec.model_validate(
        {
            "kernel": "k",
            "sources": {"k.cu": "sha256:" + "0" * 64},
            "regions": [
                {"name": "drain", "file": "k.cu", "lines": [10, 40], "waiting": True},
                {"name": "step", "file": "k.cu", "lines": [20, 30]},
                {"name": "poll", "file": "k.cu", "lines": [22, 24], "waiting": True},
            ],
        }
    )
    buffer = make(
        {
            0: {
                "records": [
                    (105, 1, 0),
                    (110, 3, 0),
                    (120, 5, 0),
                    (130, 6 | END, 0),
                    (140, 4 | END, 0),
                    (150, 2 | END, 0),
                ],
                "end": 200,
            }
        }
    )
    s = decode.summarize(decode.timeline_of(buffer, 1, plan), plan, probe, None)
    (group,) = s["groups"]
    assert group["waiting_pct"] == 45.0  # drain only: 45 cycles = 90 of 200 ns


def test_nesting_and_counting_stay_exact_with_many_warps():
    """Segment numbers in the ten thousands: keys made of floats would round."""
    n = 20_002
    buffer = make(
        {
            20_000: {"records": [(110, ISSUE, 0)], "end": 200},
            20_001: {"records": [(109, WAIT, 0), (111, WAIT_, 0)], "end": 200},  # 2 ns before it
        },
        n_segments=n,
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, PLAN), PLAN, PROBE, None)
    (consumer,) = s["async"][0]["consumers"]
    # CTA 10000: a key cta * 1e13 + time is near 1e17, where floats are 16 apart: 18 and 20 ns
    # would become one value and the issue would count as before the wait.
    assert consumer["in_flight"] == {"mean": 0.0, "max": 0}


def test_records_with_ids_not_in_the_plan_are_counted():
    buffer = make({0: {"records": [(110, A, 0), (115, 99, 0), (120, A_, 0)], "end": 200}})
    assert decode.timeline_of(buffer, 2, PLAN).unknown_tags == 1


def test_a_segment_left_open_is_read_to_its_last_record():
    """A kernel stopped by trap leaves the segment open, its count where it was
    last handed over (3 if nothing was wrapped). The buffer was cleared before
    the call, so the records end at the first all-zero one."""
    buffer = make(
        {0: {"records": [(110, A, 0), (120, A_, 0), (130, A, 0), (140, A_, 0)], "closed": False}}
    )
    raw = np.frombuffer(bytearray(buffer.records.tobytes()), np.uint8)
    rows = raw.view(records.RECORD).reshape(buffer.records.shape)
    words = raw.view("<u4").reshape(len(rows), -1)
    words[0, 1] = 3  # the count as the recorder left it
    full = bytes(raw) + bytes(4 * 7)
    t = decode.timeline_of(records.split(full, K, 4), 2, PLAN)
    assert len(t.spans["/regions/0"]) == 2 and not t.warps["closed"][0]


def test_groups_with_the_same_roles_but_different_regions_stay_apart():
    probe = PROBE.model_copy(
        update={"regions": tuple(r.model_copy(update={"role": "consumer"}) for r in PROBE.regions)}
    )
    buffer = make(
        {
            0: {"records": [(110, A, 0), (120, A_, 0)], "end": 200},
            1: {"records": [(110, B, 0), (120, B_, 0)], "end": 200},
        }
    )
    s = decode.summarize(decode.timeline_of(buffer, 2, PLAN), PLAN, probe, None)
    names = [g["name"] for g in s["groups"]]
    assert len(names) == len(set(names)) == 2


def test_in_flight_is_left_out_when_warps_take_turns():
    """Two consumer warps each wait for half of the issues (pingpong): the
    issue count minus a warp's own waits means nothing then."""
    buffer = make(
        {
            0: {
                "records": [(110, ISSUE, 0), (111, ISSUE, 0), (112, ISSUE, 0), (113, ISSUE, 0)],
                "end": 200,
            },
            1: {
                "records": [(120, WAIT, 0), (121, WAIT_, 0), (130, WAIT, 0), (131, WAIT_, 0)],
                "end": 200,
            },
        },
        n_segments=4,
    )
    s = decode.summarize(decode.timeline_of(buffer, 4, PLAN), PLAN, PROBE, None)
    (consumer,) = s["async"][0]["consumers"]
    assert consumer["in_flight"] is None and consumer["waits"] == 2


# --- the rate of a warp without its exit anchor (capacity-64 run) -----------------


def entries(n, sm=0, rate=0.5, spread_ns=5000, full=True, closed=False, first=0):
    """n one-warp CTAs on one SM, entering spread_ns apart, each running region A for
    200 cycles. The SM's cycle counter runs at `rate` ns per cycle: warps on one SM
    share it, so their entry anchors lie on one line."""
    out = {}
    for i in range(n):
        t0 = 1000 + (first + i) * spread_ns
        c0 = 100 + int((t0 - 1000) / rate)
        d = {
            "t0": t0,
            "c0": c0,
            "rate": rate,
            "sm": sm,
            "end": c0 + 400,
            "closed": closed,
            "records": [(c0 + 100, A, 0), (c0 + 300, A_, 0)],
        }
        if full:
            d |= {"full": True, "lost": 2}
        out[first + i] = d
    return out


def test_with_every_segment_full_the_rate_comes_from_the_entry_anchors_of_the_sm():
    """Capacity 64 on H20: no warp had an exit anchor and times came out 1.95x too long."""
    t = decode.timeline_of(make(entries(4), 4), 1, PLAN)
    assert not t.warps["closed"].any()
    spans = t.spans["/regions/0"]
    assert np.allclose(spans["end"] - spans["start"], 100.0)  # 200 cycles at 0.5 ns
    assert list(t.warps["rate_from"]) == [decode.RATE_SM_FIT] * 4


def test_on_warps_with_both_anchors_the_sm_fit_agrees_with_them():
    t = decode.timeline_of(make(entries(4, full=False, closed=True), 4), 1, PLAN)
    assert list(t.warps["rate_from"]) == [decode.RATE_OWN] * 4
    fit, reliable = decode._sm_rates(t.warps["sm"], t.warps["start"], t.warps["start_cycles"])
    assert reliable.all() and np.allclose(fit, 0.5)


def test_an_sm_with_too_few_warps_to_fit_is_marked_unreliable():
    """Two warps without exit anchors alone on SM 1: their rate is the other warps'
    median, and the summary says how many warps got such a rate."""
    segments = entries(4, sm=0, full=False, closed=True) | entries(2, sm=1, first=4)
    t = decode.timeline_of(make(segments, 6), 1, PLAN)
    assert list(t.warps["rate_from"]) == [decode.RATE_OWN] * 4 + [decode.RATE_OTHERS] * 2
    rates = decode.summarize(t, PLAN, PROBE, None)["rates"]
    assert rates["warps_by_source"] == {"own_anchors": 4, "sm_fit": 0, "other_warps": 2, "none": 0}
    assert rates["unreliable_warps"] == 2 and rates["ns_per_cycle"] == 0.5


def test_with_nothing_to_measure_the_rate_is_said_to_be_missing():
    t = decode.timeline_of(make(entries(1), 1), 1, PLAN)
    assert list(t.warps["rate_from"]) == [decode.RATE_NONE]
    rates = decode.summarize(t, PLAN, PROBE, None)["rates"]
    assert rates["warps_by_source"]["none"] == 1 and rates["ns_per_cycle"] is None


def test_with_full_segments_the_summary_says_its_numbers_cover_only_what_was_recorded():
    """Review-17: a full warp's records stop where its segment filled, so the window, the
    counts and times of regions and the SMs' busy time are lower bounds. Say so."""
    full = make({0: {**entries(1)[0]}, 1: {"records": [(110, A, 0), (130, A_, 0)], "end": 200}}, 2)
    s = decode.summarize(decode.timeline_of(full, 2, PLAN), PLAN, PROBE, None)
    assert s["partial"]["full_warps"] == 1 and s["partial"]["lost_records"] == 2
    assert "before" in s["partial"]["covers"]
    whole = decode.summarize(decode.timeline_of(two_warps(), 2, PLAN), PLAN, PROBE, None)
    assert whole["partial"] is None


def test_the_launchs_shared_memory_is_carried_only_when_a_warp_opened():
    """Review 19 item 2: the recorder reads the launch's dynamic shared memory on the
    device, so the occupancy check needs no collector for it."""
    opened = make(
        {0: {"records": [], "end": 200}}, grid=(1, 1, 1), block=(64, 1, 1), dynamic_shared=4096
    )
    assert decode.timeline_of(opened, 2, PLAN).dynamic_shared == 4096
    assert decode.timeline_of(make({}, dynamic_shared=0), 2, PLAN).dynamic_shared is None


# --- hardware curves on the records' axis (PR 14) ------------------------------------

HW = np.dtype([("time", "<i8"), ("tensor_active_pct", "<f8"), ("sm_active_pct", "<f8")])


def test_hardware_samples_are_moved_onto_the_records_axis_within_the_kernel():
    """The kernel's start on the collector's clock is the first warp's start; samples
    outside the kernel are left out; a curve the collection lacked is None."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(t.warps["end"].max())
    k0 = 5_000_000
    samples = np.zeros(13, HW)
    samples["time"] = k0 + np.linspace(-last // 10, last + last // 10, 13).astype(int)
    samples["tensor_active_pct"] = 50.0
    samples["sm_active_pct"] = np.nan
    aligned, block = decode.align_hardware(t, (k0, k0 + last), samples, "test source")
    inside = (samples["time"] >= k0) & (samples["time"] <= k0 + last)
    assert block["available"] and block["alignment_error_pct"] == 0.0
    assert block["samples_in_window"] == int(inside.sum()) == len(aligned)
    assert aligned["time"].tolist() == (samples["time"][inside] - k0).tolist()
    assert block["curves"] == {
        "tensor_active_pct": {"mean": 50.0, "peak": 50.0},
        "sm_active_pct": None,
    }
    rows = decode.summarize(t, PLAN, PROBE, None, aligned)["phases"]
    assert rows and all("hardware" in r for r in rows)
    assert "hardware" not in decode.summarize(t, PLAN, PROBE, None)["phases"][0]


def test_a_kernel_whose_duration_disagrees_with_the_records_gets_no_curves():
    """Beyond 1% of the kernel's duration the two clocks are not trusted to line up."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(t.warps["end"].max())
    samples = np.zeros(3, HW)
    aligned, block = decode.align_hardware(t, (0, int(last * 1.05)), samples, "s")
    assert aligned is None and not block["available"]
    assert 4.0 < block["alignment_error_pct"] < 5.0 and "not placed" in block["why"]
    assert decode.align_hardware(t, None, samples, "s")[1]["why"].startswith("the profiled")
    assert decode.align_hardware(t, (0, last), None, "s")[1]["why"].startswith("no hardware")


def test_a_gpu_with_no_sample_in_the_kernels_window_has_no_curves_and_says_where_they_are():
    """PR 14c, S3 on H20: GPU 4 of 1, 3, 4, 5 had samples, none inside the kernel; it was
    said to be available with no curves."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(t.warps["end"].max())
    samples = np.zeros(3, HW)
    samples["time"] = [last + 10, last + 20, last + 30]
    aligned, block = decode.align_hardware(t, (0, last), samples, "s")
    assert aligned is None and not block["available"] and block["samples_in_window"] == 0
    assert "no sample falls in the kernel's window" in block["why"]
    assert f"from {last + 10} to {last + 30}" in block["why"]
    assert block["not_collected"]  # review 27: the same as a GPU with no metrics, code 2
    empty = decode.align_hardware(t, (0, last), np.zeros(0, HW), "s")[1]
    assert not empty["available"] and "no sample at all" in empty["why"] and empty["not_collected"]


def test_samples_on_both_sides_of_the_window_are_said_to_be_a_gap():
    """Review 27: with samples before AND after the kernel, the reason must not read as one
    range that contains the window; the sampling stopped over that stretch."""
    t = decode.timeline_of(two_warps(), 2, PLAN)
    last = int(t.warps["end"].max())
    samples = np.zeros(4, HW)
    samples["time"] = [-500, -100, last + 100, last + 500]
    aligned, block = decode.align_hardware(t, (0, last), samples, "s")
    assert aligned is None and block["not_collected"] and block["samples_in_window"] == 0
    assert "both before and after" in block["why"] and "gap" in block["why"]


def test_a_regions_curves_are_weighted_by_how_many_of_its_warps_are_in_it():
    """Two warps run the region: one over [0, 10), one over [5, 15). A sample at t has
    weight 1/2 when one of them is inside, 1 when both are, 0 when none. With the
    value t at t = 0..19: (0.5 x 10 + 35 + 0.5 x 60) / (2.5 + 5 + 2.5) = 7.0."""
    from types import SimpleNamespace

    span = np.zeros(2, decode.SPAN)
    span["segment"], span["start"], span["end"] = (0, 1), (0, 5), (10, 15)
    timeline = SimpleNamespace(refs=("/regions/0",), spans={"/regions/0": span})
    aligned = np.zeros(20, HW)
    aligned["time"] = np.arange(20)
    aligned["tensor_active_pct"] = np.arange(20)
    aligned["sm_active_pct"] = np.nan
    found = decode.region_hardware(timeline, aligned)
    assert found == {"/regions/0": {"tensor_active_pct": 7.0, "sm_active_pct": None}}
