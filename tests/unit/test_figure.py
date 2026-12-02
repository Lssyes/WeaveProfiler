"""The overview figure: which SM and CTA are shown, and what each panel holds."""

import numpy as np
import pytest

from tests.unit.test_decode import A_, B_, PLAN, PROBE, A, B, make, two_warps
from weaveprof import decode, export
from weaveprof.export import Selection, figure
from weaveprof.model import CaptureData


def five_ctas():
    """One warp a CTA. SM 0: CTA 0 for 100 ns. SM 1: CTAs 1 (300 ns) and 2 (100 ns)
    at once, then CTA 3 (200 ns): busy 500 ns. SM 2: CTA 4 for 600 ns."""
    ctas = {
        0: (1000, 100, 0),
        1: (1000, 300, 1),
        2: (1000, 100, 1),
        3: (1300, 200, 1),
        4: (1000, 600, 2),
    }
    return decode.timeline_of(
        make(
            {
                cta: {"t0": t0, "c0": 0, "rate": 1.0, "end": length, "sm": sm, "records": []}
                for cta, (t0, length, sm) in ctas.items()
            },
            5,
        ),
        1,
        PLAN,
    )


def test_the_sm_of_median_busy_time_and_on_it_the_cta_of_median_length_are_shown():
    assert export.select([five_ctas()], Selection(None, None)) == Selection((1,), (3,))


def test_what_was_asked_for_is_shown():
    t = five_ctas()
    assert export.select([t], Selection((2,), None)) == Selection((2,), (4,))
    assert export.select([t], Selection(None, (0,))) == Selection((1,), (0,))


def test_ctas_at_the_same_time_on_one_sm_get_rows_of_their_own():
    place = figure._places(np.array([0.0, 0.0, 300.0]), np.array([300.0, 100.0, 500.0]))
    assert list(place) == [0, 1, 0]
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)))[1]
    assert panel.rows == ("CTA slot 0, warp 0", "CTA slot 1, warp 0")


def test_every_sm_has_a_row_with_its_ctas():
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)))[0]
    assert panel.rows == ("SM 0", "SM 1", "SM 2")
    assert sorted(panel.bars["row"]) == [0, 1, 1, 1, 2]
    assert panel.span == (0.0, 0.6)  # µs


def test_the_sm_panel_shows_outermost_regions_and_the_cta_panel_every_level():
    t = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([t], Selection(None, None))
    assert shown == Selection((0,), (0,))
    every_sm, one_sm, one_cta = figure.layout(t, PROBE, shown)
    assert one_sm.rows == ("warp 0", "warp 1") == one_cta.rows
    regions = one_cta.bars[one_cta.bars["kind"] >= 0]
    # load twice on warp 0; math on warp 1 with wait_data (region 2) one level inside
    assert sorted(zip(regions["kind"], regions["row"], regions["level"], strict=True)) == [
        (0, 0, 0),
        (0, 0, 0),
        (1, 1, 0),
        (2, 1, 1),
    ]
    assert 2 not in one_sm.bars["kind"]  # nested: only in the enlarged CTA
    waits = one_cta.bars[one_cta.bars["kind"] == figure.WAIT]
    assert list(waits["row"]) == [1, 1] and list(one_cta.ticks["row"]) == [0, 0]
    assert one_cta.ticks["time"].tolist() == [0.04, 0.09]  # µs: cycles 120 and 145
    assert one_cta.span == (0.0, 0.2)


def test_the_figure_is_written(tmp_path):
    pytest.importorskip("matplotlib")
    t = decode.timeline_of(two_warps(), 2, PLAN)
    path = tmp_path / "overview.png"
    figure.write([t], PROBE, None, export.select([t], Selection(None, None)), path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- review-16 ------------------------------------------------------------------


def test_every_sm_of_the_gpu_has_a_row_even_one_that_ran_no_cta():
    """Example 48 runs 56 CTAs on a GPU of 78 SMs: the idle ones must show, as empty rows."""
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)), sm_count=5)[0]
    assert panel.rows == ("SM 0", "SM 1", "SM 2", "SM 3", "SM 4")
    assert sorted(panel.bars["row"]) == [0, 1, 1, 1, 2]
    assert panel.title.startswith("3 of 5 SMs ran a CTA")


def test_without_the_sm_count_the_title_says_it_is_unknown():
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)))[0]
    assert panel.rows == ("SM 0", "SM 1", "SM 2")
    assert "SM count of the GPU not given" in panel.title


def test_eleven_regions_get_eleven_colours_and_forty_get_forty():
    pytest.importorskip("matplotlib")
    assert len(set(figure._colours(11))) == 11  # the complete MegaMoE example
    assert len(set(figure._colours(38))) == 38  # tab20 without its two greys, then tab20b


# --- review-17 ------------------------------------------------------------------


def test_the_figure_says_when_warps_filled_their_records():
    """A full warp stops recording where its segment filled: what is drawn ends there."""
    full = make(
        {
            0: {
                "records": [(110, A, 0), (130, A_, 0)],
                "end": 200,
                "closed": False,
                "full": True,
                "lost": 5,
            },
            1: {"records": [(105, B, 0), (170, B_, 0)], "end": 200},
        },
        2,
    )
    notes = figure.notes(decode.timeline_of(full, 2, PLAN))
    assert any("1 warps filled" in n and "lower bounds" in n for n in notes)
    assert figure.notes(decode.timeline_of(two_warps(), 2, PLAN)) == []


def test_sm_numbers_past_the_gpus_count_are_drawn_as_seen_not_as_rows_up_to_them():
    """%smid is not promised to be contiguous (it was 0-77 on H20): when the numbers seen go
    past the GPU's SM count, draw a row per SM seen and say idle ones cannot be placed."""
    panel = figure.layout(five_ctas(), PROBE, Selection((1,), (3,)), sm_count=2)[0]
    assert panel.rows == ("SM 0", "SM 1", "SM 2")
    assert "past" in panel.title


def test_no_grey_among_the_region_colours():
    """Grey is the CTAs on an SM and the waits on async operations."""
    pytest.importorskip("matplotlib")
    colours = figure._colours(38)
    assert len(set(colours)) == 38
    assert all(not (abs(r - g) < 0.02 and abs(g - b) < 0.02) for r, g, b in colours)


def test_a_kernel_trace_alone_is_not_said_to_hold_hardware_curves():
    """The pipeline hands the figure the trace (kernel windows only): that is not
    hardware curves collected (seen on H20, PR 12b)."""
    trace = CaptureData("nsys cuda trace", "0", np.zeros(0), (), ())
    assert figure.header(trace, [])[0] == "hardware curves: not collected in this run"
    assert figure.header(None, ["n"]) == ["hardware curves: not collected in this run", "note: n"]


def test_the_hardware_curves_are_drawn_above_on_the_same_axis(tmp_path):
    t = decode.timeline_of(two_warps(), 2, PLAN)
    shown = export.select([t], Selection(None, None))
    samples = np.zeros(5, [("time", "<i8"), ("tensor_active_pct", "<f8"), ("link_tx_pct", "<f8")])
    samples["time"] = np.linspace(0, float(t.warps["end"].max()), 5).astype(int)
    samples["tensor_active_pct"] = [10, 80, 90, 85, 20]
    samples["link_tx_pct"] = np.nan  # not collected: not drawn
    figure.write([t], PROBE, None, shown, tmp_path / "with.png", 4, samples)
    assert (tmp_path / "with.png").stat().st_size > 0
    why = "not collected: sudo may not run the collector"
    figure.write([t], PROBE, None, shown, tmp_path / "without.png", 4, None, why)
    assert figure.header(None, [], why)[0] == f"hardware curves: {why}"
