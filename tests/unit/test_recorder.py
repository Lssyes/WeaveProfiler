"""The recorder's text and the record buffer layout, without a GPU.

What the recorder does on a device is verified on real hardware; the numbers
are in the description of the change that added it.
"""

import re
from dataclasses import asdict

import numpy as np

from weaveprof.formats import records
from weaveprof.frontends.base import RecorderConstants
from weaveprof.recorders import cuda_cpp

FINAL = RecorderConstants(
    counting=False, n_segments=936, launch=0, segment_log2=15, warps_per_cta=12
)
COUNTING = RecorderConstants(
    counting=True, n_segments=4096, launch=1, segment_log2=0, warps_per_cta=0
)


def defines(text: str) -> dict[str, int]:
    found = re.findall(r"^#define (WP_\w+) (0x[0-9a-fA-F]+|\d+)u?\b", text, flags=re.MULTILINE)
    return {name: int(value, 0) for name, value in found}


def test_header_and_python_agree_on_the_layout():
    header = defines(cuda_cpp.text(**asdict(FINAL)))
    assert header["WP_BASE"] == records.BASE
    assert header["WP_LOST_WORD"] == records.BASE + 12
    assert header["WP_STATE_OPEN"] == records.STATE_OPEN
    assert header["WP_STATE_CLOSED"] == records.STATE_CLOSED
    assert header["WP_FLAG_UNWRAPPED"] == records.FLAG_UNWRAPPED
    assert header["WP_FLAG_STALE"] == records.FLAG_STALE
    assert header["WP_HANDED"] == records.HANDED
    assert header["WP_TAG_OPEN"] == records.TAG_OPEN
    assert header["WP_TAG_CLOSE"] == records.TAG_CLOSE
    assert header["WP_TAG_CLOCK"] == records.TAG_CLOCK
    assert records.RECORD.itemsize == 16


def test_final_build_spells_out_the_literals_the_assembly_needs():
    header = defines(cuda_cpp.text(**asdict(FINAL)))
    assert header["WP_NSEGMENTS"] == 936 and header["WP_LAUNCH"] == 0
    assert header["WP_SEGMENT_LOG2"] == 15 and header["WP_WARPS_PER_CTA"] == 12
    assert header["WP_SEGMENT_MASK"] == 2**15 - 1 and header["WP_SEGMENT_BYTES"] == 16 * 2**15
    assert "WP_COUNT_ONLY" not in header


def test_counting_build_defines_only_what_it_uses():
    text = cuda_cpp.text(**asdict(COUNTING))
    constants = text[: text.index("// The WeaveProfiler recorder")]
    assert defines(constants) == {"WP_NSEGMENTS": 4096, "WP_LAUNCH": 1, "WP_COUNT_ONLY": 1}


def test_text_is_the_constants_then_the_header_unchanged():
    text = cuda_cpp.text(**asdict(FINAL))
    start = text.index("// The WeaveProfiler recorder")
    counting = cuda_cpp.text(**asdict(COUNTING))
    assert text[start:] == counting[counting.index("// The Weave") :]
    assert text.count("#ifndef WP_RECORDER_CUH") == 1


def _buffer(segment_log2: int, n_segments: int) -> np.ndarray:
    return np.zeros(records.buffer_bytes(segment_log2, n_segments), dtype=np.uint8)


def test_split_takes_a_buffer_apart_by_segment():
    raw = _buffer(segment_log2=2, n_segments=3)
    words = raw[: 3 * 4 * 16].view("<u4").reshape(3, 4, 4)  # segment, record, word
    words[1, 0] = [records.STATE_CLOSED, 3, 1, 5]  # header of segment 1
    words[2, 0] = [records.STATE_CLOSED | records.FLAG_UNWRAPPED, records.HANDED | 7, 1, 0]
    words[1, 0, 0] |= records.FLAG_STALE
    words[1, 1] = [0x89ABCDEF, 0x01234567, records.TAG_OPEN, 68]
    words[1, 2] = [7, 0, records.TAG_END | 9, 4]
    raw[3 * 4 * 16 :].view("<u4")[:] = [78, 1, 1, 384, 1, 1, 197632]

    buffer = records.split(raw.tobytes(), segment_log2=2, n_segments=3)
    assert list(buffer.state) == [0, records.STATE_CLOSED, records.STATE_CLOSED]
    assert list(buffer.unwrapped) == [False, False, True]
    assert list(buffer.stale) == [False, True, False]
    assert buffer.count[2] == 7
    assert (buffer.count[1], buffer.launches[1], buffer.lost[1]) == (3, 1, 5)
    assert buffer.records.shape == (3, 4)
    first, second = buffer.records[1, 1], buffer.records[1, 2]
    assert first["clock"] == 0x0123456789ABCDEF
    assert (first["tag"], first["aux"]) == (records.TAG_OPEN, 68)
    assert (second["clock"], second["tag"], second["aux"]) == (7, records.TAG_END | 9, 4)
    assert (buffer.grid, buffer.block) == ((78, 1, 1), (384, 1, 1))
    assert buffer.dynamic_shared == 197632  # what the launch added, bytes per CTA


def test_split_reads_a_counting_buffer_as_headers_alone():
    raw = _buffer(segment_log2=0, n_segments=4)
    raw[: 4 * 16].view("<u4").reshape(4, 4)[2] = [records.STATE_CLOSED, 519, 1, 0]
    buffer = records.split(raw.tobytes(), segment_log2=0, n_segments=4)
    assert list(buffer.count) == [0, 0, 519, 0] and buffer.records.shape == (4, 1)
    assert records.buffer_bytes(0, 4) == 4 * 16 + 28
