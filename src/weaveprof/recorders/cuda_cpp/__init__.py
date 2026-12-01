"""The CUDA C++ recorder, as text to paste into instrumented source files.

Responsible for: the text an instrumented file starts with: the constants of
one build, then the recorder header (wp_recorder.cuh, next to this file).
Not responsible for: where the text is pasted and where the macros go (the
frontend); what the records mean (formats.records, decode).
"""

from importlib import resources

HEADER = "wp_recorder.cuh"


def text(
    *, counting: bool, n_segments: int, launch: int, segment_log2: int, warps_per_cta: int
) -> str:
    """The recorder for one build: its constants as `#define`s, then the header.

    The arguments are the fields of `frontends.base.RecorderConstants`, taken
    one by one: this layer imports nothing from the layers above it.

    The header's assembly cannot evaluate expressions, so the mask and the
    byte size of a segment are written out as literals next to the exponent
    they follow from.
    """
    lines = [f"#define WP_NSEGMENTS {n_segments}u", f"#define WP_LAUNCH {launch}u"]
    if counting:
        lines.append("#define WP_COUNT_ONLY 1")
    else:
        lines += [
            f"#define WP_SEGMENT_LOG2 {segment_log2}",
            f"#define WP_SEGMENT_MASK {(1 << segment_log2) - 1}",
            f"#define WP_SEGMENT_BYTES {16 << segment_log2}",
            f"#define WP_WARPS_PER_CTA {warps_per_cta}u",
        ]
    return "\n".join(lines) + "\n" + header()


def header() -> str:
    """The recorder itself: the same text in every build, after the constants."""
    return resources.files(__package__).joinpath(HEADER).read_text(encoding="utf-8")
