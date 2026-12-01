"""The CUDA C++ recorder, as text to paste into instrumented source files.

Responsible for: the text an instrumented file starts with: the constants of
one build, then the recorder header (wp_recorder.cuh, next to this file).
Not responsible for: where the text is pasted and where the macros go (the
frontend); what the records mean (formats.records, decode).
"""

from importlib import resources

from weaveprof.frontends.base import RecorderConstants

HEADER = "wp_recorder.cuh"


def text(constants: RecorderConstants) -> str:
    """The recorder for one build: its constants as `#define`s, then the header.

    The header's assembly cannot evaluate expressions, so the mask and the
    byte size of a slot are written out as literals next to the exponent
    they follow from.
    """
    lines = [f"#define WP_NSLOTS {constants.n_slots}u", f"#define WP_LAUNCH {constants.launch}u"]
    if constants.counting:
        lines.append("#define WP_COUNT_ONLY 1")
    else:
        lines += [
            f"#define WP_SLOT_LOG2 {constants.slot_log2}",
            f"#define WP_SLOT_MASK {(1 << constants.slot_log2) - 1}",
            f"#define WP_SLOT_BYTES {16 << constants.slot_log2}",
            f"#define WP_WARPS_PER_CTA {constants.warps_per_cta}u",
        ]
    header = resources.files(__package__).joinpath(HEADER).read_text(encoding="utf-8")
    return "\n".join(lines) + "\n" + header
