"""Binary layout of one record written by a probe.

Responsible for: layout constants shared by the recorder (device side), the
helper library (which saves records) and decode (which reads them).
Not responsible for: reading or interpreting records (decode).

Only the 16-byte record is fixed here: it is the layout the design-stage
prototype ran with on real hardware. The per-warp slot header and the
records.bin container are defined by the first change that produces them.

    offset 0   u64  clock value
    offset 8   u32  tag: which probe site wrote the record
    offset 12  u32  auxiliary value, e.g. the slot of an async operation
"""

RECORD_BYTES = 16

# Set in the tag of a record that ends a phase or a wait.
TAG_END = 0x8000_0000
