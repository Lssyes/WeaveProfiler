// The WeaveProfiler recorder for CUDA C++: the code that runs inside the kernel.
//
// The injector pastes this text, after the constants of the build, at the top
// of every instrumented source file, and then uses six macros and nothing else:
//
//   WP_KERNEL_SCOPE()        once, in the entry function of the profiled kernel
//   WP_SCOPE()               once, in every other function that holds a probe
//                            or leads to one
//   WP_OUT()  WP_IN()        before and after a statement that calls such a function
//   WP_REC(id)               a probe: one record
//   WP_REC_SLOT(id, expr)    a probe that also records the value of `expr`
//
// How it works
//
//   The host maps a buffer at a fixed device address before the kernel is
//   launched, so the kernel needs no extra argument and no signature changes.
//   Each warp owns one slot of the buffer: 2^WP_SLOT_LOG2 records of 16 bytes.
//   Record 0 of a slot is its header: {state, count, launches, lost}.
//
//   The only mutable state is the cursor: one 32-bit value, (slot << K) | index
//   of the next record. It lives in a local variable of the function, which the
//   compiler keeps in a register; that is why a probe costs one clock read and
//   one store and nothing else. A value that is passed around in a register
//   cannot follow a call, so a function saves the cursor in the slot header
//   before calling another instrumented function and reloads it afterwards
//   (WP_OUT, WP_IN), and the callee loads it on entry and saves it on every way
//   out (WP_SCOPE: a constructor and a destructor).
//
//   Only lane 0 of each warp records: one timeline per warp. A warp records
//   only while its slot is open, and only the entry function of the profiled
//   kernel opens it: other kernels that run the same instrumented code find
//   the slot not open and get the inert cursor, with which a probe does nothing.
//
//   A call the injector did not wrap is caught here. Saving the cursor marks
//   it as handed over; taking it clears the mark. A function that is entered
//   and finds the cursor not handed over was called without the save: its
//   caller still holds the cursor in a register and will write over whatever
//   this function records. Nothing in the records would show it, so the slot
//   is flagged instead, and the engine refuses the run.
//
//   The other way round is caught too: the caller writing with its own cursor
//   while it has handed it over. A lambda that records, handed to the callee,
//   does that: it has no scope object of its own and uses the caller's cursor
//   by reference, so its records land on top of the callee's. WP_OUT keeps a
//   copy of the cursor in the caller's scope object; WP_IN compares it with
//   the cursor and flags the slot if they differ. The copy is kept there and
//   not in the slot header because calls nest: the callee's own WP_OUT would
//   overwrite a copy in the header. When nothing can write with the caller's
//   cursor during the call, the compiler sees that the two are equal and the
//   copy and the compare cost nothing.
//
// The constants, defined by the injector before this text:
//
//   WP_NSLOTS          number of slots the host mapped
//   WP_LAUNCH          which launch of the kernel records, counted from 0
//   WP_COUNT_ONLY      defined in the counting build (see below), or else:
//   WP_SLOT_LOG2       K: a slot holds 2^K records
//   WP_SLOT_MASK       2^K - 1, as a literal      (assembly takes no expressions)
//   WP_SLOT_BYTES      16 * 2^K, as a literal
//   WP_WARPS_PER_CTA   warps in one CTA: slot = CTA * this + warp
//
// The counting build
//
//   How many records a warp writes is not known before the kernel has run.
//   So the kernel is first built with WP_COUNT_ONLY: probes add one to the
//   cursor and write nothing, a slot is its header alone, and the slot of a
//   warp is computed from the block size at run time. The host reads the
//   counts and the grid, and the final build gets its constants from them.

#ifndef WP_RECORDER_CUH
#define WP_RECORDER_CUH

#include <cstdint>

#define WP_BASE 0x600000000000        // device address of slot 0
#define WP_LOST_WORD 0x60000000000c   // WP_BASE + 12: the `lost` word of slot 0
#define WP_INERT 0xffffffffu          // the cursor of a thread that does not record

// Header word 0: the state of the slot.
#define WP_STATE_OPEN 1u              // the profiled launch is running
#define WP_STATE_CLOSED 2u            // it has returned
#define WP_FLAG_UNWRAPPED 4u          // stays set: some call was not wrapped (see above)
#define WP_FLAG_STALE 8u              // stays set: a caller wrote while its cursor was handed over
#define WP_FLAGS_ (WP_FLAG_UNWRAPPED | WP_FLAG_STALE)
// Header word 1: the index of the next record, and whether the cursor was handed over.
#define WP_HANDED 0x80000000u

// Tags of the records the recorder writes on its own. A probe's tag is its id.
#define WP_TAG_OPEN 0x40000000u       // entry anchor: time is the global timer, aux the SM
#define WP_TAG_CLOSE 0x08000000u      // exit anchor: time is the global timer, aux the SM
#define WP_TAG_CLOCK 0x10000000u      // follows each anchor: the cycle counter at that moment

#define WP_STR2_(x) #x
#define WP_STR_(x) WP_STR2_(x)

#ifdef WP_COUNT_ONLY
#define WP_HEADER_SHIFT_ 4                               // a slot is its 16-byte header
#define WP_CURSOR_(slot, index) (index)                  // the cursor is the count itself
#define WP_INDEX_(cur) (cur)
#define WP_SLOT_OF_(cur) (::wp::lane0_slot())
#define WP_HAS_ROOM_(cur, n) true
#else
#define WP_HEADER_SHIFT_ (WP_SLOT_LOG2 + 4)
#define WP_CURSOR_(slot, index) (((slot) << WP_SLOT_LOG2) | (index))
#define WP_INDEX_(cur) ((cur) & WP_SLOT_MASK)
#define WP_SLOT_OF_(cur) ((cur) >> WP_SLOT_LOG2)
#define WP_HAS_ROOM_(cur, n) (WP_INDEX_(cur) + (n) <= WP_SLOT_MASK)
static_assert(WP_SLOT_MASK == (1u << WP_SLOT_LOG2) - 1u, "WP_SLOT_MASK must be 2^WP_SLOT_LOG2 - 1");
static_assert(WP_SLOT_BYTES == 16u << WP_SLOT_LOG2, "WP_SLOT_BYTES must be 16 * 2^WP_SLOT_LOG2");
static_assert(WP_SLOT_LOG2 >= 3, "a slot must hold its header and both anchors");
#endif

namespace wp {

// The slot of this thread's warp; WP_INERT for every lane but lane 0, and for
// a warp the host mapped no slot for.
__device__ __forceinline__ uint32_t lane0_slot() {
    const uint32_t thread = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    if ((thread & 31u) != 0u) return WP_INERT;
    const uint32_t cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
#ifdef WP_COUNT_ONLY
    const uint32_t warps_per_cta = (blockDim.x * blockDim.y * blockDim.z + 31u) >> 5;
#else
    const uint32_t warps_per_cta = WP_WARPS_PER_CTA;
#endif
    const uint32_t slot = cta * warps_per_cta + (thread >> 5);
    return slot < WP_NSLOTS ? slot : WP_INERT;
}

// The four header words of a slot. Slot WP_NSLOTS does not exist: its place
// holds the kernel's grid and block size, for the host to read.
__device__ __forceinline__ uint32_t* header(uint32_t slot) {
    return reinterpret_cast<uint32_t*>(WP_BASE + (static_cast<uint64_t>(slot) << WP_HEADER_SHIFT_));
}

// Take the cursor over from the slot header, if the slot is open. If it was
// not handed over, flag the slot: a call to this function was not wrapped.
__device__ __forceinline__ uint32_t take() {
    const uint32_t slot = lane0_slot();
    if (slot == WP_INERT) return WP_INERT;
    uint32_t* h = header(slot);
    const uint32_t state = h[0];
    if ((state & WP_STATE_OPEN) == 0u) return WP_INERT;
    const uint32_t word = h[1];
    if ((word & WP_HANDED) == 0u) h[0] = state | WP_FLAG_UNWRAPPED;
    h[1] = word & ~WP_HANDED;
    return WP_CURSOR_(slot, word & ~WP_HANDED);
}

// Hand the cursor over in the slot header, for whoever records next.
__device__ __forceinline__ void hand_over(uint32_t cur) {
    if (cur != WP_INERT) header(WP_SLOT_OF_(cur))[1] = WP_INDEX_(cur) | WP_HANDED;
}

// Back from a wrapped call: `held` is the cursor as it was handed over, `cur`
// as it is now. If they differ, something wrote with the caller's cursor while
// the callee held it: flag the slot. An inert cursor never changes.
__device__ __forceinline__ void check_held(uint32_t held, uint32_t cur) {
    if (cur != held) {
        uint32_t* h = header(WP_SLOT_OF_(held));
        h[0] = h[0] | WP_FLAG_STALE;
    }
}

// Two records that tie the cycle counter of this warp to wall time and say
// which SM it runs on. Returns the cursor after them.
__device__ __forceinline__ uint32_t anchor(uint32_t cur, uint32_t tag) {
#ifndef WP_COUNT_ONLY
    uint32_t* record = reinterpret_cast<uint32_t*>(WP_BASE) + 4 * static_cast<uint64_t>(cur);
    uint64_t wall, cycles;
    uint32_t sm;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(wall));   // nanoseconds, the same on every SM
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(cycles));     // cycles, per SM
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));            // the SM this warp is on
    record[0] = static_cast<uint32_t>(wall);
    record[1] = static_cast<uint32_t>(wall >> 32);
    record[2] = tag;
    record[3] = sm;
    record[4] = static_cast<uint32_t>(cycles);
    record[5] = static_cast<uint32_t>(cycles >> 32);
    record[6] = WP_TAG_CLOCK;
    record[7] = 0;
#endif
    return cur + 2;
}

// In a function that holds probes or leads to them: take the cursor over on
// entry, hand it back on every way out.
struct Scope {
    uint32_t cur;
    uint32_t held = WP_INERT;   // the cursor as WP_OUT handed it over
    __device__ __forceinline__ Scope() : cur(take()) {}
    __device__ __forceinline__ ~Scope() { hand_over(cur); }
    __device__ __forceinline__ void out() { held = cur; hand_over(cur); }
    __device__ __forceinline__ void in() { check_held(held, cur); cur = take(); }
};

// In the entry function of the profiled kernel: open the slot on entry, if
// this is the launch to record, and close it on every way out.
struct KernelScope {
    uint32_t cur;
    uint32_t held = WP_INERT;   // the cursor as WP_OUT handed it over
    __device__ __forceinline__ KernelScope() : cur(WP_INERT) {
        const uint32_t slot = lane0_slot();
        if (slot == WP_INERT) return;
        uint32_t* h = header(slot);
        // Launches of this kernel this warp has seen since the host last cleared the
        // buffer: the host clears it before the call it wants recorded.
        const uint32_t launch = h[2];
        h[2] = launch + 1;
        if (launch != WP_LAUNCH) return;
        if (slot == 0) {
            uint32_t* info = header(WP_NSLOTS);
            info[0] = gridDim.x, info[1] = gridDim.y, info[2] = gridDim.z;
            info[3] = blockDim.x, info[4] = blockDim.y, info[5] = blockDim.z;
        }
        h[3] = 0;
        cur = anchor(WP_CURSOR_(slot, 1), WP_TAG_OPEN);
        h[1] = WP_INDEX_(cur);   // held by this function: not handed over
        h[0] = WP_STATE_OPEN;
    }
    __device__ __forceinline__ ~KernelScope() {
        if (cur == WP_INERT) return;
        uint32_t* h = header(WP_SLOT_OF_(cur));
        if (WP_HAS_ROOM_(cur, 2)) cur = anchor(cur, WP_TAG_CLOSE);
        else h[3] += 2;   // the slot is full: the exit anchor is lost too
        h[1] = WP_INDEX_(cur);
        h[0] = WP_STATE_CLOSED | (h[0] & WP_FLAGS_);
    }
    __device__ __forceinline__ void out() { held = cur; hand_over(cur); }
    __device__ __forceinline__ void in() { check_held(held, cur); cur = take(); }
};

}  // namespace wp

#define WP_KERNEL_SCOPE() ::wp::KernelScope wp_s
#define WP_SCOPE() ::wp::Scope wp_s
#define WP_OUT() wp_s.out()
#define WP_IN() wp_s.in()

#ifdef WP_COUNT_ONLY

// Counting build: a probe is one more record the final build will write.
#define WP_REC(ID) (wp_s.cur += (wp_s.cur != WP_INERT) ? 1u : 0u)
#define WP_REC_SLOT(ID, EXPR) WP_REC(ID)

#else

// One record: one clock read, one 16-byte store. The whole probe is a single
// block of assembly so that the compiler cannot move anything in between, and
// the id is a literal in the store, so that a probe can be found in the
// disassembly by its id.
//
// Operand %0 is the cursor (read and written); AUX is "0", or "%1" for the
// value WP_REC_SLOT records. The fast path is the part up to `bra WP_DONE`.
#define WP_PROBE_(ID, AUX, ...)                                                                    \
    asm volatile(                                                                                  \
        "{\n\t"                                                  /* registers below are local   */ \
        ".reg .pred %%p;\n\t"                                    /* a condition                 */ \
        ".reg .u32 %%n, %%lo, %%hi;\n\t"                         /* index; clock halves         */ \
        ".reg .u64 %%a, %%t;\n\t"                                /* address; clock              */ \
        "add.u32 %%n, %0, 1;\n\t"                                /* index after this record ... */ \
        "and.b32 %%n, %%n, " WP_STR_(WP_SLOT_MASK) ";\n\t"       /* ... wraps to 0 when the     */ \
        "setp.eq.u32 %%p, %%n, 0;\n\t"                           /* slot is full or the cursor  */ \
        "@%%p bra WP_FULL_%=;\n\t"                               /* is inert: write nothing     */ \
        "mul.wide.u32 %%a, %0, 16;\n\t"                          /* byte offset of the record   */ \
        "add.u64 %%a, %%a, " WP_STR_(WP_BASE) ";\n\t"            /* its address                 */ \
        "mov.u64 %%t, %%clock64;\n\t"                            /* the clock read              */ \
        "mov.b64 {%%lo, %%hi}, %%t;\n\t"                         /* as two 32-bit halves        */ \
        "st.global.cs.v4.u32 [%%a], {%%lo, %%hi, " WP_STR_(ID) ", " AUX "};\n\t" /* the store   */ \
        "add.u32 %0, %0, 1;\n\t"                                 /* advance the cursor          */ \
        "bra WP_DONE_%=;\n\t"                                    /* end of the fast path        */ \
        "WP_FULL_%=:\n\t"                                        /* full, or inert:             */ \
        "setp.eq.u32 %%p, %0, 0xffffffff;\n\t"                   /* inert: nothing was lost,    */ \
        "@%%p bra WP_DONE_%=;\n\t"                               /* nothing to count            */ \
        "shr.u32 %%n, %0, " WP_STR_(WP_SLOT_LOG2) ";\n\t"        /* full: which slot            */ \
        "mul.wide.u32 %%a, %%n, " WP_STR_(WP_SLOT_BYTES) ";\n\t" /* its byte offset             */ \
        "add.u64 %%a, %%a, " WP_STR_(WP_LOST_WORD) ";\n\t"       /* address of its `lost` word  */ \
        "ld.global.u32 %%lo, [%%a];\n\t"                         /* only lane 0 of this warp    */ \
        "add.u32 %%lo, %%lo, 1;\n\t"                             /* writes it, so a plain add   */ \
        "st.global.u32 [%%a], %%lo;\n\t"                         /* is enough: one more lost    */ \
        "WP_DONE_%=:\n\t"                                        /* done                        */ \
        "}"                                                      /* end of the local registers  */ \
        __VA_ARGS__)

#define WP_REC(ID) WP_PROBE_(ID, "0", : "+r"(wp_s.cur))
#define WP_REC_SLOT(ID, EXPR) \
    WP_PROBE_(ID, "%1", : "+r"(wp_s.cur) : "r"(static_cast<uint32_t>(EXPR)))

#endif  // WP_COUNT_ONLY

#endif  // WP_RECORDER_CUH
