// Hand-written cases: code the parser reads only in part, but whose braces
// it still follows. Probes stay legal next to these. Lines are found by tag.
void helper(int);
#define DEVICE __device__ __forceinline__
#define EACH(i, n) for (int i = 0; i < n; i++)
#define TWICE(x) do { x; \
                      x; } while (0)   // macro_body

template <int N>
DEVICE void macro_header(int n) {
    helper(n);                         // after_macro_header
}

__device__ __forceinline__ void two_macros(int n) {
    helper(n);                         // after_two_macros
}

void local_errors(int n) {
    helper(0);                         // first
    STATIC_CHECK(n > 0, "msg")         // no_semicolon
    helper(1);                         // after_no_semicolon
    asm volatile("x" : "=l"(n) : : "memory", ::: );   // odd_asm
    helper(2);                         // after_odd_asm
    EACH(i, n) {                       // macro_loop_begin
        helper(i);                     // macro_loop_body
        if (i == 3) break;             // macro_loop_break
    }                                  // macro_loop_end
    helper(3);                         // last
}
