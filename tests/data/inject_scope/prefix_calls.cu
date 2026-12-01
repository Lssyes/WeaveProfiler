// A call inside a macro written on a line of its own, with no semicolon.
void helper(int);
#define DG_CHECK(x) do { if (!(x)) __trap(); } while (0)

__device__ int leaf(int n) {
    helper(n);                          // leaf_work
    return n;
}

__global__ void k_both(int n) {
    DG_CHECK(leaf(n))                   // in_macro_line
    leaf(n);                            // visible_call
}

__global__ void k_only(int n) {
    DG_CHECK(leaf(n))                   // only_in_macro_line
    helper(n);
}
