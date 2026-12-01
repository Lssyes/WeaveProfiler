// Function bodies wrapped in #if, as real kernels have them.
void helper(int);

__device__ void one_branch(int n) {
#if defined(ARCH_OK)
    int setup = n;                      // one_setup
    if (n > 0) {                        // one_first_with_probe
        helper(setup);                  // one_work
    }
    helper(n);                          // one_tail
#endif
}

__device__ void two_branches(int n) {
    int before = n;                     // two_before
#if defined(FAST)                       // two_if
    helper(before);                     // two_fast_work
#else
    helper(before + 1);                 // two_slow_work
#endif
}

__global__ void k_wrapped(int n) {
#if defined(ARCH_OK)
    one_branch(n);                      // call_one_branch
    two_branches(n);                    // call_two_branches
#endif
}

__global__ void k_one_line(int n) { one_branch(n); }   // one_line_body

__global__ void k_tight(int n) { if (n > 0) {          // tight_head
        helper(n);                      // tight_work
    } }
