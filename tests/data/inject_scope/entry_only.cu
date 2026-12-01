// The kernel holds its own probes; nothing is called. Lines are found by tag.
void helper(int);

__global__ void k_entry_only(int n) {
    int x = n;                          // setup
    #pragma unroll
    for (int i = 0; i < n; i++) {       // loop_begin
        helper(i);                      // work
    }                                   // loop_end
    helper(x);                          // tail
}
