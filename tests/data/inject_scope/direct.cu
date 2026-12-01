// The kernel calls a probed function directly, twice. Lines are found by tag.
void helper(int);

__device__ void stage(int n) {
    int y = n + 1;                      // stage_setup
    helper(y);                          // stage_work
}

__global__ void k_direct(int n) {
    helper(0);                          // before_calls
    stage(n);                           // call_one
    helper(1);                          // between_calls
    stage(n +                           // call_two_begin
          1);                           // call_two_end
}

__global__ void k_other(int n) {
    stage(n);                           // other_kernel_call
}
