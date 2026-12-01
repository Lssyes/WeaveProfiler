// Recording opens in a function other than the launched one: a class's
// operator() run by a generic kernel, the way CUTLASS 3 kernels are written.
void helper(int);

template <class Op>
__global__ void device_kernel(int n) {
    Op op;
    op(n);                              // launch_runs_op
}

__device__ void leaf(int n) {
    helper(n);                          // leaf_work
}

struct GemmKernel {
    int unused;                         // not_a_function
    __device__ void operator()(int n) { // op_head
        helper(n);                      // op_first
        leaf(n);                        // op_calls_leaf
        helper(n + 1);                  // op_work
    }
};

__device__ void named_entry(int n) {    // named_head
    helper(n);                          // named_first
    leaf(n);                            // named_calls_leaf
}

__global__ void runs_named(int n) {
    named_entry(n);
}
