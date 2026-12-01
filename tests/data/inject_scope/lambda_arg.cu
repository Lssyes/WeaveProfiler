// A lambda handed to a probed function, with a probe of the caller inside it.
void helper(int);

template <typename F>
__device__ void run_with(int n, F body) {
    helper(n);                          // run_work
    body();
}

__global__ void k_lambda_arg(int n) {
    run_with(n, [&]() {                 // call_begin
        helper(n);                      // inside_lambda
    });                                 // call_end
}
