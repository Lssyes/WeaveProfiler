// A lambda that records, defined first and handed to a probed function by name.
void helper(int);

__device__ void probed(int n) {
    helper(n);                          // probed_work
}

template <typename F>
__device__ void run_with(int n, F body) {
    helper(n);                          // run_work
    body();
}

__global__ void k_named_probe(int n) {
    auto body = [&]() {                 // body_begin
        helper(n);                      // in_body
    };
    run_with(n, body);                  // pass_body
}

__global__ void k_named_call(int n) {
    auto body = [&]() {
        probed(n);                      // call_in_body
    };
    run_with(n, body);                  // pass_calling_body
}

__global__ void k_named_called_here(int n) {
    auto body = [&]() {
        helper(n);                      // in_local_body
    };
    body();                             // call_body_here
    run_with(n, [&]() {});              // pass_empty
}
