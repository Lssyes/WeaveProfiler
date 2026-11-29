// Calls to a probed function that stand as statements of their own.
void helper(int);

__device__ int ready(int n) {
    helper(n);                          // ready_work
    return n;
}

__global__ void k_expr_ok(int n) {
    ready(n);                           // plain
    int v = ready(n) + 1;               // in_declaration
    v = ready(v);                       // in_assignment
    helper(ready(v));                   // as_argument
    auto later = [&](int a) {
        ready(a);                       // in_ref_lambda
    };
    later(v);
}
