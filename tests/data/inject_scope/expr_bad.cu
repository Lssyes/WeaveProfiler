// Calls to a probed function that are part of a larger statement.
void helper(int);

__device__ int ready(int n) {
    helper(n);                          // ready_work
    return n;
}

__global__ int k_expr_bad(int n) {
    if (ready(n)) {                     // in_if
        helper(1);
    }
    while (ready(n)) {                  // in_while
        n--;
    }
    for (int i = 0; i < n; i++)
        ready(i);                       // unbraced_body
    auto copy = [=](int a) {
        ready(a);                       // in_value_lambda
    };
    copy(n);
    helper(1); ready(n);                // shares_line
    return ready(n);                    // in_return
}
