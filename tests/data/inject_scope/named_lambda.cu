// A lambda that records, defined first and handed to a probed function by name.
void helper(int);
template <typename F> struct Box { F f; };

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

// Other ways to keep a lambda that records under a name: each is refused.
__global__ void k_const_ref(int n) {
    const auto& body = [&]() {
        helper(n);                      // in_const_ref
    };
    run_with(n, body);                  // pass_const_ref
}

__global__ void k_forwarding_ref(int n) {
    auto&& body = [&]() {
        helper(n);                      // in_forwarding_ref
    };
    run_with(n, body);                  // pass_forwarding_ref
}

__global__ void k_braces(int n) {
    auto body{[&]() {
        helper(n);                      // in_braces
    }};
    run_with(n, body);                  // pass_braces
}

__global__ void k_parentheses(int n) {
    auto body([&]() {
        helper(n);                      // in_parentheses
    });
    run_with(n, body);                  // pass_parentheses
}

__global__ void k_through(int n) {
    auto inner = [&]() {
        helper(n);                      // in_through
    };
    auto outer = [&]() { inner(); };
    run_with(n, outer);                 // pass_through
}

__global__ void k_assigned(int n) {
    nvstd::function<void()> body;
    body = [&]() {
        helper(n);                      // in_assigned
    };
    run_with(n, body);                  // pass_assigned
}

__global__ void k_copied(int n) {
    auto body = [&]() {
        helper(n);                      // in_copied
    };
    auto other = body;
    run_with(n, other);                 // pass_copied
}

__global__ void k_member(int n) {
    Box<int> box;
    box.f = [&]() {
        helper(n);                      // in_member
    };
    run_with(n, box);                   // pass_member
}

// A lambda that records, kept where no name can be followed: every wrapped
// statement of the function is refused.
__global__ void k_loose(int n) {
    (void)[&]() {
        helper(n);                      // in_loose
    };
    run_with(n, [&]() {});              // pass_loose
}

// The value a lambda returns does not hold the lambda, and the index of an
// element assigned to is not a holder.
__global__ void k_result(int n, int i) {
    auto body = [&]() {
        helper(n);                      // in_result
        return 1;
    };
    int r[2];
    r[i] = body();
    run_with(n, i);                     // pass_result
}
