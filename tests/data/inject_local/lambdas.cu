// Hand-written cases: probes inside lambdas. Lines are found by their tag.
void helper(int);

void lambdas(int n) {
    auto by_ref = [&](int a) {         // ref_begin
        helper(a);                     // ref_body
    };                                 // ref_end
    auto by_value = [=](int a) {
        helper(a + n);                 // value_body
    };
    auto named = [&n](int a) {
        helper(a + n);                 // named_body
    };
    auto none = [](int a) {
        helper(a);                     // none_body
    };
    auto outer = [&](int a) {
        auto inner = [&, a](int b) {
            helper(a + b);             // nested_body
        };
        auto bad = [=](int b) {
            auto deep = [&](int c) {
                helper(b + c);         // under_value_body
            };
            deep(b);
        };
        inner(a);
        bad(a);
    };
    for (int i = 0; i < n; i++) {      // loop_begin
        auto in_loop = [&](int a) {
            helper(a);                 // in_loop_body
        };
        in_loop(i);                    // in_loop_call
    }                                  // loop_end
    by_ref(n);
}
