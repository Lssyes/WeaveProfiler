// Hand-written cases: statements that leave a range early. Lines by tag.
void helper(int);

int jumps(int n) {
    for (int i = 0; i < n; i++) {      // loop_begin
        if (i == 3) break;             // break_line
        if (i == 1) continue;          // continue_line
        helper(i);                     // loop_work
    }                                  // loop_end
    if (n < 0) return -1;              // return_line
    switch (n) {                       // switch_begin
        case 1: helper(1); break;      // case_one
        default: break;                // case_default
    }                                  // switch_end
retry:                                 // label_line
    helper(n);                         // after_label
    if (n == 7) goto retry;            // goto_line
    auto f = [&](int a) { if (a) return; helper(a); };   // lambda_line
    f(n);                              // call_lambda
    return n;                          // final_return
}
