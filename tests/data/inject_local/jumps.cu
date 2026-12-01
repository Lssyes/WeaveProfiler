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

int jumps_in(int n) {
    helper(0);                         // in_before
again:                                 // in_label
    helper(1);
    helper(2);                         // in_after
    if (n-- > 0) goto again;           // in_goto
    switch (n) {
        case 1:                        // in_case
            helper(3);                 // in_case_body
        default:
            helper(4);
    }
    return n;
}
