// Hand-written cases for placing probes inside one function.
// Tests find lines by the tag in the trailing comment, never by number.
void helper(int);                     // toplevel

void plain(int n, int* out) {
    int acc = 0;                      // decl
    helper(acc);                      // call
    acc += 1;                         // add
    #pragma unroll
    for (int i = 0; i < n; i++) {     // for_begin
        acc += i;                     // body_first
        helper(i);                    // body_last
    }                                 // for_end
    while (acc > 0) {                 // while_begin
        for (int j = 0; j < 2; j++) { // inner_begin
            helper(j);                // innermost
        }                             // inner_end
        acc -= 1;                     // while_tail
    }                                 // while_end
    out[0] = acc; out[1] = n;         // two_on_line
    helper(n +                        // split_begin
           acc);                      // split_end
    if (n > 0)                        // if_head
        helper(1);                    // unbraced
    if constexpr (sizeof(int) == 4) { // constexpr_begin
        helper(4);                    // constexpr_body
    }                                 // constexpr_end
    // a comment on its own line      // comment_only

    helper(9);                        // last
}
