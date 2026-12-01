// Hand-written cases: code after which the parser no longer knows which
// block a line is in. Every probe in these functions is refused.
void helper(int);

void split_braces(int n) {
    helper(0);                         // before_split
#if defined(A)
    if (n > 1) {
#else                                  // stray_else
    if (n > 2) {
#endif
        helper(1);                     // shared_body
    }
    helper(2);                         // after_split
}

void macro_else(int n) {
    helper(3);                         // before_macro_else
    constexpr_if (n) { helper(4); } else { helper(5); }
    helper(6);                         // after_macro_else
}

void untouched(int n) {
    helper(7);                         // later_function
}

void buried(int n) {
    helper(8);                         // buried_first
    if (n) {
        while (n) {
#else
            n--;
        }
    }
    helper(9);                         // buried_last
}
