// Hand-written cases: probes and #if. Lines are found by their tag.
void helper(int);

void branches(int n) {
    helper(0);          // before_if
#if defined(FAST)       // if_line
    helper(1);          // fast_first
    helper(2);          // fast_last
#else                   // else_line
    helper(3);          // slow_first
#  if defined(DEEP)     // deep_if
    helper(4);          // deep_body
#  else                 // deep_else
    helper(5);          // deep_other
#  endif                // deep_endif
    helper(6);          // slow_last
#endif                  // endif_line
    helper(7);          // after_if
}

void whole_body(int n) {
#if defined(FAST)       // wrap_if
    helper(n);          // wrapped_first
    helper(n + 1);      // wrapped_last
#endif                  // wrap_endif
}

#ifndef GUARD
void inside_guard(int n) {
    helper(n);          // guarded
}
#endif
