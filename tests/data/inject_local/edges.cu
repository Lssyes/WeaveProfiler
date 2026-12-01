// Hand-written cases: lines that belong to the statement below them, and
// places where a new line cannot be inserted. Lines are found by their tag.
void helper(int);
#define UNROLL _Pragma("unroll")
#define UNROLL_N(n) _Pragma("unroll")
#define IF_LEADER if (lane == 0)
#define EACH(i, n) for (int i = 0; i < n; i++)

void prefixes(int n, int lane) {
    int x = 0;                          // p_decl
    UNROLL
    for (int i = 0; i < n; i++) {       // bare_for_begin
        x += i;                         // bare_for_body
    }                                   // bare_for_end
    IF_LEADER
    helper(x);                          // after_if_macro
    UNROLL_N(4)
    for (int i = 0; i < n; i++) {       // call_for_begin
        x += i;
    }                                   // call_for_end
    helper(x);                          // before_pragma
    #pragma unroll
    for (int i = 0; i < n; i++) {       // pragma_for_begin
        x += i;
    }                                   // pragma_for_end
    UNROLL                              // a comment after the macro name

    // and a comment line between it and its loop
    for (int i = 0; i < n; i++) x += i; // far_prefix_for
}

void comments(int n) {
    helper(0); /* a comment that goes on
    to the next line */ helper(1);      // after_comment_tail
    helper(2);                          // plain_between
    helper(3); /* a comment that
    ends on the next line */
    helper(4);                          // after_comment_end
    helper(5); \
    helper(6);                          // after_backslash
    helper(7);                          // last
}

void with_local_class(int n) {
    struct Local {
        void method(int a) {
            helper(a);                  // in_local_method
        }
    };
    Local local;
    local.method(n);                    // call_local_method
}

void loop_around_macro_loop(int n) {
    for (int k = 0; k < n; k++) {       // real_loop_begin
        EACH(i, n) {
            helper(i);                  // in_macro_loop
        }
    }                                   // real_loop_end
}

void more_prefixes(int n) {
    int y = 0;                          // more_decl
    _Pragma("unroll")
    for (int i = 0; i < n; i++) {       // op_pragma_for_begin
        y += i;
    }                                   // op_pragma_for_end
    unroll_hint()
    for (int i = 0; i < n; i++) {       // lower_for_begin
        y += i;
    }                                   // lower_for_end
    __UNROLL
    for (int i = 0; i < n; i++) {       // under_for_begin
        y += i;
    }                                   // under_for_end
    helper(y);                          // before_note
    /* a comment
    NOTE
    goes on */
    helper(1);                          // after_note
    const char* s = R"(
STRING_LINE
)";
    helper(2);                          // after_raw
}

void call_line_as_body(int lane, int n) {
    if (lane == 0)
        trace_event()                   // if_body_call
    helper(lane);                       // after_if_body_call
    for (int i = 0; i < n; i++)
        trace_event()
    helper(n);                          // after_for_body_call
    while (n > 0)
        trace_event()
    helper(n);                          // after_while_body_call
    if (lane == 0)
        helper(0);
    else
        trace_event()
    helper(1);                          // after_else_body_call
    if (lane == 0)                      // macro_body_if
        TRACE_EVENT()
    helper(2);                          // after_if_body_macro
    if (lane == 0) {
        trace_event()
    }
    helper(3);                          // after_braced_call
}
