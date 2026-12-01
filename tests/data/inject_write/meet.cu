#pragma once
// Things meet on the same lines: a scope object, a probe and the save of a
// wrapped call in front of one line; a probe shared by two declarations; a
// probe that records a value; a wrapped call that spans two lines.
void helper(int);

__device__ void leaf(int n) {
    helper(n);                          // leaf_work
}

__global__ void k(int n, int stage) {
    leaf(n);                            // first_call
    helper(stage);                      // issue_here
    helper(n);                          // wait_here
    leaf(
        n);                             // split_call_end
}
