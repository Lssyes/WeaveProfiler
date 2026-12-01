// The probed end of the chain. Lines are found by tag.
void helper(int);

__device__ void leaf(int n) {
    helper(n);                          // leaf_work
}
