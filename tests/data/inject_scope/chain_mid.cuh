// The middle of the chain: no probes of its own. Lines are found by tag.
#include "chain_leaf.cuh"

__device__ void middle(int n) {
    helper(n);                          // middle_first
    if (n > 0) {                        // middle_if
        leaf(n);                        // call_leaf
    }                                   // middle_if_end
}
