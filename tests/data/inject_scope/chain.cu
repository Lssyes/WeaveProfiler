// The kernel reaches the probed function through one that has no probes,
// defined in another file. Lines are found by tag.
#include "chain_mid.cuh"

__global__ void k_chain(int n) {
    middle(n);                          // call_middle
}
