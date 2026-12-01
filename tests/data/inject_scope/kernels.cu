// Finding the kernel: defined twice, or not at all.
void helper(int);

__global__ void k_twice(int n) {        // twice_first
    helper(n);                          // twice_work
}

__global__ void k_twice(float f) {      // twice_second
    helper(0);
}
