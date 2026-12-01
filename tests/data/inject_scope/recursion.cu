// Recursion, direct and through another function.
void helper(int);

__device__ void rec(int n) {
    helper(n);                          // rec_work
    if (n > 0) {
        rec(n - 1);
    }
}

__global__ void k_rec(int n) {
    rec(n);
}

__device__ void pong(int n);

__device__ void ping(int n) {
    helper(n);                          // ping_work
    if (n > 0) {
        pong(n - 1);
    }
}

__device__ void pong(int n) {
    ping(n);
}

__global__ void k_ping(int n) {
    ping(n);
}
