// Calls the tool cannot see: through a pointer, and from inside a macro.
void helper(int);
#define CALL_VIA_MACRO(n) by_macro(n)

__device__ void by_pointer(int n) {
    helper(n);                          // pointer_work
}

__device__ void by_macro(int n) {
    helper(n);                          // macro_work
}

__device__ void both_ways(int n) {
    helper(n);                          // both_work
}

__global__ void k_hidden(int n) {
    void (*fp)(int) = &by_pointer;
    fp(n);                              // call_pointer
    CALL_VIA_MACRO(n);                  // call_macro
    void (*fq)(int) = &both_ways;
    both_ways(n);                       // call_seen
    fq(n);                              // call_unseen
}
