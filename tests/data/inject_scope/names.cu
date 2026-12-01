// Probed functions that are found by name in different spellings.
void helper(int);

template <typename T>
__device__ void tstage(T v) {
    helper(v);                          // tstage_work
}

namespace ns {
__device__ void nstage(int n) {
    helper(n);                          // nstage_work
}
}  // namespace ns

__device__ void over(int n) {
    helper(n);                          // over_int_work
}

__device__ void over(float f) {
    helper(0);                          // over_float_body
}

struct Box {
    __device__ void mstage(int n) {
        helper(n);                      // mstage_work
    }
};

__global__ void k_names(int n) {
    Box box;
    tstage<int>(n);                     // call_template_args
    tstage(n);                          // call_template_deduced
    ns::nstage(n);                      // call_qualified
    over(n);                            // call_over_int
    over(1.0f);                         // call_over_float
    box.mstage(n);                      // call_member
}
