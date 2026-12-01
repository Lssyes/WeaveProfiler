/* The C core of the run-once helper (UI 1.1, 1.3, 1.5): what runs inside the
 * tested process, around the agent's `call`.
 *
 * Responsible for: a current CUDA context and which device it is on; the
 * record buffer at the recorder's fixed device address (map, clear, read
 * back, unmap); waiting for the device; copying an output to the host; the
 * markers a collector can limit itself to.
 * Not responsible for: what to do when (the Python layer reads that from the
 * engine's plan); starting the process or the collector (runner, capture).
 *
 * The driver library is opened when the helper starts, not linked: building
 * this file needs a C compiler and cuda.h, nothing else. Every function
 * returns 0, or a CUresult with a sentence about it in wp_error().
 *
 * Why the buffer's address range is reserved in whole GiB, 1 GiB aligned: the
 * address passed to cuMemAddressReserve is only a hint. Measured on H20 (driver
 * of CUDA 13.3): a reservation of 8 MiB or less with alignment 0 or 2 MiB was
 * put somewhere else, and 32 MiB and more landed on the hint (with torch 2.15).
 * With 1 GiB alignment a 2 MiB reservation still landed elsewhere in 12 of 40
 * processes holding torch 2.12's tensors, although nothing was mapped near the
 * hint; reserving 1 GiB landed on it in 20 of 20, as did 2 MiB without torch.
 * So the range reserved is a whole number of GiB, and only the buffer's own size
 * is backed by memory and mapped: the rest is address space, which costs
 * nothing. The fixed address is a multiple of 1 GiB. */

#include <cuda.h>
#include <cudaProfiler.h> /* cuProfilerStart, cuProfilerStop */
#include <dlfcn.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

/* Must equal WP_BASE in recorders/cuda_cpp/wp_recorder.cuh; a test compares the two. */
#define WP_BASE 0x600000000000ULL
#define WP_ALIGN (1ULL << 30)

#define WP_STR(x) #x
#define WP_NAME(x) WP_STR(x) /* the exported symbol: cuda.h maps some names to a _v2 */

static char g_error[512];
static void* g_driver;
static CUdeviceptr g_buffer;
static size_t g_size;    /* backed by memory and mapped */
static size_t g_span;    /* reserved: g_size rounded up to whole GiB */
static CUmemGenericAllocationHandle g_handle;

#define WP_FUNCTIONS(X)                                                                      \
    X(cuInit) X(cuGetErrorName) X(cuGetErrorString) X(cuCtxGetCurrent) X(cuCtxSetCurrent)    \
    X(cuCtxGetDevice) X(cuCtxSynchronize) X(cuDeviceGet) X(cuDevicePrimaryCtxRetain)          \
    X(cuDeviceGetUuid) X(cuDeviceGetPCIBusId) X(cuMemGetAllocationGranularity)                \
    X(cuMemAddressReserve) X(cuMemAddressFree) X(cuMemCreate) X(cuMemRelease) X(cuMemMap)     \
    X(cuMemUnmap) X(cuMemSetAccess) X(cuMemsetD8) X(cuMemcpyDtoH) X(cuProfilerStart)          \
    X(cuProfilerStop)

#define WP_POINTER(f) static __typeof__(&f) p_##f;
WP_FUNCTIONS(WP_POINTER)

/* Keep a sentence about a failure for wp_error(); returns the code it was given. */
static int fail(CUresult code, const char* format, ...) {
    const char* name = "";
    /* Only for an error of the driver, and only once it is open: while wp_open is
     * still loading it, the library may already be closed again. */
    if (code != CUDA_SUCCESS && g_driver) p_cuGetErrorName(code, &name);
    va_list args;
    va_start(args, format);
    int n = vsnprintf(g_error, sizeof g_error, format, args);
    va_end(args);
    if (n >= 0 && (size_t)n < sizeof g_error && code != CUDA_SUCCESS)
        snprintf(g_error + n, sizeof g_error - n, " (%s)", name ? name : "?");
    return code == CUDA_SUCCESS ? -1 : (int)code;
}

#define WP_CHECK(call, ...)                          \
    do {                                             \
        CUresult wp_r_ = (call);                     \
        if (wp_r_ != CUDA_SUCCESS) return fail(wp_r_, __VA_ARGS__); \
    } while (0)

const char* wp_error(void) { return g_error; }

unsigned long long wp_base(void) { return WP_BASE; }

/* Open the driver and make sure a context is current; say which device it is on.
 * With no context yet (torch not initialised), the first device's primary
 * context is made current: the one torch would use, so the two share it. */
int wp_open(int* ordinal, char uuid[33], char bus[32]) {
    if (!g_driver) {
        /* Kept only once every function is found: after a failure the next
         * call tries again instead of calling a missing function. */
        void* driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!driver) return fail(CUDA_SUCCESS, "cannot open libcuda.so.1: %s", dlerror());
#define WP_LOAD(f)                                                                       \
        p_##f = (__typeof__(&f))dlsym(driver, WP_NAME(f));                               \
        if (!p_##f) {                                                                    \
            dlclose(driver);                                                             \
            return fail(CUDA_SUCCESS, "libcuda.so.1 has no %s", WP_NAME(f));             \
        }
        WP_FUNCTIONS(WP_LOAD)
        g_driver = driver;
    }
    WP_CHECK(p_cuInit(0), "cuInit failed");
    CUcontext context = NULL;
    WP_CHECK(p_cuCtxGetCurrent(&context), "cannot ask for the current context");
    if (!context) {
        CUdevice first;
        WP_CHECK(p_cuDeviceGet(&first, 0), "no CUDA device");
        WP_CHECK(p_cuDevicePrimaryCtxRetain(&context, first), "cannot get the device's context");
        WP_CHECK(p_cuCtxSetCurrent(context), "cannot make the device's context current");
    }
    CUdevice device;
    WP_CHECK(p_cuCtxGetDevice(&device), "cannot ask which device the context is on");
    CUuuid id;
    WP_CHECK(p_cuDeviceGetUuid(&id, device), "cannot read the device's UUID");
    for (int i = 0; i < 16; ++i) snprintf(uuid + 2 * i, 3, "%02x", (unsigned char)id.bytes[i]);
    WP_CHECK(p_cuDeviceGetPCIBusId(bus, 32, device), "cannot read the device's PCI bus id");
    *ordinal = (int)device;
    return 0;
}

/* Wait for the device. An error left by an earlier launch shows up here. */
#define WP_OPENED() \
    if (!g_driver) return fail(CUDA_SUCCESS, "the driver is not open: wp_open has not succeeded")

int wp_sync(void) {
    WP_OPENED();
    WP_CHECK(p_cuCtxSynchronize(), "the device reported an error");
    return 0;
}

/* Map `bytes` of device memory at the fixed address and clear it. Never
 * anywhere else: the instrumented kernel has the address compiled in. */
int wp_map(unsigned long long bytes) {
    WP_OPENED();
    if (g_buffer) return fail(CUDA_SUCCESS, "the record buffer is already mapped");
    CUdevice device;
    WP_CHECK(p_cuCtxGetDevice(&device), "no current context");
    CUmemAllocationProp prop;
    memset(&prop, 0, sizeof prop);
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = (int)device;
    size_t granularity = 0;
    WP_CHECK(p_cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
             "cannot ask for the allocation granularity");
    size_t size = (size_t)((bytes + granularity - 1) / granularity * granularity);
    size_t span = (size_t)((size + WP_ALIGN - 1) / WP_ALIGN * WP_ALIGN);
    CUdeviceptr got = 0;
    CUresult r = p_cuMemAddressReserve(&got, span, WP_ALIGN, (CUdeviceptr)WP_BASE, 0);
    if (r != CUDA_SUCCESS)
        return fail(r, "cannot reserve %llu bytes of device addresses for the record buffer",
                    (unsigned long long)span);
    if (got != (CUdeviceptr)WP_BASE) {
        p_cuMemAddressFree(got, span);
        return fail(CUDA_ERROR_INVALID_VALUE,
                    "the record buffer must be at device address 0x%llx, but %llu bytes could not be "
                    "reserved there (the driver offered 0x%llx): something else in this process "
                    "already uses that address range",
                    WP_BASE, (unsigned long long)span, (unsigned long long)got);
    }
    r = p_cuMemCreate(&g_handle, size, &prop, 0);
    if (r != CUDA_SUCCESS) {
        p_cuMemAddressFree(got, span);
        return fail(r, "cannot allocate %llu bytes of device memory for the record buffer",
                    (unsigned long long)size);
    }
    g_buffer = got;
    g_size = size;
    g_span = span;
    WP_CHECK(p_cuMemMap(g_buffer, g_size, 0, g_handle, 0), "cannot map the record buffer");
    CUmemAccessDesc access;
    memset(&access, 0, sizeof access);
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    WP_CHECK(p_cuMemSetAccess(g_buffer, g_size, &access, 1), "cannot give access to the record buffer");
    WP_CHECK(p_cuMemsetD8(g_buffer, 0, g_size), "cannot clear the record buffer");
    return 0;
}

/* Clear the whole buffer: the recorder counts launches from the last clear. */
int wp_zero(void) {
    if (!g_buffer) return fail(CUDA_SUCCESS, "no record buffer is mapped");
    WP_CHECK(p_cuMemsetD8(g_buffer, 0, g_size), "cannot clear the record buffer");
    return 0;
}

int wp_read(void* host, unsigned long long offset, unsigned long long bytes) {
    if (!g_buffer || offset + bytes > g_size) return fail(CUDA_SUCCESS, "read outside the record buffer");
    WP_CHECK(p_cuMemcpyDtoH(host, g_buffer + offset, (size_t)bytes), "cannot read the record buffer");
    return 0;
}

/* Copy `bytes` from a device address the program owns (an output) to the host. */
int wp_copy(void* host, unsigned long long device, unsigned long long bytes) {
    WP_OPENED();
    WP_CHECK(p_cuMemcpyDtoH(host, (CUdeviceptr)device, (size_t)bytes), "cannot copy an output to the host");
    return 0;
}

/* Start (1) or stop (0) the range a collector started with a profiler-API
 * capture range records. Without a collector these do nothing. */
int wp_mark(int start) {
    WP_OPENED();
    if (start) WP_CHECK(p_cuProfilerStart(), "cannot start the profiler range");
    else WP_CHECK(p_cuProfilerStop(), "cannot stop the profiler range");
    return 0;
}

int wp_unmap(void) {
    if (!g_buffer) return 0;
    WP_CHECK(p_cuMemUnmap(g_buffer, g_size), "cannot unmap the record buffer");
    WP_CHECK(p_cuMemRelease(g_handle), "cannot release the record buffer");
    WP_CHECK(p_cuMemAddressFree(g_buffer, g_span), "cannot free the record buffer's address range");
    g_buffer = 0;
    g_size = 0;
    g_span = 0;
    return 0;
}
