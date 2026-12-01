/* Stand-in for the few declarations of cuda.h that wp_runonce.c uses: enough to compile it
 * on a machine without the CUDA toolkit, to test what it does when a driver function is missing. */
#ifndef WP_STAND_IN_CURESULT
#define WP_STAND_IN_CURESULT
typedef int CUresult;
#endif
#define CUDA_SUCCESS 0
#define CUDA_ERROR_INVALID_VALUE 1
typedef void* CUcontext;
typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef unsigned long long CUmemGenericAllocationHandle;
typedef struct { char bytes[16]; } CUuuid;
typedef struct { int type; int id; } CUmemLocation;
typedef struct { int type; CUmemLocation location; } CUmemAllocationProp;
typedef struct { CUmemLocation location; int flags; } CUmemAccessDesc;
#define CU_MEM_ALLOCATION_TYPE_PINNED 1
#define CU_MEM_LOCATION_TYPE_DEVICE 1
#define CU_MEM_ALLOC_GRANULARITY_MINIMUM 0
#define CU_MEM_ACCESS_FLAGS_PROT_READWRITE 3
CUresult cuInit(unsigned int);
CUresult cuGetErrorName(CUresult, const char**);
CUresult cuGetErrorString(CUresult, const char**);
CUresult cuCtxGetCurrent(CUcontext*);
CUresult cuCtxSetCurrent(CUcontext);
CUresult cuCtxGetDevice(CUdevice*);
CUresult cuCtxSynchronize(void);
CUresult cuDeviceGet(CUdevice*, int);
CUresult cuDevicePrimaryCtxRetain(CUcontext*, CUdevice);
CUresult cuDeviceGetUuid(CUuuid*, CUdevice);
CUresult cuDeviceGetPCIBusId(char*, int, CUdevice);
CUresult cuMemGetAllocationGranularity(unsigned long*, const CUmemAllocationProp*, int);
CUresult cuMemAddressReserve(CUdeviceptr*, unsigned long, unsigned long, CUdeviceptr, unsigned long long);
CUresult cuMemAddressFree(CUdeviceptr, unsigned long);
CUresult cuMemCreate(CUmemGenericAllocationHandle*, unsigned long, const CUmemAllocationProp*, unsigned long long);
CUresult cuMemRelease(CUmemGenericAllocationHandle);
CUresult cuMemMap(CUdeviceptr, unsigned long, unsigned long, CUmemGenericAllocationHandle, unsigned long long);
CUresult cuMemUnmap(CUdeviceptr, unsigned long);
CUresult cuMemSetAccess(CUdeviceptr, unsigned long, const CUmemAccessDesc*, unsigned long);
CUresult cuMemsetD8(CUdeviceptr, unsigned char, unsigned long);
CUresult cuMemcpyDtoH(void*, CUdeviceptr, unsigned long);
