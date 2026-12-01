/* A driver library that has cuInit and cuGetErrorName but not cuCtxGetCurrent (the 4th in the
 * core's list): opening it must fail with "libcuda.so.1 has no cuCtxGetCurrent". It says when
 * cuGetErrorName is called, and when it is unloaded. */
#include <stdio.h>
int cuInit(unsigned int f) { (void)f; return 0; }
int cuGetErrorName(int code, const char** name) { fprintf(stderr, "[fake driver] cuGetErrorName(%d) called\n", code); *name = "X"; return 0; }
int cuGetErrorString(int code, const char** s) { (void)code; *s = "x"; return 0; }
__attribute__((destructor)) static void gone(void) { fprintf(stderr, "[fake driver] unloaded\n"); }
