#include <cuda_runtime_api.h>
#include <assert.h>

/* 2^32 threads wrap to 0 in 32 bits, which must not read as a proof (#7762). */
__global__ void kernel() { assert(0); }

int main()
{
  ESBMC_verify_kernel(kernel, dim3(65536, 64), 1024);
  return 0;
}
