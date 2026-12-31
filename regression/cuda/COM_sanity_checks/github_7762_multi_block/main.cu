#include <cuda_runtime_api.h>
#include <assert.h>

/* Two blocks along y, two threads each: blockIdx.y * 2 + threadIdx.x is 3 only
   for the last thread (#7762). */
__global__ void kernel(int *a) { a[blockIdx.y * blockDim.x + threadIdx.x] = 1; }

int main()
{
  int *dev_a;
  cudaMalloc((void **)&dev_a, 4 * sizeof(int));
  dev_a[3] = 0;
  ESBMC_verify_kernel(kernel, dim3(1, 2), 2, dev_a);
  assert(dev_a[3] == 1);
  cudaFree(dev_a);
  return 0;
}
