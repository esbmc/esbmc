#include <cuda_runtime_api.h>
#include <assert.h>

/* A 1x2 block gives its threads threadIdx.y 0 and 1 (#7762). */
__global__ void kernel(int *a) { a[threadIdx.y] = 1; }

int main()
{
  int *dev_a;
  cudaMalloc((void **)&dev_a, 2 * sizeof(int));
  dev_a[1] = 0;
  ESBMC_verify_kernel(kernel, 1, dim3(1, 2), dev_a);
  assert(dev_a[1] == 1);
  cudaFree(dev_a);
  return 0;
}
