#include <cuda_runtime_api.h>
#include <assert.h>

/* A launch of more than two threads runs all of them (#7762). */
__global__ void kernel(int *a) { a[threadIdx.x] = threadIdx.x + 1; }

int main()
{
  int *dev_a;
  cudaMalloc((void **)&dev_a, 3 * sizeof(int));
  ESBMC_verify_kernel(kernel, 1, 3, dev_a);
  assert(dev_a[0] == 1 && dev_a[1] == 2 && dev_a[2] == 3);
  cudaFree(dev_a);
  return 0;
}
