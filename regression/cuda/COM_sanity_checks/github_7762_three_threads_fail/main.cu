#include <cuda_runtime_api.h>
#include <assert.h>

/* As github_7762_three_threads: only the third thread sets a[2] (#7762). */
__global__ void kernel(int *a) { a[threadIdx.x] = threadIdx.x + 1; }

int main()
{
  int *dev_a;
  cudaMalloc((void **)&dev_a, 3 * sizeof(int));
  ESBMC_verify_kernel(kernel, 1, 3, dev_a);
  assert(dev_a[2] != 3);
  cudaFree(dev_a);
  return 0;
}
