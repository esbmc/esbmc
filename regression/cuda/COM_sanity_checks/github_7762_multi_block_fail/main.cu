#include <cuda_runtime_api.h>

/* As github_7762_multi_block: the last thread writes past a[2] (#7762). */
__global__ void kernel(int *a) { a[blockIdx.y * blockDim.x + threadIdx.x] = 1; }

int main()
{
  int *dev_a;
  cudaMalloc((void **)&dev_a, 3 * sizeof(int));
  ESBMC_verify_kernel(kernel, dim3(1, 2), 2, dev_a);
  cudaFree(dev_a);
  return 0;
}
