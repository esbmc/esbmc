#include <cuda_runtime_api.h>

/* As github_7762_block_2x2: the thread at (1, 1) writes past a[2] (#7762). */
__global__ void kernel(int *a)
{
  a[threadIdx.y * blockDim.x + threadIdx.x] = 1;
}

int main()
{
  int *dev_a;
  cudaMalloc((void **)&dev_a, 3 * sizeof(int));
  ESBMC_verify_kernel(kernel, 1, dim3(2, 2), dev_a);
  cudaFree(dev_a);
  return 0;
}
