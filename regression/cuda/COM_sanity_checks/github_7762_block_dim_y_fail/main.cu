#include <cuda_runtime_api.h>

/* As github_7762_block_dim_y: the thread at y == 1 writes past a[0] (#7762). */
__global__ void kernel(int *a) { a[threadIdx.y] = 1; }

int main()
{
  int *dev_a;
  cudaMalloc((void **)&dev_a, 1 * sizeof(int));
  ESBMC_verify_kernel(kernel, 1, dim3(1, 2), dev_a);
  cudaFree(dev_a);
  return 0;
}
