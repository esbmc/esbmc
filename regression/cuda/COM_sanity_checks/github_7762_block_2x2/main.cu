#include <cuda_runtime_api.h>
#include <assert.h>

/* A 2x2 block runs four threads, the last at threadIdx (1, 1) (#7762). */
__global__ void kernel(int *a)
{
  a[threadIdx.y * blockDim.x + threadIdx.x] = 1;
}

int main()
{
  int *dev_a;
  cudaMalloc((void **)&dev_a, 4 * sizeof(int));
  dev_a[3] = 0;
  ESBMC_verify_kernel(kernel, 1, dim3(2, 2), dev_a);
  assert(dev_a[3] == 1);
  cudaFree(dev_a);
  return 0;
}
