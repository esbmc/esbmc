//pass
//--blockDim=1024 --gridDim=1 --no-inline

#include <cuda_runtime_api.h>
#include <stdio.h>

#define N 2 //1024

__global__ void definitions (float* D)
{
	atomicExch(D,200.0);
}

int main (){

	float d = 5;
	float *dev_d;

	cudaMalloc ((void**) &dev_d, sizeof(float));

	cudaMemcpy(dev_d, &d, sizeof(float),cudaMemcpyHostToDevice);

	//definitions <<<1,N>>>(dev_d);
	ESBMC_verify_kernel_f(definitions,1,N,dev_d);

	cudaMemcpy(&d,dev_d,sizeof(float),cudaMemcpyDeviceToHost);

	assert(d==200.0f);

	cudaFree(dev_d);
	return 0;

}
