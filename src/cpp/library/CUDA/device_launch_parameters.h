#if !defined(__DEVICE_LAUNCH_PARAMETERS_H__)
#  define __DEVICE_LAUNCH_PARAMETERS_H__

#  include <stddef.h>
#  include <stdlib.h>
#  include "vector_types.h"

#  include <pthread.h>

pthread_t __ESBMC_get_thread_id(void);

#  if !defined(__STORAGE__)

#    define __STORAGE__ extern const

#  endif /* __STORAGE__ */

#  ifdef __cplusplus

extern "C"
{
#  endif

  /*__device_builtin__ __STORAGE__ */ dim3 blockDim;

  /*__device_builtin__ __STORAGE__ */ dim3 gridDim;

/* Threads in the current launch, one pthread each. Read it before they start:
   each read of a shared variable afterwards is a context switch to explore. */
#  define GPU_threads                                                          \
    (gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z)

  __device_builtin__ __STORAGE__ int warpSize = 32;

#  define __CUDA_MAX_LAUNCH 1024
  uint3 indexOfThread[__CUDA_MAX_LAUNCH];
  uint3 indexOfBlock[__CUDA_MAX_LAUNCH];

  uint3 getThreadIdx(unsigned int id);
  uint3 getBlockIdx(unsigned int id);

  void assignIndexes()
  {
    __ESBMC_atomic_begin();

    /* Bounding each dimension first keeps the product from wrapping. */
    __ESBMC_assert(
      gridDim.x <= __CUDA_MAX_LAUNCH && gridDim.y <= __CUDA_MAX_LAUNCH &&
        gridDim.z <= __CUDA_MAX_LAUNCH && blockDim.x <= __CUDA_MAX_LAUNCH &&
        blockDim.y <= __CUDA_MAX_LAUNCH && blockDim.z <= __CUDA_MAX_LAUNCH &&
        1ULL * gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y *
            blockDim.z <=
          __CUDA_MAX_LAUNCH &&
        GPU_threads > 0,
      "CUDA launch has between 1 and 1024 threads");

    for (unsigned int i = 0; i < GPU_threads; i++)
    {
      indexOfBlock[i] = getBlockIdx(i);
      indexOfThread[i] = getThreadIdx(i);
    }

    __ESBMC_atomic_end();
  }

#  define threadIdx indexOfThread[__ESBMC_get_thread_id() - 1]
#  define blockIdx indexOfBlock[__ESBMC_get_thread_id() - 1]

  uint3 getThreadIdx(unsigned int id)
  {
    __ESBMC_atomic_begin();
    unsigned int linear_value_total = id;
    unsigned int block_size = blockDim.x * blockDim.y * blockDim.z;
    unsigned int grid_position = (unsigned int)indexOfBlock[id].x +
                                 indexOfBlock[id].y * gridDim.x +
                                 indexOfBlock[id].z * gridDim.x * gridDim.y;
    unsigned int linear_value = linear_value_total - grid_position * block_size;

    uint3 thread_index;

    thread_index.z = (unsigned int)(linear_value / (blockDim.x * blockDim.y));
    thread_index.y =
      (unsigned int)((linear_value % (blockDim.x * blockDim.y)) / blockDim.x);
    thread_index.x =
      (unsigned int)((linear_value % (blockDim.x * blockDim.y)) % blockDim.x);

    __ESBMC_atomic_end();
    return thread_index;
  }

  uint3 getBlockIdx(unsigned int id)
  {
    __ESBMC_atomic_begin();

    unsigned int linear_value =
      (unsigned int)id / (blockDim.x * blockDim.y * blockDim.z);

    uint3 block_index;
    block_index.z = (unsigned int)(linear_value / (gridDim.x * gridDim.y));
    block_index.y =
      (unsigned int)((linear_value % (gridDim.x * gridDim.y)) / gridDim.x);
    block_index.x =
      (unsigned int)((linear_value % (gridDim.x * gridDim.y)) % gridDim.x);

    __ESBMC_atomic_end();
    return block_index;
  }

#  undef __STORAGE__

#  ifdef __cplusplus
}
#  endif

#endif /* !__DEVICE_LAUNCH_PARAMETERS_H__ */
