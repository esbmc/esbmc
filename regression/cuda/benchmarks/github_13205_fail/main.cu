// https://github.com/esbmc/esbmc/issues/13205
#include <assert.h>
#include <math_functions.h>

int main()
{
  // 2.5 truncated to 2 after the first step, times 2.5.
  assert(powf_gpu(2.5f, 2.0f) == 5.0f);
}
