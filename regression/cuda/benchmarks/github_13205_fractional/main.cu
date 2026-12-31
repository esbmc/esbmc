// https://github.com/esbmc/esbmc/issues/13205
#include <assert.h>
#include <math_functions.h>

int main()
{
  assert(powf_gpu(4.0f, 0.5f) == 2.0f);
}
