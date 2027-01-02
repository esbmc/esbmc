// https://github.com/esbmc/esbmc/issues/13205
#include <assert.h>
#include <math_functions.h>

int main()
{
  assert(powf_gpu(2.5f, 2.0f) == 6.25f);
  assert(powf_gpu(2.5f, -1.0f) == 0.4f);
  assert(exp10f(2.0f) == 100.0f);
}
