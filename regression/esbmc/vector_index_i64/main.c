#include <assert.h>
typedef long long v2 __attribute__((vector_size(16)));
int nondet_int(void);
int main(void)
{
  v2 x = {1, 2};
  int i = nondet_int();
  __ESBMC_assume(i >= 0 && i < 2);
  long long w = x[i];
  assert(w == i + 1);
  return 0;
}
