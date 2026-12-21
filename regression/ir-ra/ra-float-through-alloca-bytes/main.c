#include <stdint.h>
#include <assert.h>
void *__ESBMC_alloca(unsigned long);
int main(void)
{
  double a = 1.5;
  void *c = __ESBMC_alloca(8);
  *(uint64_t *)c = *(const uint64_t *)&a;
  assert(*(double *)c == 1.5);
  return 0;
}
