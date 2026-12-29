#include <assert.h>
#include <stdint.h>
uintptr_t b[1];
int x = 7;
void keep(int *p)
{
  uintptr_t local = (uintptr_t)p & ~(uintptr_t)3;
  b[0] = local;
}
int main(void)
{
  keep(&x);
  int *q = (int *)b[0];
  assert(*q == 7);
}
