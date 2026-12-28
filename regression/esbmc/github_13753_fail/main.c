// #13753: a weak CAS may fail even when the values are equal, so neither swap is certain.
#include <assert.h>
#include <stdatomic.h>

int main(void)
{
  _Atomic int x = 1;
  int e = 1;
  atomic_compare_exchange_weak(&x, &e, 2);
  assert(x == 2);

  int y = 1, f = 1;
  __atomic_compare_exchange_n(&y, &f, 2, 1, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  assert(y == 2);
  return 0;
}
