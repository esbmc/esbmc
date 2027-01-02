// #13753: a strong CAS on equal values always swaps; a weak one swaps or leaves both values as they were.
#include <assert.h>
#include <stdatomic.h>

int main(void)
{
  _Atomic int x = 1;
  int e = 1;
  assert(atomic_compare_exchange_strong(&x, &e, 2));
  assert(x == 2);

  int y = 1, f = 1;
  assert(__atomic_compare_exchange_n(
    &y, &f, 2, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
  assert(y == 2);

  _Atomic int z = 1;
  int g = 1;
  _Bool ok = atomic_compare_exchange_weak(&z, &g, 2);
  assert(ok ? z == 2 : z == 1 && g == 1);

  int w = 1, h = 1;
  ok = __atomic_compare_exchange_n(
    &w, &h, 2, 1, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
  assert(ok ? w == 2 : w == 1 && h == 1);
  return 0;
}
