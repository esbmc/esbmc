#include <assert.h>
#include <stdint.h>
int nondet_int(void);
int x, y;
typedef uintptr_t V __attribute__((vector_size(2 * sizeof(uintptr_t))));
int main(void)
{
  V v;
  int *a = nondet_int() ? &x : &y;
  v[0] = (uintptr_t)a;
  v[1] = (uintptr_t)a;
  int *p = (int *)v[nondet_int() & 1];
  *p = 1;
  assert(x + y == 1);
}
