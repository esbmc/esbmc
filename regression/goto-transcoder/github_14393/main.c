/* https://github.com/esbmc/esbmc/issues/14393
 * goto-cc main.c -o main.goto */
#include <stdint.h>

uint64_t __CPROVER_uninterpreted_hasher(const void *p);
_Bool __CPROVER_uninterpreted_equals(int a, int b);

int main(void)
{
  int a, x, y;
  const void *p, *q;
  if (p == q)
    __CPROVER_assert(
      __CPROVER_uninterpreted_hasher(p) == __CPROVER_uninterpreted_hasher(q),
      "pointer congruence");
  __CPROVER_assert(
    __CPROVER_uninterpreted_hasher(&a) == __CPROVER_uninterpreted_hasher(&a),
    "same pointer");
  if (x == y && __CPROVER_uninterpreted_equals(x, 1))
    __CPROVER_assert(__CPROVER_uninterpreted_equals(y, 1), "congruence");
  return 0;
}
