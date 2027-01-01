/* https://github.com/esbmc/esbmc/issues/14393
 * goto-cc main.c -o main.goto */
#include <stdint.h>

uint64_t __CPROVER_uninterpreted_hasher(const void *p);

int main(void)
{
  int a, b;
  __CPROVER_assert(
    __CPROVER_uninterpreted_hasher(&a) == __CPROVER_uninterpreted_hasher(&b),
    "distinct arguments");
  return 0;
}
