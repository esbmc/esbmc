#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

unsigned nondet_uint(void);
char x[4] = {7, 7, 7, 7};

int main(void)
{
  unsigned i = nondet_uint();
  if (i < 4)
  {
    uintptr_t u = (uintptr_t)x + i;
    assert(*(char *)u == 7);
  }

  char *block = malloc(64 + 15);
  uintptr_t aligned = ((uintptr_t)block + 15) & ~(uintptr_t)15;
  *(char *)(aligned + 63) = 2;
  assert(*(char *)(aligned + 63) == 2);
  free(block);
  return 0;
}
