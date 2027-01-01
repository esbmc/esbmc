#include <assert.h>

int nondet_int(void);

/* The loop may exit in any iteration, so no bound is skipped. */
int main(void)
{
  int i = 0;
  while (nondet_int())
    i++;
  assert(i != 4);
  return 0;
}
