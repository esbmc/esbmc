#include <assert.h>
#include <stddef.h>

int nondet_int(void);

int main(void)
{
  char c = 1;
  char *p = nondet_int() ? &c : NULL;
  assert(p != NULL);
  return 0;
}
