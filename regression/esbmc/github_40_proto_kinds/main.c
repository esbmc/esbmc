// #40: an unprototyped pointer still takes any target, and pointer returns
// still interchange, so none of these calls is flagged.
#include <assert.h>
#include <stdlib.h>

int two(int a, int b)
{
  return a + b;
}

void *make(void)
{
  return malloc(1);
}

int main(void)
{
  int (*any)() = two;
  assert(any(1, 2) == 3);
  char *(*mk)(void) = (char *(*)(void))make;
  char *p = mk();
  free(p);
  return 0;
}
