// As github_14179, with a property the assembly output breaks.
#include <stdlib.h>
#include <assert.h>
extern int nondet_int(void);
static void touch(int *addr)
{
  __asm__("incl %0" : "+m"(*addr));
}
int main()
{
  int *a = malloc(2 * sizeof(int));
  int *p;
  int ok = 1;
  a[1] = 0;
  for (int i = 0; i < 3; i++)
  {
    p = a + 1;
    touch(p);
  }
  for (int i = 0; i < 3; i++)
  {
    p = a + 1;
    touch(p);
  }
  while (nondet_int())
    ;
  assert(ok && a[1] == 0);
}
