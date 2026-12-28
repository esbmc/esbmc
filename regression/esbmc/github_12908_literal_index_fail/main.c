/* GitHub #12908: the length depends on where in the literal %s starts. */
#include <assert.h>
#include <stdio.h>

int nondet_int(void);

int main(void)
{
  int i = nondet_int();
  if (i < 0 || i > 2)
    return 0;
  assert(printf("%s", &"abc"[i]) == 3);
  return 0;
}
