// Only a destination that the call stores through has to point to an object.
#include <stdio.h>
#include <stdlib.h>

int nondet_int(void);

int main(void)
{
  int x, *p, *unused;
  if (nondet_int())
    p = &x;
  else
    p = malloc(sizeof(int));
  if (!p)
    return 0;
  sscanf("9", "%d", p, unused);

  int *q = NULL;
  int c = nondet_int();
  if (c)
    q = &x;
  if (c)
    scanf("%d", q);
  return 0;
}
