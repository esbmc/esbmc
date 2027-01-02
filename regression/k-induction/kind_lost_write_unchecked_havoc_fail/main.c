#include <assert.h>
#include <stdlib.h>

void __ESBMC_havoc_object_unchecked(void *);

int main(void)
{
  int y = 7, *p = malloc(sizeof(int)), *q = &y;
  if (!p)
    return 0;
  for (int i = 0; i < 5; i++)
  {
    int *t = p;
    p = q;
    q = t;
  }
  __ESBMC_havoc_object_unchecked(p);
  assert(y == 7);
}
